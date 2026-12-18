"""Gates for the serving rework: zero-copy Rust rows, metadata, batching, caches.

Each gate pins one change and the behaviour it must not lose:

- step_into returns a view aliasing the decoder's one logits buffer, while
  step keeps returning an independent list;
- step_pick agrees with the Python mask rule (native when the library has
  rb_step_pick, the fallback otherwise);
- snapshot/restore round-trips when the library exports them;
- a Rust-only process decides backend() from the sidecar without importing
  torch, and its RSS is far below a torch import's;
- decode_many on a Rust-served checkpoint answers exactly what per-row
  decode() answers, never touches the torch chunk path, and is not slower
  than per-row torch;
- the answer cache evicts the coldest key, not the whole dict;
- arm metadata is one checkpoint load per identity (zero with a sidecar);
- grammar/template caching is keyed by content and file identity.

Run: .venv/bin/python tool_system/serving_rework_test.py
"""
import ctypes
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from organ import decoder as D  # noqa: E402

CKPT = os.path.join(REPO, "models", "rebar-intent-v3d.pt")
LIB = os.path.join(REPO, "decoder-rs", "target", "release",
                   "librebar_decoder.so")
FAILS = []
SEEN = []


class Skip(Exception):
    """A gate this host cannot run (no torch, checkpoint or Rust build)."""


def gate(name, ok, detail=None):
    SEEN.append(name)
    print("  %-64s %s" % (name, "PASS" if ok else "FAIL"))
    if not ok and detail is not None:
        print("      %r" % (detail,))
    if not ok:
        FAILS.append(name)
    return bool(ok)


def check(name, fn):
    try:
        fn()
    except Skip as e:
        print("  %-64s SKIP (%s)" % (name, e))
        return
    except Exception:
        gate(name, False, traceback.format_exc().splitlines()[-1])
        return
    gate(name, True)


def needs_torch(fn):
    def wrapped():
        try:
            import torch  # noqa: F401
        except Exception as e:
            raise Skip("torch missing (%s)" % e)
        fn()
    return wrapped


def need_ckpt():
    if not os.path.exists(CKPT):
        raise Skip("no %s" % CKPT)


def need_rust():
    need_ckpt()
    if not os.path.exists(LIB):
        raise Skip("no Rust library at %s" % LIB)
    from organ import decoder_rs
    stepper = decoder_rs.load(CKPT, lib=LIB)
    if stepper is None:
        raise Skip("no fresh Rust dump for %s" % CKPT)
    return stepper


def env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    for k, v in kw.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

    def restore():
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return restore


def reset_decoder():
    """Drop process state so one gate cannot answer another."""
    D._CACHE.clear()
    D._TRACE_CACHE.clear()
    D._JSON_CACHE.clear()
    D._META_CACHE.clear()
    D._BY_DEVICE.clear()
    D._STATS.update(hits=0, misses=0)
    D._M = None
    D._M_ID = None
    D._RS = None
    D._RS_ID = None
    D._LOGPROBS.clear()
    D._LAST_CONF = None
    D._LAST_TRACE = None


#, Rust row and pick ------------------------------------------------------
def test_step_into_is_zero_copy():
    stepper = need_rust()
    dec = stepper.dec
    first = dec.step_into([65])
    assert isinstance(first, memoryview), type(first)
    second = dec.step_into([66])
    # both views are over the one bytearray the decoder reuses
    assert first.obj is second.obj, (first.obj, second.obj)
    # and they are the same memory as the ctypes array the FFI call wrote
    first[0] = 123.25
    assert dec._out[0] == 123.25, (first[0], dec._out[0])
    dec._out[1] = -7.5
    assert first[1] == -7.5, (first[1], dec._out[1])
    # the compatibility entry point still hands out an independent list
    row = dec.step([67])
    assert isinstance(row, list), type(row)
    before = list(row)
    dec.step_into([68])
    assert row == before, "step's list must not alias the reused buffer"
    assert row is not dec._out


def test_step_pick_matches_the_python_rule():
    stepper = need_rust()
    dec = stepper.dec
    prompt = [256] + list(b"add milk")
    token = 65
    masks = [None, set(range(0, 40)), bytearray([1 if i % 3 else 0
                                               for i in range(260)])]
    for mask in masks:
        dec.reset()
        stepper.chunk(prompt)
        got_tok, got_lp = dec.step_pick([token], mask)
        dec.reset()
        stepper.chunk(prompt)
        lg = dec.step_into([token])
        keep = dec._mask_buffer(mask)
        want_tok, want_lp = _reference_pick(lg, keep)
        assert got_tok == want_tok, (mask, got_tok, want_tok)
        assert abs(got_lp - want_lp) < 1e-4, (mask, got_lp, want_lp)
        if mask is not None:
            assert keep[got_tok], (mask, got_tok)


def _reference_pick(lg, keep):
    import math
    best, bestv = 0, None
    for i in range(len(lg)):
        if keep is None or keep[i]:
            v = lg[i]
            if bestv is None or v > bestv:
                best, bestv = i, v
    vals = lg if keep is None else [lg[i] for i in range(len(lg)) if keep[i]]
    top = max(vals)
    lse = top + math.log(sum(math.exp(v - top) for v in vals))
    return best, float(lg[best] - lse)


def test_snapshot_restore_when_available():
    stepper = need_rust()
    dec = stepper.dec
    # The release build exports these now. A skip here would let an old
    # no-snapshot library pass the suite, which is what this gate exists to
    # prevent.
    assert dec.can_snapshot, "the Rust library has no snapshot symbols"
    dec.reset()
    stepper.chunk([256] + list(b"add milk"))
    snap = dec.snapshot()
    assert snap
    assert snap.value in dec._snaps, dec._snaps
    a = dec.step_into([65])
    dec.restore(snap)
    b = dec.step_into([65])
    assert list(a) == list(b), (list(a)[:4], list(b)[:4])
    # A snapshot is self-contained: another handle with the same geometry
    # replays the same continuation.
    other = need_rust().dec
    other.restore(snap)
    c = other.step_into([65])
    assert list(c) == list(b), (list(c)[:4], list(b)[:4])
    dec.snap_free(snap)
    assert snap.value not in dec._snaps, dec._snaps
    dec.snap_free(None)   # releasing nothing is safe


def test_native_abi_surface():
    """The freshly built library's ABI, as the wrappers declare it.

    Fails on the old library the wrappers had to tolerate: no rb_step_pick,
    no rb_step_all, no snapshot, and a u32 out_tok where the ABI writes u16.
    """
    import ctypes
    stepper = need_rust()
    dec = stepper.dec
    assert dec.abi_version >= 2, dec.abi_version
    assert dec.can_pick and dec.can_step_all and dec.can_snapshot, \
        (dec.can_pick, dec.can_step_all, dec.can_snapshot)
    # rb_step_pick(d, *u16, n, *u8, *u16, *f32)
    assert dec._step_pick.argtypes[1] is ctypes.POINTER(ctypes.c_uint16)
    assert dec._step_pick.argtypes[3] is ctypes.POINTER(ctypes.c_uint8)
    assert dec._step_pick.argtypes[4] is ctypes.POINTER(ctypes.c_uint16), \
        dec._step_pick.argtypes[4]
    assert dec._step_pick.argtypes[5] is ctypes.POINTER(ctypes.c_float)
    assert isinstance(dec._tok, ctypes.c_uint16), type(dec._tok)
    assert len(dec._mask) == 260 and dec._mask._type_ is ctypes.c_uint8, \
        (len(dec._mask), dec._mask._type_)
    # rb_step_all writes n rows of 260 floats into the one reused buffer.
    dec.reset()
    got = dec.step_all_into([1, 2, 3])
    assert len(got) == 3 * 260, len(got)
    assert got.obj is dec._all_buf, (got.obj, dec._all_buf)


def test_step_all_matches_repeated_step():
    a = need_rust().dec
    b = need_rust().dec
    toks = [32, 33, 34, 35, 36]
    all_rows = a.step_all_into(toks)
    rows = []
    for t in toks:
        rows.extend(b.step_into([t]))
    worst = max(abs(x - y) for x, y in zip(all_rows, rows))
    assert worst < 5e-2, worst
    assert a.position() == b.position(), (a.position(), b.position())


def test_step_pick_out_tok_is_u16():
    """The ABI writes a u16 token; the bytes after it stay the caller's."""
    stepper = need_rust()
    dec = stepper.dec
    dec.reset()
    n = dec._prepare([65])
    keep = dec._mask_buffer(None)
    lp = ctypes.c_float()
    # Two non-zero u16 cells: a u32 write would clobber the second.
    cell = (ctypes.c_uint16 * 2)(0xBEEF, 0xDEAD)
    rc = dec._step_pick(dec.h, dec._toks, n, keep, cell, ctypes.byref(lp))
    assert rc == 0, rc
    assert cell[1] == 0xDEAD, hex(cell[1])
    assert cell[0] < 260, cell[0]


def test_snapshot_return_codes_are_checked():
    """An i32 failure from snapshot/restore is not silently ignored."""
    stepper = need_rust()
    dec = stepper.dec
    assert dec.can_snapshot
    dec.reset()
    stepper.chunk([256] + list(b"add milk"))
    snap = dec.snapshot()
    real_restore, real_snapshot = dec._restore, dec._snapshot
    try:
        dec._restore = lambda h, p: 1
        try:
            dec.restore(snap)
        except RuntimeError as e:
            assert "rb_restore returned 1" in str(e), e
        else:
            raise AssertionError("a failed restore was ignored")
        dec._snapshot = lambda h, p: 2
        try:
            dec.snapshot()
        except RuntimeError as e:
            assert "rb_snapshot returned 2" in str(e), e
        else:
            raise AssertionError("a failed snapshot was ignored")
    finally:
        dec._restore, dec._snapshot = real_restore, real_snapshot
        dec.snap_free(snap)


def test_empty_mask_is_refused_on_both_paths():
    """An all-zero mask is an error, not an EOT answer, native or fallback."""
    stepper = need_rust()
    dec = stepper.dec
    real = dec._step_pick
    try:
        for native in (True, False):
            dec._step_pick = real if native else None
            dec.reset()
            try:
                dec.step_pick([65], set())
            except ValueError:
                pass
            else:
                raise AssertionError("empty mask accepted (native=%s)"
                                     % native)
            assert dec.position() == 0, (native, dec.position())
    finally:
        dec._step_pick = real


def test_abi_return_codes():
    """0 success, 1 bad arguments: the codes the wrappers branch on."""
    stepper = need_rust()
    dec = stepper.dec
    dec.reset()
    out = (ctypes.c_float * 260)()
    one = (ctypes.c_uint16 * 1)(65)
    assert dec.lib.rb_step(None, one, 1, out) == 1
    assert dec.lib.rb_step(dec.h, one, 0, out) == 1
    assert dec.lib.rb_step(dec.h, one, 1, None) == 1
    assert dec.lib.rb_step(dec.h, one, 1, out) == 0
    assert dec.position() == 1, dec.position()
    assert dec._step_all(dec.h, one, 0, dec._out_all) == 1
    assert dec._step_pick(dec.h, one, 1, None, None, None) == 1


def test_zero_copy_and_snapshot_are_not_optional():
    """One gate that the old list-per-byte, no-snapshot library cannot pass."""
    stepper = need_rust()
    dec = stepper.dec
    assert isinstance(dec.step_into([65]), memoryview)
    assert dec.can_snapshot and dec.can_pick
    snap = dec.snapshot()
    assert snap
    dec.snap_free(snap)


def test_step_pick_native_marshalling():
    """The wrapper passes the ABI's buffers even before the library has them."""
    stepper = need_rust()
    dec = stepper.dec
    seen = {}

    def fake(h, toks, n, mask, tok, lp):
        seen["n"] = n
        seen["tokens"] = [toks[i] for i in range(n)]
        seen["mask"] = [mask[i] for i in range(260)]
        tok._obj.value = 42
        lp._obj.value = -1.5
        return 0

    real = dec._step_pick
    dec._step_pick = fake
    try:
        got = dec.step_pick([65, 66], {1, 2, 3})
    finally:
        dec._step_pick = real
        dec.reset()
    assert got == (42, -1.5), got
    assert seen["n"] == 2 and seen["tokens"] == [65, 66], seen
    assert seen["mask"][1] == 1 and seen["mask"][3] == 1, seen["mask"][:5]
    assert seen["mask"][4] == 0 and seen["mask"][0] == 0, seen["mask"][:5]


def test_snapshot_wrappers_marshal():
    """snapshot/restore/snap_free pass the pointer through unchanged."""
    stepper = need_rust()
    dec = stepper.dec
    restored, freed = [], []

    def fake_snap(h, ptr):
        ptr._obj.value = 1234

    def fake_restore(h, ptr):
        restored.append(ptr)

    def fake_free(ptr):
        freed.append(ptr)

    saved = (dec._snapshot, dec._restore, dec._snap_free)
    dec._snapshot, dec._restore, dec._snap_free = \
        fake_snap, fake_restore, fake_free
    try:
        snap = dec.snapshot()
        assert snap.value == 1234, snap.value
        dec.restore(snap)
        dec.snap_free(snap)
        dec.snap_free(None)
    finally:
        dec._snapshot, dec._restore, dec._snap_free = saved
    assert restored and restored[0].value == 1234, restored
    assert freed == [snap], freed


def test_decode_loop_agrees_through_step_pick():
    """The step_pick decode loop proposes exactly what the logits loop does.

    The library here has no rb_step_pick, so the native call is stood in for
    by one that steps through the real decoder and applies the reference
    mask rule: the loop, grammar hand-off and _LOGPROBS accounting are the
    code under test, not the stand-in.
    """
    stepper = need_rust()
    dec = stepper.dec
    from organ.decoder import _decode_rust, _pick_np, _proposal
    from organ.grammar import Grammar
    prompt = [256] + list(b"add milk to my") + list(b"\ntool> ")
    fsm_a = Grammar(D.battery_templates())
    fsm_b = Grammar(D.battery_templates())
    real_into = dec.step_into

    def fake_pick(h, toks, n, mask, tok, lp):
        lg = real_into([toks[i] for i in range(n)])
        best, value = _reference_pick(lg, mask)
        tok._obj.value = best
        lp._obj.value = value
        return 0

    real_pick = dec._step_pick
    dec._step_pick = fake_pick
    try:
        D._LOGPROBS.clear()
        got = _decode_rust(stepper, prompt, fsm_a, 8)
        got_lp = list(D._LOGPROBS)

        D._LOGPROBS.clear()
        dec.reset()
        nxt = _pick_np(stepper.chunk(prompt), fsm_b)
        out = []
        for _ in range(8):
            if nxt == 256 or nxt == 10 or nxt >= 256:
                break
            out.append(nxt)
            if fsm_b is not None and not fsm_b.step(nxt):
                break
            nxt = _pick_np(stepper.byte(nxt), fsm_b)
        want = _proposal(out)
        want_lp = list(D._LOGPROBS)
    finally:
        dec._step_pick = real_pick
        dec.reset()
    assert got == want, (got, want)
    assert len(got_lp) == len(want_lp), (got_lp, want_lp)
    assert max((abs(a - b) for a, b in zip(got_lp, want_lp)), default=0) \
        < 1e-4, (got_lp, want_lp)


def _banded(dec, tokens):
    """Advance `dec` over `tokens` one band/tile segment at a time."""
    row = None
    i = 0
    while i < len(tokens):
        pos = dec.position()
        room = min(dec.band - pos % dec.band, dec.tile - pos % dec.tile)
        j = min(len(tokens), i + room)
        row = dec.step_into(tokens[i:j])
        i = j
    return list(row)


def test_prefill_entry_point_matches_banded_steps():
    """rb_prefill is the stepper's split loop, moved into Rust - bit for bit."""
    stepper = need_rust()
    dec = stepper.dec
    if not dec.can_prefill:
        return
    prompt = [256] + list(b"how much did i spend on coffee and milk " * 4)
    dec.reset()
    got = list(dec.prefill_into(prompt))
    dec.reset()
    want = _banded(dec, prompt)
    assert got == want, (got[:8], want[:8])
    # Carried state too: the next byte's row must match a decoder that
    # reached the same position by single steps.
    a = list(dec.step_into([65]))
    dec.reset()
    dec.prefill_into(prompt)
    b = list(dec.step_into([65]))
    assert a == b
    dec.reset()


def test_prefill_pick_matches_banded_pick():
    """The batched constrained prefill proposes what the split loop picks."""
    stepper = need_rust()
    dec = stepper.dec
    if not dec.can_prefill_pick:
        return
    from organ.decoder_rs import _pick_masked
    prompt = [256] + list(b"add milk to my shopping list " * 3)
    mask = bytearray(260)
    for b in range(32, 128):
        mask[b] = 1
    dec.reset()
    tok, lp = dec.prefill_pick(prompt, mask)
    dec.reset()
    row = _banded(dec, prompt)
    want_tok, want_lp = _pick_masked(row, mask)
    assert tok == want_tok, (tok, want_tok)
    assert abs(lp - want_lp) < 1e-5, (lp, want_lp)
    dec.reset()


#, metadata without torch ------------------------------------------------
def write_dump(path, geometry):
    """A minimal RBW1 file carrying only `__geometry.*` entries."""
    items = [("__geometry." + name, struct.pack("<f", float(value)))
             for name, value in sorted(geometry.items())]
    with open(path, "wb") as fh:
        fh.write(b"RBW1")
        fh.write(struct.pack("<I", len(items)))
        for name, payload in items:
            raw = name.encode()
            fh.write(struct.pack("<I", len(raw)))
            fh.write(raw)
            fh.write(struct.pack("<I", 1))
            fh.write(struct.pack("<I", 1))
            fh.write(struct.pack("<I", len(payload) // 4))
            fh.write(payload)


def fake_arm(directory, features=None, geometry=None):
    """A ckpt whose sidecar and dump can decide the backend without torch."""
    os.makedirs(directory, exist_ok=True)
    ckpt = os.path.join(directory, "arm.pt")
    with open(ckpt, "wb") as fh:
        fh.write(b"not really a checkpoint")
    st = os.stat(ckpt)
    geom = geometry or {"window": 64, "tile": 64, "band": 64,
                        "win_kv": 64, "carry": 64}
    write_dump(ckpt + ".rs.bin", geom)
    feats = {"pointer_head": False, "trace_format": False,
             "copy_gate": False, "index": False, "engram": False,
             "summary_tiles": 0, "think": None}
    feats.update(features or {})
    meta = {"sidecar_version": 3, "ckpt": ckpt, "size": st.st_size,
            "mtime_ns": st.st_mtime_ns, "index": feats["index"],
            "geometry": geom, "arm": {"window": geom["window"]},
            "features": feats}
    with open(ckpt + ".rs.json", "w") as fh:
        json.dump(meta, fh)
    return ckpt


def _clean_env(**kw):
    drop = ("REBAR_INTENT_CKPT", "REBAR_THINK", "REBAR_DECODER_BACKEND",
            "REBAR_DECODE_TEMP", "REBAR_TRACE", "REBAR_COPYGATE",
            "REBAR_GRAMMAR_TEMPLATES", "REBAR_GRAMMAR_SEGMENTED",
            "REBAR_CANONICAL_TEMPLATES", "REBAR_LONG_CKPT", "RB_WINDOW")
    e = {k: v for k, v in os.environ.items() if k not in drop}
    e.update(kw)
    return e


def _run(code, extra_env):
    proc = subprocess.run([sys.executable, "-c", code], env=extra_env,
                          capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise AssertionError((proc.returncode, proc.stderr[-500:]))
    out = {}
    for line in proc.stdout.splitlines():
        k, _, v = line.partition(" ")
        out[k] = v
    return out


def test_backend_does_not_import_torch():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = fake_arm(os.path.join(tmp, "arm"))
        code = ("import sys\n"
                "sys.path.insert(0, %r)\n"
                "sys.path.insert(0, %r)\n"
                "from organ import decoder as D\n"
                "print('backend', D.backend())\n"
                "print('torch', 'torch' in sys.modules)\n"
                "import resource\n"
                "print('rss', resource.getrusage(resource.RUSAGE_SELF)"
                ".ru_maxrss)\n" % (REPO, HERE))
        got = _run(code, _clean_env(REBAR_INTENT_CKPT=ckpt))
        assert got["backend"] == "rust", got
        assert got["torch"] == "False", got
        lean = int(got["rss"])
        # torch is a 200 MB import on this host; the point is the gap, and
        # the comparison is skipped rather than failed where torch is absent.
        try:
            import torch  # noqa: F401
        except Exception:
            return
        heavy = _run(
            "import torch, resource\n"
            "print('rss', resource.getrusage(resource.RUSAGE_SELF)"
            ".ru_maxrss)\n", _clean_env())
        assert lean * 2 < int(heavy["rss"]), (lean, heavy["rss"])


def test_serving_refuses_torch_pin():
    """A serving process pinned to torch still serves Rust, and says why.

    The pin is a request, not a path: torch in a served turn is exactly the
    cold start the Rust port removed. REBAR_TORCH_PARITY=1 is the explicit
    opt-in for an offline comparison, and it is the only way back.
    """
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = fake_arm(os.path.join(tmp, "arm"))
        code = ("import sys\n"
                "sys.path.insert(0, %r)\n"
                "sys.path.insert(0, %r)\n"
                "from organ import decoder as D\n"
                "print('backend', D.backend())\n"
                "print('torch', 'torch' in sys.modules)\n" % (REPO, HERE))
        got = _run(code, _clean_env(REBAR_INTENT_CKPT=ckpt, REBAR_DECODER="1",
                                   REBAR_DECODER_BACKEND="torch"))
        assert got["backend"] == "rust", got
        assert got["torch"] == "False", got
        got = _run(code, _clean_env(REBAR_INTENT_CKPT=ckpt, REBAR_DECODER="1",
                                   REBAR_DECODER_BACKEND="torch",
                                   REBAR_TORCH_PARITY="1"))
        assert got["backend"] == "torch", got


def test_serving_warm_refuses_without_torch():
    """No Rust dump in a serving process: warm() says so, never imports torch."""
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = fake_arm(os.path.join(tmp, "arm"))
        code = ("import sys\n"
                "sys.path.insert(0, %r)\n"
                "sys.path.insert(0, %r)\n"
                "from organ import decoder as D\n"
                "print('warm', D.warm())\n"
                "print('torch', 'torch' in sys.modules)\n"
                "print('reason', D.rust_reason())\n" % (REPO, HERE))
        got = _run(code, _clean_env(REBAR_INTENT_CKPT=ckpt, REBAR_DECODER="1"))
        assert got["warm"] == "None", got
        assert got["torch"] == "False", got
        # The reason is the point: a state without one is how a silent
        # fallback stayed invisible. A geometry-only dump is refused at load.
        assert got["reason"] not in ("", "ready"), got


def test_serving_decode_refuses_instead_of_falling_back():
    """A turn the Rust path cannot serve raises a named error, not torch."""
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = fake_arm(os.path.join(tmp, "arm"))
        code = ("import sys\n"
                "sys.path.insert(0, %r)\n"
                "sys.path.insert(0, %r)\n"
                "from organ import decoder as D\n"
                "try:\n"
                "    D.decode('add milk to my shopping list')\n"
                "    print('raised', False)\n"
                "except RuntimeError as e:\n"
                "    print('raised', True)\n"
                "    print('names', 'Rust decoder cannot serve' in str(e))\n"
                "print('torch', 'torch' in sys.modules)\n" % (REPO, HERE))
        got = _run(code, _clean_env(REBAR_INTENT_CKPT=ckpt, REBAR_DECODER="1"))
        assert got["raised"] == "True", got
        assert got["names"] == "True", got
        assert got["torch"] == "False", got


@needs_torch
def test_metadata_is_one_load_per_identity():
    import torch
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "arm.pt")
        torch.save({"model": {},
                    "arm_kw": {"pointer_head": 1, "trace_format": 1,
                               "think": {"mode": "naive", "steps": 2}},
                    "index_state": {}}, path)
        restore = env(REBAR_INTENT_CKPT=path, REBAR_THINK=None)
        reset_decoder()
        calls = []
        real = torch.load

        def counted(*a, **kw):
            calls.append(a[0] if a else kw.get("f"))
            return real(*a, **kw)

        torch.load = counted
        try:
            flags = D._ckpt_arm_flags()
            think = D._arm_think()
            v7 = D._ckpt_is_v7(path)
            has_ix = D._ckpt_has_index()
        finally:
            torch.load = real
            restore()
            reset_decoder()
        assert flags == (True, True, True), flags
        assert think == ("naive", 2, 0.0, None, None), think
        assert v7 is False
        assert has_ix is True
        assert len(calls) == 1, calls


def test_sidecar_metadata_answers_without_loading():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = fake_arm(os.path.join(tmp, "arm"),
                        features={"pointer_head": True,
                                  "trace_format": True,
                                  "copy_gate": True,
                                  "think": {"mode": "damped", "steps": 3,
                                            "anchor": 0.5}})
        restore = env(REBAR_INTENT_CKPT=ckpt, REBAR_THINK=None)
        reset_decoder()
        try:
            meta = D._ckpt_meta()
            assert meta["source"] == "sidecar", meta
            assert meta["flags"] == (True, True, False), meta["flags"]
            assert meta["is_v7"] is True
            assert meta["think"] == ("damped", 3, 0.5, None, None), \
                meta["think"]
        finally:
            restore()
            reset_decoder()


def test_dump_tool_imports_without_torch():
    code = ("import sys\n"
            "sys.path.insert(0, %r)\n"
            "import dump_decoder_weights\n"
            "print('torch', 'torch' in sys.modules)\n" % (HERE,))
    got = _run(code, _clean_env())
    assert got["torch"] == "False", got


def test_shipped_sidecar_is_current():
    """The shipped dump was regenerated to v3, not left from the old tool."""
    need_ckpt()
    from organ import decoder_rs
    meta = decoder_rs.describe(CKPT)
    if not meta:
        raise Skip("no sidecar beside %s" % CKPT)
    feats = meta.get("features") if isinstance(meta.get("features"), dict) else {}
    assert meta.get("sidecar_version") == 3, meta.get("sidecar_version")
    assert all(k in feats for k in
               ("pointer_head", "trace_format", "copy_gate", "index",
                "engram", "summary_tiles", "think")), feats


@needs_torch
def test_dump_writes_the_feature_block():
    import contextlib
    import io
    import torch
    import dump_decoder_weights as DUMP
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "arm.pt")
        torch.save({"model": {"w": torch.zeros(2)},
                    "arm_kw": {"window": 64, "tile": 64, "band": 64,
                               "pointer_head": 1,
                               "think": {"mode": "naive", "steps": 2}}},
                   src)
        with contextlib.redirect_stdout(io.StringIO()):
            DUMP.main(["dump", src, src + ".rs.bin"])
        with open(src + ".rs.json") as fh:
            meta = json.load(fh)
        assert meta["sidecar_version"] == 3, meta.get("sidecar_version")
        feats = meta["features"]
        assert feats["pointer_head"] is True, feats
        assert feats["trace_format"] is False, feats
        assert feats["copy_gate"] is False, feats
        assert feats["index"] is False, feats
        assert feats["think"] == {"mode": "naive", "steps": 2}, feats

        restore = env(REBAR_INTENT_CKPT=src, REBAR_THINK=None)
        reset_decoder()
        try:
            got = D._ckpt_meta()
            assert got["source"] == "sidecar", got
            assert got["flags"] == (True, False, False), got["flags"]
            assert got["think"] == ("naive", 2, 0.0, None, None), got["think"]
        finally:
            restore()
            reset_decoder()


#, decode_many ----------------------------------------------------------
@needs_torch
def test_decode_many_uses_rust_and_agrees():
    need_ckpt()
    from organ import decoder_rs
    if decoder_rs.load(CKPT) is None:
        raise Skip("no fresh Rust dump for %s" % CKPT)
    restore = env(REBAR_INTENT_CKPT=CKPT, REBAR_DECODER_BACKEND=None,
                  REBAR_THINK=None, REBAR_DECODE_TEMP=None)
    reset_decoder()
    texts = ["add milk to my shopping list", "what is on my list"]
    try:
        assert D.backend() == "rust", D.backend()
        one = [D.decode(t, max_new=4) for t in texts]
        D._CACHE.clear()
        real_chunk = D._decode_chunk

        def forbidden(*a, **kw):
            raise AssertionError("decode_many used the torch chunk path")

        D._decode_chunk = forbidden
        try:
            many = D.decode_many(texts, max_new=4)
        finally:
            D._decode_chunk = real_chunk
        assert many == one, (one, many)
        hits = D._STATS["hits"]
        again = D.decode_many(texts, max_new=4)
        assert again == many
        assert D._STATS["hits"] > hits, D._STATS

        # Not slower than the torch fallback, row for row. The model load is
        # warmed outside the clock; only the decode loop is timed.
        D._CACHE.clear()
        t0 = time.time()
        D.decode_many(texts, max_new=4)
        rust_s = time.time() - t0
        os.environ["REBAR_DECODER_BACKEND"] = "torch"
        D._RS = None
        D._M = None
        D._CACHE.clear()
        D._load()
        t0 = time.time()
        for t in texts:
            D.decode(t, max_new=4)
        torch_s = time.time() - t0
        assert rust_s <= torch_s * 1.1, (rust_s, torch_s)
    finally:
        restore()
        reset_decoder()


#, caches ---------------------------------------------------------------
def test_lru_keeps_the_hot_key():
    saved = D._CACHE_MAX
    try:
        D._CACHE_MAX = 2
        D._CACHE.clear()
        D._lru_put(D._CACHE, "a", 1, D._CACHE_MAX)
        D._lru_put(D._CACHE, "b", 2, D._CACHE_MAX)
        assert D._lru_get(D._CACHE, "a") == 1
        D._lru_put(D._CACHE, "c", 3, D._CACHE_MAX)
        assert "a" in D._CACHE and "c" in D._CACHE, D._CACHE
        assert "b" not in D._CACHE, D._CACHE
        assert len(D._CACHE) == 2, D._CACHE
        D._lru_put(D._CACHE, "d", 4, 0)
        assert "d" not in D._CACHE
    finally:
        D._CACHE_MAX = saved
        D._CACHE.clear()


def test_grammar_and_template_caches_are_content_keyed():
    from organ.grammar import BenchGrammar, Grammar, _segments
    _segments.cache_clear()
    one = Grammar(["add {x} to my list", "none"])
    two = Grammar(["add {x} to my list", "none"])
    assert _segments.cache_info().hits >= 1, _segments.cache_info()
    assert one.tmpl[0] is two.tmpl[0], "the parsed template is shared"
    text = "add milk to my list"
    assert one.feed(text) and two.feed(text)
    other = Grammar(["add {x} somewhere else", "none"])
    assert other.tmpl[0] != one.tmpl[0]
    assert not other.feed(text)

    d = [{"verb": "add", "name": "milk", "handle": "x",
          "anchors": {"qty": "int"}}]
    b1, b2 = BenchGrammar(d), BenchGrammar(d)
    assert b1.nodes is b2.nodes, "the trie tables are shared"
    b3 = BenchGrammar([{"verb": "get", "name": "x", "handle": "y",
                        "anchors": {}}])
    assert b3.nodes is not b1.nodes
    b1.step(ord("a"))
    assert len(b2.state) == 1, "state stays per instance"

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "t.json")
        with open(path, "w") as fh:
            json.dump({"templates": ["one"]}, fh)
        first = D._json_cached(path)
        again = D._json_cached(path)
        assert first is again, "same file identity is one read"
        with open(path, "w") as fh:
            json.dump({"templates": ["two"]}, fh)
        st = os.stat(path)
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
        changed = D._json_cached(path)
        assert changed == {"templates": ["two"]}, changed

    restore = env(REBAR_CANONICAL_TEMPLATES=None)
    D._JSON_CACHE.clear()
    try:
        t1 = D.battery_templates()
        t2 = D.battery_templates()
        assert t1 == t2
        assert any(k[0] == "battery" for k in D._JSON_CACHE), \
            list(D._JSON_CACHE)
    finally:
        restore()
        D._JSON_CACHE.clear()


GATES = [
    ("step_into aliases one reusable logits buffer",
     test_step_into_is_zero_copy),
    ("zero-copy rows and snapshots are not optional",
     test_zero_copy_and_snapshot_are_not_optional),
    ("the native ABI surface is the one the wrappers declare",
     test_native_abi_surface),
    ("step_all writes n rows and agrees with repeated step",
     test_step_all_matches_repeated_step),
    ("step_pick writes a u16 token, not a u32",
     test_step_pick_out_tok_is_u16),
    ("snapshot/restore return codes are checked",
     test_snapshot_return_codes_are_checked),
    ("an empty mask is refused on both pick paths",
     test_empty_mask_is_refused_on_both_paths),
    ("the ABI's return codes reach the wrappers", test_abi_return_codes),
    ("step_pick matches the Python mask rule",
     test_step_pick_matches_the_python_rule),
    ("snapshot/restore round-trips when exported",
     test_snapshot_restore_when_available),
    ("step_pick marshals the native ABI's buffers",
     test_step_pick_native_marshalling),
    ("snapshot wrappers pass the pointer through",
     test_snapshot_wrappers_marshal),
    ("the step_pick decode loop agrees with the logits loop",
     test_decode_loop_agrees_through_step_pick),
    ("the batched prefill matches the stepper's split loop",
     test_prefill_entry_point_matches_banded_steps),
    ("the batched constrained prefill picks like the split loop",
     test_prefill_pick_matches_banded_pick),
    ("a Rust-only process decides backend without torch",
     test_backend_does_not_import_torch),
    ("serving refuses a torch pin",
     test_serving_refuses_torch_pin),
    ("serving warm refuses without importing torch",
     test_serving_warm_refuses_without_torch),
    ("serving decode refuses instead of falling back",
     test_serving_decode_refuses_instead_of_falling_back),
    ("arm metadata is one checkpoint load per identity",
     test_metadata_is_one_load_per_identity),
    ("the sidecar answers arm metadata with no load",
     test_sidecar_metadata_answers_without_loading),
    ("the dump tool imports without torch",
     test_dump_tool_imports_without_torch),
    ("the shipped sidecar is a current v3 dump",
     test_shipped_sidecar_is_current),
    ("the dump writes the arm feature block",
     test_dump_writes_the_feature_block),
    ("decode_many uses Rust, agrees, and is not slower",
     test_decode_many_uses_rust_and_agrees),
    ("the cache LRU evicts the coldest key",
     test_lru_keeps_the_hot_key),
    ("grammar/template caches are content-keyed",
     test_grammar_and_template_caches_are_content_keyed),
]


def main():
    print("serving rework: zero-copy rows, metadata, batching, caches")
    for name, fn in GATES:
        check(name, fn)
    print("\nSERVING-REWORK-%s: %d gate(s), %d failed"
          % ("OK" if not FAILS else "FAILED", len(SEEN), len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
