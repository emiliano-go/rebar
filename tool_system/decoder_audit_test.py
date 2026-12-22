#!/usr/bin/env python3
"""Audit regressions for organ/decoder.py, the serving-side decoder.

Each gate pins one defect the second audit found in the working tree, on the
smallest input that still exercises the real code path:

- accepts() is a byte ceiling, so a 31-emoji request is refused at 124 bytes;
- _pick_raw builds its grammar mask on the logits' device and dtype (meta
  repro: a CPU mask against a GPU row breaks every constrained batch);
- _load() identity includes REBAR_THINK and REBAR_TRACE, so toggling the
  think config after a load cannot keep n_passes=2 and make SlowStepper
  refuse the decode;
- a sampled decode bypasses the answer cache, so Best-of-N draws differ;
- sample_decode returns [] under thinking (SlowStepper cannot carry it) and
  lets EOT terminate instead of zeroing the stop token;
- decode_many falls back to per-row decode() for an index checkpoint instead
  of decoding trunk-only silently;
- grammar env, REBAR_TRACE, and template *content* are part of the cache key
  (id(templates) is reusable and blind to mutation);
 - _load_now restores carry/win_kv/copy/summary/sink_tiles geometry and think
   lo/hi from arm_kw, and refuses summary weights with no geometry;
 - the Python pickers normalize over the mask, like the native rb_step_pick;
 - a sidecar is authoritative only when its identity and index field agree
   with the checkpoint;
 - the batched thread override is scoped and restores the serving pool.

Run: .venv/bin/python tool_system/decoder_audit_test.py
"""
import os
import struct
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

# torch first: organ/decoder.py puts model/ on sys.path, and model/ carries a
# compression.py that shadows the stdlib module torch imports on py3.14.
try:
    import torch
except Exception:
    torch = None

from organ import decoder as D  # noqa: E402

CKPT = os.path.join(ROOT, "models", "rebar-intent-v3d.pt")
FAILS = []


class Skip(Exception):
    """A gate this host cannot run (no torch, no checkpoint)."""


def gate(name, ok, detail=None):
    print("  %-66s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def check(name, fn):
    try:
        fn()
    except Skip as e:
        print("  %-66s skip (%s)" % (name, e))
        return
    except Exception:
        gate(name, False, traceback.format_exc().splitlines()[-1])
        return
    gate(name, True)


def needs_torch(fn):
    def wrapped():
        if torch is None:
            raise Skip("torch missing")
        fn()
    return wrapped


def need_ckpt():
    if not os.path.exists(CKPT):
        raise Skip("no %s" % CKPT)


def env(**kw):
    """Set/clear env vars; returns the restore function."""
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
    """Drop every process-global cache so one gate cannot answer another."""
    D._CACHE.clear()
    D._TRACE_CACHE.clear()
    D._STATS.update(hits=0, misses=0)
    D._M = None
    D._M_ID = None
    D._ARM_THINK.clear()
    D._ARM_CACHE.clear()
    D._V7_CACHE.clear()
    D._BY_DEVICE.clear()
    D._LOGPROBS.clear()
    D._LAST_CONF = None
    D._LAST_TRACE = None


#, gates ------------------------------------------------------------------
def test_accepts_is_a_byte_ceiling():
    old = D.MAX_TEXT
    D.MAX_TEXT = 120
    try:
        assert D.accepts("a" * 120)
        assert not D.accepts("a" * 121)
        assert D.accepts("\U0001F600" * 30)          # 30 emoji = 120 bytes
        assert not D.accepts("\U0001F600" * 31)      # 31 emoji = 124 bytes
        assert not D.accepts("")
    finally:
        D.MAX_TEXT = old


@needs_torch
def test_pick_raw_mask_device_and_dtype():
    class Only97:
        def allowed(self):
            return ({97}, False)

    lg = torch.full((260,), -5.0)
    lg[97], lg[98] = 1.0, 9.0
    assert D._pick_raw(torch, lg, Only97()) == 97

    class Term:
        def allowed(self):
            return (set(), True)

    lg2 = torch.full((260,), -5.0)
    lg2[D.EOT] = 3.0
    assert D._pick_raw(torch, lg2, Term()) == D.EOT

    # meta logits: only the mask's device/dtype can be inspected, because a
    # meta tensor cannot be converted to a python int.
    meta = torch.empty(260, device="meta")
    calls = []

    class Recorder:
        def full(self, *args, **kw):
            calls.append((kw.get("device"), kw.get("dtype")))
            return torch.full(*args, **kw)

        def __getattr__(self, name):
            return getattr(torch, name)

    try:
        D._pick_raw(Recorder(), meta, Only97())
    except Exception:
        pass
    assert calls and calls[0] == (meta.device, meta.dtype), calls


@needs_torch
def test_think_toggle_reloads():
    need_ckpt()
    restore = env(REBAR_INTENT_CKPT=CKPT, REBAR_THINK="naive:2",
                  REBAR_TRACE=None, REBAR_DECODE_TEMP=None,
                  REBAR_DECODER_BACKEND=None)
    reset_decoder()
    try:
        m1 = D._load()[0]
        assert int(getattr(m1, "n_passes", 1)) == 2, m1.n_passes
        os.environ["REBAR_THINK"] = "off"
        m2 = D._load()[0]
        assert m2 is not m1, "stale model reused after REBAR_THINK changed"
        assert int(getattr(m2, "n_passes", 1)) == 1, \
            getattr(m2, "n_passes", None)
        os.environ["REBAR_THINK"] = "naive:2"
        m3 = D._load()[0]
        assert int(getattr(m3, "n_passes", 1)) == 2, m3.n_passes
    finally:
        restore()
        reset_decoder()


@needs_torch
def test_trace_toggle_reloads():
    need_ckpt()
    restore = env(REBAR_INTENT_CKPT=CKPT, REBAR_THINK="off",
                  REBAR_TRACE=None, REBAR_DECODE_TEMP=None,
                  REBAR_DECODER_BACKEND=None)
    reset_decoder()
    try:
        m1 = D._load()[0]
        assert not m1.trace_format
        os.environ["REBAR_TRACE"] = "1"
        m2 = D._load()[0]
        assert m2 is not m1, "stale model reused after REBAR_TRACE changed"
        assert m2.trace_format
    finally:
        restore()
        reset_decoder()


def test_stochastic_decode_bypasses_cache():
    restore = env(REBAR_DECODE_TEMP="1.0", REBAR_THINK="off",
                  REBAR_INTENT_CKPT=None)
    calls = []

    def fake(text, max_new, constrain):
        calls.append(text)
        return "draw-%d" % len(calls)

    orig = D._decode
    D._decode = fake
    reset_decoder()
    try:
        a = D.decode("hello")
        b = D.decode("hello")
        assert a != b, (a, b)
        assert D._CACHE == {}, D._CACHE
        assert D._STATS["misses"] == 2, D._STATS
        os.environ.pop("REBAR_DECODE_TEMP", None)
        c = D.decode("hello")
        d = D.decode("hello")
        assert c == d
        assert len(D._CACHE) == 1, D._CACHE
        assert D._STATS["hits"] == 1, D._STATS
    finally:
        D._decode = orig
        restore()
        reset_decoder()


@needs_torch
def test_sample_decode_refuses_think():
    restore = env(REBAR_THINK="naive:2", REBAR_INTENT_CKPT=None)
    reset_decoder()
    try:
        assert D.sample_decode("hi", k=1, max_new=2) == []
        assert D._M is None, "sample_decode loaded a model before refusing"
    finally:
        restore()
        reset_decoder()


@needs_torch
def test_sample_decode_allows_eot():
    restore = env(REBAR_THINK="off", REBAR_INTENT_CKPT=None,
                  REBAR_DECODE_TEMP=None, REBAR_DECODER_BACKEND="torch")
    reset_decoder()

    class FakeModel:
        window = 128

    class FakeStepper:
        def __init__(self, m, window=None):
            pass

        def chunk(self, ids):
            lg = torch.full((1, 1, 260), -100.0)
            lg[0, 0, D.EOT] = 100.0
            return lg

        def byte(self, ids):
            return self.chunk(ids)

    import organ.kvcache as kv
    orig_load, orig_step = D._load, kv.SlowStepper
    D._load = lambda: (FakeModel(), torch, None, None)
    kv.SlowStepper = FakeStepper
    try:
        outs = D.sample_decode("hi", k=1, temp=0.7, max_new=4)
        assert outs == [""], outs
    finally:
        D._load, kv.SlowStepper = orig_load, orig_step
        restore()
        reset_decoder()


def test_decode_many_falls_back_for_index_ckpt():
    restore = env(REBAR_INTENT_CKPT=os.path.join(ROOT, "models",
                                                "no-such-ckpt.pt"),
                  REBAR_THINK="off", REBAR_DECODE_TEMP=None)
    reset_decoder()
    calls = []
    orig_has, orig_dec = D._ckpt_has_index, D.decode
    D._ckpt_has_index = lambda: True
    D.decode = lambda t, max_new=200, constrain=None: \
        calls.append(t) or ("row:" + t)
    try:
        outs = D.decode_many(["a", "bb"], max_new=4)
        assert outs == ["row:a", "row:bb"], outs
        assert calls == ["a", "bb"], calls
    finally:
        D._ckpt_has_index, D.decode = orig_has, orig_dec
        restore()
        reset_decoder()


def test_decode_many_serve_batch_default_and_opt_out():
    """Multi-row serving is the default; 0 opts out; a refusal still falls back."""
    from organ import decoder_decode as DD
    restore = env(REBAR_SERVE_BATCH=None, REBAR_DECODER_DEVICE="cpu")
    saved = (DD._dec._ckpt_is_trace, DD._dec._sample_temp,
             DD._dec._ckpt_has_index, DD._rust_required_bits,
             DD._serve_many, DD._dec.backend, DD._dec.decode)
    calls = []
    DD._dec._ckpt_is_trace = lambda: False
    DD._dec._sample_temp = lambda: 0.0
    DD._dec._ckpt_has_index = lambda: False
    DD._rust_required_bits = lambda: 0
    DD._dec.backend = lambda: "rust"
    DD._serve_many = lambda texts, max_new, constrain, templates: (
        calls.append(list(texts)) or ["serve:" + t for t in texts])
    DD._dec.decode = lambda t, **kw: "serial:" + t
    try:
        assert DD.decode_many(["a", "b"], max_new=1) == ["serve:a", "serve:b"]
        assert calls == [["a", "b"]], calls
        os.environ["REBAR_SERVE_BATCH"] = "0"
        assert DD.decode_many(["a", "b"], max_new=1) == [
            "serial:a", "serial:b"]
        assert calls == [["a", "b"]], calls
        os.environ.pop("REBAR_SERVE_BATCH", None)
        DD._serve_many = lambda *a, **kw: None
        assert DD.decode_many(["a"], max_new=1) == ["serial:a"]
    finally:
        (DD._dec._ckpt_is_trace, DD._dec._sample_temp,
         DD._dec._ckpt_has_index, DD._rust_required_bits,
         DD._serve_many, DD._dec.backend, DD._dec.decode) = saved
        restore()
        reset_decoder()


def test_backend_retries_after_checkpoint_change():
    """A Rust refusal is cached per checkpoint identity, not for the process."""
    from organ import decoder_rs

    restore = env(REBAR_DECODER_BACKEND=None)
    saved = (D._RS, D._RS_ID, D._ckpt, D._effective_think, D._copygate_on,
             D._ckpt_has_pointer, D._ckpt_is_trace, D._sample_temp,
             decoder_rs.fresh)
    try:
        D._RS = False
        D._RS_ID = ("stale", 0, 0)
        D._ckpt = lambda: "arm.pt"
        D._effective_think = lambda: None
        D._copygate_on = lambda ckpt: False
        D._ckpt_has_pointer = lambda: False
        D._ckpt_is_trace = lambda: False
        D._sample_temp = lambda: 0.0
        decoder_rs.fresh = lambda ckpt: True
        # A different identity than the refusal's: ask again.
        assert D.backend() == "rust", D.backend()
        # The same identity keeps the refusal without touching the library.
        D._RS_ID = D._load_key()
        assert D.backend() == "torch", D.backend()
    finally:
        (D._RS, D._RS_ID, D._ckpt, D._effective_think, D._copygate_on,
         D._ckpt_has_pointer, D._ckpt_is_trace, D._sample_temp,
         decoder_rs.fresh) = saved
        restore()


@needs_torch
def test_ckpt_has_index_metadata():
    fd, path = tempfile.mkstemp(suffix=".pt")
    os.close(fd)
    torch.save({"model": {}, "arm_kw": {}, "index_state": {}}, path)
    restore = env(REBAR_INTENT_CKPT=path, REBAR_DECODER_BACKEND=None,
                  REBAR_THINK=None)
    D._ARM_CACHE.clear()
    try:
        assert D._ckpt_has_index() is True
        assert D._ckpt_arm_flags()[2] is True
        # No dump beside the checkpoint: the index arm cannot be served by the
        # Rust path, and the torch path is the only one that carries it.
        assert D.backend() == "torch", D.backend()
    finally:
        restore()
        os.unlink(path)
        D._ARM_CACHE.clear()


@needs_torch
def test_ckpt_has_index_metadata_legacy_key():
    """An older writer's "index" key is the same index, not a plain checkpoint."""
    fd, path = tempfile.mkstemp(suffix=".pt")
    os.close(fd)
    torch.save({"model": {}, "arm_kw": {}, "index": {}}, path)
    restore = env(REBAR_INTENT_CKPT=path)
    reset_decoder()
    try:
        assert D._ckpt_has_index() is True
        assert D._ckpt_arm_flags()[2] is True
    finally:
        restore()
        os.unlink(path)
        reset_decoder()


def test_decode_cache_keys_copygate():
    """Toggling REBAR_COPYGATE must not answer from the other setting's cache."""
    restore = env(REBAR_COPYGATE="1", REBAR_THINK="off",
                  REBAR_DECODE_TEMP=None, REBAR_INTENT_CKPT=None)
    orig_dec, orig_v7 = D._decode, D._ckpt_is_v7
    calls = []

    def fake(text, max_new, constrain):
        calls.append(text)
        return D._copygate_key()

    D._decode = fake
    D._ckpt_is_v7 = lambda ckpt: True   # where the switch changes arithmetic
    reset_decoder()
    try:
        a = D.decode("q")
        os.environ["REBAR_COPYGATE"] = "0"
        b = D.decode("q")
        assert (a, b) == (True, False), (a, b)
        assert len(calls) == 2, calls
    finally:
        D._decode, D._ckpt_is_v7 = orig_dec, orig_v7
        restore()
        reset_decoder()


def test_fresh_requires_the_dump_to_carry_sidecar_geometry():
    """A sidecar newer than its dump cannot describe a different reach."""
    import json
    from organ import decoder_rs

    def write_dump(path, geometry):
        items = []
        for name, value in sorted(geometry.items()):
            if isinstance(value, (list, tuple)):
                shape = (len(value),)
                payload = struct.pack("<%df" % len(value),
                                      *[float(v) for v in value])
            else:
                shape = (1,)
                payload = struct.pack("<f", float(value))
            items.append(("__geometry." + name, shape, payload))
        with open(path, "wb") as fh:
            fh.write(b"RBW1")
            fh.write(struct.pack("<I", len(items)))
            for name, shape, payload in items:
                raw = name.encode()
                fh.write(struct.pack("<I", len(raw)))
                fh.write(raw)
                fh.write(struct.pack("<I", len(shape)))
                for dim in shape:
                    fh.write(struct.pack("<I", dim))
                fh.write(struct.pack("<I", len(payload) // 4))
                fh.write(payload)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "arm.pt")
        with open(ckpt, "wb") as fh:
            fh.write(b"weights")
        st = os.stat(ckpt)
        base = {"window": 64, "tile": 64, "band": 64}
        write_dump(ckpt + ".rs.bin", base)
        meta = {"sidecar_version": 3, "ckpt": ckpt, "size": st.st_size,
                "mtime_ns": st.st_mtime_ns, "index": False,
                "geometry": dict(base, win_kv=256, carry=256)}
        with open(ckpt + ".rs.json", "w") as fh:
            json.dump(meta, fh)
        assert not decoder_rs.fresh(ckpt), \
            "a sidecar reach the dump does not record was accepted"
        write_dump(ckpt + ".rs.bin", dict(base, win_kv=256, carry=256))
        assert decoder_rs.fresh(ckpt)

        # A vector geometry entry is compared element for element: reading
        # only its first element would accept a different order list.
        vec = dict(base, engram_orders=(2, 4))
        write_dump(ckpt + ".rs.bin", vec)
        meta["geometry"] = dict(vec)
        with open(ckpt + ".rs.json", "w") as fh:
            json.dump(meta, fh)
        assert decoder_rs.fresh(ckpt), "a matching vector geometry was refused"
        meta["geometry"]["engram_orders"] = [2, 3]
        with open(ckpt + ".rs.json", "w") as fh:
            json.dump(meta, fh)
        assert not decoder_rs.fresh(ckpt), \
            "a vector the dump does not record was accepted"
        meta["geometry"]["engram_orders"] = 2
        with open(ckpt + ".rs.json", "w") as fh:
            json.dump(meta, fh)
        assert not decoder_rs.fresh(ckpt), \
            "a scalar sidecar entry for a vector was accepted"


@needs_torch
def test_load_now_refuses_engram_weights():
    """Engram shapes the torch model cannot load are refused, not dropped.

    The residual engram (engram.tables.<i>.weight + engram.proj.weight) now
    loads; the additive logit engram (engram.proj.<i>.weight) has no torch
    hook, and a table without its projection is not a residual engram either.
    """
    import torch
    cases = {
        "a table without its projection": {
            "engram.tables.0.weight": torch.zeros(2, 2)},
        "the additive logit engram": {
            "engram.tables.0.weight": torch.zeros(4, 4),
            "engram.proj.0.weight": torch.zeros(260, 4)},
    }
    for label, weights in cases.items():
        fd, path = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        torch.save({"model": weights, "arm_kw": {"d": 16, "layers": 1}}, path)
        restore = env(REBAR_INTENT_CKPT=path, REBAR_THINK=None, REBAR_TRACE=None)
        reset_decoder()
        try:
            try:
                D._load_now()
            except RuntimeError as e:
                assert "engram" in str(e), e
            else:
                raise AssertionError(
                    "%s loaded without a torch loader" % label)
        finally:
            restore()
            os.unlink(path)
            reset_decoder()


@needs_torch
def test_load_now_attaches_residual_engram():
    """The residual engram loads as an active module, not as dropped keys.

    The orders are invisible in the weights, so the loader takes arm_kw's
    record when its length matches the tables and falls back to (2, 3, ...)
    otherwise. A custom-order arm must load with those orders: with the
    fallback its hash reads different n-grams and the forward differs.
    """
    from v6 import Rebar6
    from engram import Engram

    for orders, recorded in (((2, 3), None), ((2, 4), [2, 4])):
        torch.manual_seed(3)
        m = Rebar6(d=16, layers=1, window=32, sinks=4, levels=0, branch=4,
                   gdn2=False, use_index=False, exact_every=0, moe=False,
                   zp=False, tile=16)
        eng = Engram(d=m.d, orders=orders, dim=4, bits=6, gate_init=1.0)
        with torch.no_grad():
            for p in eng.parameters():
                p.normal_(0.0, 0.05)
            eng.gate.fill_(1.0)
        eng._active = True
        m.engram = eng
        m.eval()
        fd, path = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        arm = {"d": 16, "layers": 1}
        if recorded is not None:
            arm["engram_orders"] = recorded
        torch.save({"model": m.state_dict(), "arm_kw": arm}, path)
        restore = env(REBAR_INTENT_CKPT=path, REBAR_THINK=None,
                      REBAR_TRACE=None)
        reset_decoder()
        try:
            loaded, _torch, _pidx, _base = D._load_now()
            assert getattr(loaded, "engram", None) is not None, \
                "the residual engram was dropped"
            assert loaded.engram._active, \
                "the residual engram loaded inactive"
            assert tuple(loaded.engram.orders) == tuple(orders), \
                ("the loader used orders %r, not %r"
                 % (loaded.engram.orders, orders))
            ids = torch.tensor([[256] + list(b"add milk")])
            with torch.no_grad():
                want = m(ids)[0]
                got = loaded(ids)[0]
            gap = float((want - got).abs().max())
            assert gap == 0.0, \
                "the loaded engram changed the forward: %r" % gap
        finally:
            restore()
            os.unlink(path)
            reset_decoder()


@needs_torch
def test_load_now_refuses_malformed_engram():
    """A residual engram whose geometry cannot be trusted is refused by name.

    engram_orders that is not a positive integer list, and a table/projection
    pair with no gate, are both states strict=False would accept: the first by
    falling back to (2, 3, ...), the second by leaving the gate at zero.
    """
    from v6 import Rebar6
    from engram import Engram

    torch.manual_seed(3)
    m = Rebar6(d=16, layers=1, window=32, sinks=4, levels=0, branch=4,
               gdn2=False, use_index=False, exact_every=0, moe=False,
               zp=False, tile=16)
    eng = Engram(d=m.d, orders=(2, 4), dim=4, bits=6, gate_init=1.0)
    state = dict(m.state_dict())
    state.update({"engram." + k: v for k, v in eng.state_dict().items()})
    no_gate = {k: v for k, v in state.items() if k != "engram.gate"}
    cases = (
        ("engram_orders that is not a sequence", {"engram_orders": 3},
         state, "engram_orders"),
        ("engram_orders with a non-integer", {"engram_orders": [2, "x"]},
         state, "engram_orders"),
        ("engram_orders that is not positive", {"engram_orders": [2, 0]},
         state, "engram_orders"),
        ("engram_orders that is fractional", {"engram_orders": [2, 4.5]},
         state, "engram_orders"),
        ("a residual engram with no gate", {}, no_gate, "engram.gate"),
        ("a residual engram with a stray bias", {},
         dict(state, **{"engram.proj.bias": torch.zeros(m.d)}),
         "tables/proj/gate"),
    )
    for label, arm, weights, needle in cases:
        fd, path = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        torch.save({"model": weights,
                    "arm_kw": dict({"d": 16, "layers": 1}, **arm)}, path)
        restore = env(REBAR_INTENT_CKPT=path, REBAR_THINK=None,
                      REBAR_TRACE=None)
        reset_decoder()
        try:
            try:
                D._load_now()
            except RuntimeError as e:
                assert needle in str(e), e
            else:
                raise AssertionError("%s loaded" % label)
        finally:
            restore()
            os.unlink(path)
            reset_decoder()


def test_cache_keys_include_grammar_templates_trace():
    restore = env(REBAR_THINK="off", REBAR_DECODE_TEMP=None,
                  REBAR_GRAMMAR_TEMPLATES=None,
                  REBAR_GRAMMAR_SEGMENTED=None,
                  REBAR_CANONICAL_TEMPLATES=None, REBAR_TRACE=None,
                  REBAR_INTENT_CKPT=None)

    def fake(text, max_new, constrain, templates=None, prompt_ids=None):
        return "|".join([
            os.environ.get("REBAR_GRAMMAR_TEMPLATES", ""),
            os.environ.get("REBAR_GRAMMAR_SEGMENTED", ""),
            os.environ.get("REBAR_CANONICAL_TEMPLATES", ""),
            os.environ.get("REBAR_TRACE", ""),
            ",".join(templates or []),
        ])

    orig = D._decode
    D._decode = fake
    reset_decoder()
    try:
        a = D.decode("q", constrain=True)
        os.environ["REBAR_GRAMMAR_TEMPLATES"] = "/tmp/g1.json"
        b = D.decode("q", constrain=True)
        assert a != b and D._STATS["misses"] == 2, (a, b, D._STATS)
        os.environ.pop("REBAR_GRAMMAR_TEMPLATES")

        os.environ["REBAR_GRAMMAR_SEGMENTED"] = "1"
        c = D.decode("q", constrain=True)
        assert c != a, (a, c)
        os.environ.pop("REBAR_GRAMMAR_SEGMENTED")

        os.environ["REBAR_CANONICAL_TEMPLATES"] = "/tmp/c.json"
        d = D.decode("q", constrain=True)
        assert d != a, (a, d)
        os.environ.pop("REBAR_CANONICAL_TEMPLATES")

        os.environ["REBAR_TRACE"] = "1"
        e = D.decode("q", constrain=True)
        assert e != a, (a, e)
        os.environ.pop("REBAR_TRACE")

        # id() is stable across mutation: content must be the key.
        t = ["one"]
        f = D.decode("q", constrain=True, templates=t)
        t.append("two")
        g = D.decode("q", constrain=True, templates=t)
        assert f != g, (f, g)
        # equal content under a different id may hit.
        h = D.decode("q", constrain=True, templates=["one", "two"])
        assert h == g
        assert D._STATS["hits"] >= 1, D._STATS

        # A one-shot iterable is materialized once. Reusing the exhausted
        # generator must not hit the first call's cache entry (id-keyed).
        gen = (t for t in ["one"])
        i = D.decode("q", constrain=True, templates=gen)
        j = D.decode("q", constrain=True, templates=gen)
        assert j != i, (i, j)

        p1 = D.decode_prompt([1, 2, 3], templates=["x"])
        p2 = D.decode_prompt([1, 2, 3], templates=["y"])
        assert p1 != p2, (p1, p2)
    finally:
        D._decode = orig
        restore()
        reset_decoder()


def test_python_pick_logprob_is_masked():
    """_pick_np's score must be the native ABI's: a softmax over allowed bytes.

    rb_step_pick normalizes over the mask, so a Python fallback that divides
    by the whole row reports a different confidence for the same decode.
    """
    import math

    class Fsm:
        def allowed(self):
            return ({1, 3}, False)

    lg = [0.0, 2.0, 5.0, -1.0] + [-50.0] * 256
    saved = list(D._LOGPROBS)
    D._LOGPROBS.clear()
    try:
        best = D._pick_np(lg, Fsm())
        got = D._LOGPROBS[-1]
    finally:
        D._LOGPROBS[:] = saved
    assert best == 1, best
    allowed = [lg[1], lg[3]]
    top = max(allowed)
    want = lg[1] - top - math.log(sum(math.exp(v - top) for v in allowed))
    assert abs(got - want) < 1e-9, (got, want)


def test_keep_mask_is_never_empty():
    """The grammar mask always offers something, so rb_step_pick accepts it."""
    class Empty:
        def allowed(self):
            return (set(), False)

    class Term:
        def allowed(self):
            return (set(), True)

    assert D._keep_mask(None) is None
    keep = D._keep_mask(Empty())
    assert keep and any(keep), keep
    assert keep[D.EOT], "an exhausted grammar may terminate"
    keep = D._keep_mask(Term())
    assert keep and keep[10] and keep[D.EOT], (keep[10], keep[D.EOT])


def test_grammar_adjacent_slots_hand_over():
    """allowed() offers the next slot's bytes; step() must open it too."""
    from organ.grammar import Grammar
    g = Grammar(["{a}{b}"])
    assert g.feed("xy"), g.state
    g = Grammar(["{a} {b}"])
    assert g.feed("x y"), g.state


def test_trace_handoff_orders_marker_before_grammar():
    """The hand-off opens the grammar after the marker, never on it.

    Both loops now share `_trace_handoff`; the ordering is the part that was
    missing from the Rust loop, where the grammar applied from byte 0 and the
    same prompt decoded to `none` while torch produced the command. The last
    marker byte is the boundary: it is picked with the free mask and only the
    byte after it is constrained.
    """
    class Fsm:
        def __init__(self):
            self.stepped = []

        def step(self, b):
            self.stepped.append(b)
            return True

    fsm = Fsm()
    now, note = D._trace_handoff(fsm, True)
    for b in b"tool meds | action create ":
        assert now() is None, "grammar must stay off in the derivation"
        assert note(b) is False
    assert fsm.stepped == [], fsm.stepped
    was = None
    for b in b">> ":
        assert now() is None
        was = note(b)
    assert was is False, "the marker's last byte is not stepped"
    assert now() is fsm, "the grammar opens after the marker"
    assert note(ord("l")) is True
    assert fsm.stepped == [], "note() decides, the loop steps"
    # a non-trace arm is constrained from the first byte and steps every byte
    fsm2 = Fsm()
    now2, note2 = D._trace_handoff(fsm2, False)
    assert now2() is fsm2
    assert note2(ord("x")) is True


@needs_torch
def test_torch_pick_logprob_is_masked():
    """The torch picker reports the same conditional score as the ABI."""
    import math

    class Fsm:
        def allowed(self):
            return ({1, 3}, False)

    lg = torch.tensor([0.0, 2.0, 5.0, -1.0] + [-50.0] * 256)
    saved = list(D._LOGPROBS)
    D._LOGPROBS.clear()
    try:
        best = D._pick(torch, lg, Fsm())
        got = D._LOGPROBS[-1]
    finally:
        D._LOGPROBS[:] = saved
    assert best == 1, best
    allowed = [lg[1].item(), lg[3].item()]
    top = max(allowed)
    want = lg[1].item() - top - math.log(
        sum(math.exp(v - top) for v in allowed))
    assert abs(got - want) < 1e-6, (got, want)


def test_sidecar_authority_needs_identity_and_index():
    """A sidecar answers metadata only when it is v3, complete and consistent."""
    import json
    from organ import decoder_rs

    fd, ckpt = tempfile.mkstemp(suffix=".pt")
    os.write(fd, b"weights")
    os.close(fd)
    st = os.stat(ckpt)
    full = {"pointer_head": False, "trace_format": False,
            "copy_gate": False, "index": False, "engram": False,
            "summary_tiles": 0, "think": None}

    def write(drop=(), **over):
        feats = {k: v for k, v in full.items() if k not in drop}
        feats.update(over.pop("features", {}))
        meta = {"sidecar_version": 3, "ckpt": ckpt,
                "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                "index": False, "geometry": {"window": 64, "tile": 64,
                                             "band": 64},
                "arm": {"window": 64},
                "features": feats}
        meta.update(over)
        with open(decoder_rs.sidecar_for(ckpt), "w") as fh:
            json.dump(meta, fh)

    try:
        write()
        assert D._meta_from_sidecar(ckpt)["source"] == "sidecar"
        write(features={"engram": True, "summary_tiles": 4})
        got = D._meta_from_sidecar(ckpt)
        assert got["engram"] is True and got["summary_tiles"] == 4, got
        write(size=st.st_size + 1)
        assert D._meta_from_sidecar(ckpt) is None, "stale size accepted"
        write(index=True)   # features still say False
        assert D._meta_from_sidecar(ckpt) is None, "inconsistent index accepted"
        # A pre-v3 sidecar may carry a partial feature block; defaulting its
        # missing engram/summary fields to False would route a feature arm to
        # Rust without requiring that feature's bit.
        write(sidecar_version=2)
        assert D._meta_from_sidecar(ckpt) is None, "v2 sidecar accepted"
        write(drop=("engram",))
        assert D._meta_from_sidecar(ckpt) is None, "missing engram accepted"
        write(drop=("summary_tiles",))
        assert D._meta_from_sidecar(ckpt) is None, "missing summary accepted"
        write(features={"pointer_head": False, "trace_format": False},
              drop=("engram", "summary_tiles", "think", "copy_gate", "index"))
        assert D._meta_from_sidecar(ckpt) is None, "partial features accepted"
    finally:
        for p in (ckpt, decoder_rs.sidecar_for(ckpt)):
            try:
                os.unlink(p)
            except OSError:
                pass


def test_dump_geometry_is_found_anywhere():
    """A geometry block is not assumed to be the dump's first tensor."""
    from organ import decoder_rs

    fd, path = tempfile.mkstemp(suffix=".rs.bin")
    os.close(fd)
    items = [("A_model_tensor", (2,), b"\0" * 8),
             ("__geometry.window", (1,), struct.pack("<f", 64.0)),
             ("__geometry.engram_orders", (2,), struct.pack("<2f", 2.0, 4.0)),
             ("__geometry.tile", (1,), struct.pack("<f", 32.0))]
    try:
        with open(path, "wb") as fh:
            fh.write(b"RBW1")
            fh.write(struct.pack("<I", len(items)))
            for name, shape, payload in items:
                raw = name.encode()
                fh.write(struct.pack("<I", len(raw)))
                fh.write(raw)
                fh.write(struct.pack("<I", len(shape)))
                for dim in shape:
                    fh.write(struct.pack("<I", dim))
                fh.write(struct.pack("<I", len(payload) // 4))
                fh.write(payload)
        got = decoder_rs.dumped_geometry(path)
        assert got == {"window": 64, "tile": 32,
                       "engram_orders": (2, 4)}, got
    finally:
        os.unlink(path)


@needs_torch
def test_batch_threads_are_scoped():
    """decode_many may widen the pool, but the serving default comes back."""
    restore = env(REBAR_TORCH_BATCH_THREADS="2")
    before = torch.get_num_threads()
    try:
        with D._batch_threads(torch):
            assert torch.get_num_threads() == 2, torch.get_num_threads()
        assert torch.get_num_threads() == before, \
            (torch.get_num_threads(), before)
    finally:
        restore()
        torch.set_num_threads(before)


def test_shipped_dump_is_still_fresh():
    """The published sidecar/dump pair predates the new geometry keys.

    Reading an old dump must not require a key it never carried: fresh()
    stays true, and its geometry has no index/engram entries to invent.
    """
    from organ import decoder_rs
    need_ckpt()
    if not (os.path.exists(CKPT + ".rs.bin")
            and os.path.exists(CKPT + ".rs.json")):
        raise Skip("no shipped Rust dump beside %s" % CKPT)
    assert decoder_rs.fresh(CKPT), "the shipped sidecar no longer matches"
    geom = decoder_rs.dumped_geometry(CKPT + ".rs.bin") or {}
    assert not ({"index_val", "index_w", "index_ways", "engram_orders"}
                & set(geom)), geom


def _tiny_ckpt(path, with_summary=True, with_geometry=True):
    """A small Rebar6 checkpoint whose geometry only lives in arm_kw."""
    import torch.nn as nn
    from v6 import Rebar6, SummaryConv

    m = Rebar6(d=32, layers=2, levels=4, gdn2=True, use_index=False,
               exact_every=4, moe=True, zp=True, window=64)
    m.carry, m.win_kv, m.sink_tiles = 48, 48, 3
    m.copy_ngram = 8
    m.copy_beta = nn.Parameter(torch.tensor(7.5))
    if with_summary:
        heads = max(1, int(m.blocks[0].h))
        m.summary_tiles, m.summary_rate = 2, 2
        m.summary_rates = [2]
        m.summary_conv = SummaryConv(int(m.d) // heads, 2, rates=[2])
        with torch.no_grad():
            for p in m.summary_conv.parameters():
                p.fill_(0.25)
    arm = {"window": 64, "d": 32, "layers": 2, "levels": 4, "gdn2": True,
           "exact_every": 4, "moe": True, "zp": True,
           "carry": 48, "win_kv": 48, "sink_tiles": 3, "copy_ngram": 8}
    if with_geometry:
        arm.update({"summary_tiles": 2, "summary_rate": 2,
                    "summary_rates": [2],
                    "think": {"mode": "damped_layer", "steps": 2,
                              "anchor": 0.5, "lo": 4, "hi": 12}})
    torch.save({"model": m.state_dict(), "arm_kw": arm, "steps": 1}, path)


@needs_torch
def test_load_now_restores_geometry():
    fd, path = tempfile.mkstemp(suffix=".pt")
    os.close(fd)
    _tiny_ckpt(path)
    restore = env(REBAR_INTENT_CKPT=path, REBAR_THINK=None, REBAR_TRACE=None)
    reset_decoder()
    try:
        m = D._load()[0]
        assert (m.carry, m.win_kv) == (48, 48), (m.carry, m.win_kv)
        assert m.sink_tiles == 3, m.sink_tiles
        assert m.copy_ngram == 8 and hasattr(m, "copy_beta")
        assert float(m.copy_beta) == 7.5, float(m.copy_beta)
        assert (m.summary_tiles, m.summary_rate) == (2, 2)
        assert m.summary_rates == [2], m.summary_rates
        assert m.summary_conv is not None
        assert float(m.summary_conv.convs["2"].weight.flatten()[0]) == 0.25
        assert (m.think_mode, m.think_steps) == ("damped_layer", 2)
        assert m.think_anchor == 0.5
        assert (m.think_lo, m.think_hi) == (4, 12), (m.think_lo, m.think_hi)
    finally:
        restore()
        os.unlink(path)
        reset_decoder()


@needs_torch
def test_load_now_refuses_summary_weights_without_geometry():
    fd, path = tempfile.mkstemp(suffix=".pt")
    os.close(fd)
    _tiny_ckpt(path, with_geometry=False)
    restore = env(REBAR_INTENT_CKPT=path, REBAR_THINK=None, REBAR_TRACE=None)
    reset_decoder()
    try:
        try:
            D._load_now()
        except RuntimeError as e:
            assert "summary" in str(e), e
        else:
            raise AssertionError("summary_conv weights loaded without geometry")
    finally:
        restore()
        os.unlink(path)
        reset_decoder()


GATES = [
    ("accepts() is a UTF-8 byte ceiling", test_accepts_is_a_byte_ceiling),
    ("_pick_raw mask follows logits device+dtype",
     test_pick_raw_mask_device_and_dtype),
    ("_load identity includes REBAR_THINK", test_think_toggle_reloads),
    ("_load identity includes REBAR_TRACE", test_trace_toggle_reloads),
    ("sampled decode bypasses the answer cache",
     test_stochastic_decode_bypasses_cache),
    ("sample_decode refuses think configs", test_sample_decode_refuses_think),
    ("sample_decode lets EOT terminate", test_sample_decode_allows_eot),
    ("decode_many falls back for an index checkpoint",
     test_decode_many_falls_back_for_index_ckpt),
    ("decode_many serves rows by default and 0 opts out",
     test_decode_many_serve_batch_default_and_opt_out),
    ("a Rust refusal is per checkpoint identity",
     test_backend_retries_after_checkpoint_change),
    ("index checkpoint metadata is detected", test_ckpt_has_index_metadata),
    ("index metadata reads the legacy index key",
     test_ckpt_has_index_metadata_legacy_key),
    ("the decode cache key includes REBAR_COPYGATE",
     test_decode_cache_keys_copygate),
    ("fresh() needs the dump to carry the sidecar's geometry",
     test_fresh_requires_the_dump_to_carry_sidecar_geometry),
    ("_load_now refuses engram weights with no torch loader",
     test_load_now_refuses_engram_weights),
    ("_load_now attaches a residual engram",
     test_load_now_attaches_residual_engram),
    ("_load_now refuses malformed engram geometry",
     test_load_now_refuses_malformed_engram),
    ("cache keys cover grammar/templates/trace",
     test_cache_keys_include_grammar_templates_trace),
    ("the Python picker's logprob is mask-normalized",
     test_python_pick_logprob_is_masked),
    ("the grammar mask is never all-zero", test_keep_mask_is_never_empty),
    ("adjacent slots hand over in the grammar FSM",
     test_grammar_adjacent_slots_hand_over),
    ("the trace hand-off opens the grammar after the marker",
     test_trace_handoff_orders_marker_before_grammar),
    ("the torch picker's logprob is mask-normalized",
     test_torch_pick_logprob_is_masked),
    ("a sidecar is authoritative only for its own identity",
     test_sidecar_authority_needs_identity_and_index),
    ("dump geometry is found wherever it sorts",
     test_dump_geometry_is_found_anywhere),
    ("the shipped dump is still fresh", test_shipped_dump_is_still_fresh),
    ("the batched thread override is scoped",
     test_batch_threads_are_scoped),
    ("_load_now restores arm geometry", test_load_now_restores_geometry),
    ("_load_now refuses summary weights without geometry",
     test_load_now_refuses_summary_weights_without_geometry),
]


def main():
    print("decoder audit: regressions the torch suites did not cover")
    for name, fn in GATES:
        check(name, fn)
    print("DECODER-AUDIT-OK" if not FAILS
          else "DECODER-AUDIT-FAILED: %d gate(s)" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
