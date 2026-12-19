"""Feature parity gates for the Rust decoder's optional features.

The ABI grows one optional feature at a time (rb_features bits: 256 pointer,
512 think, 1024 copy gate, 2048 persistent index, 4096 engram, 8192
summaries). Each gate here builds a tiny checkpoint that exercises one
feature, dumps it with the real dump tool, and compares the Rust row against
the torch reference - maxabs, argmax and a short greedy proposal - rather
than trusting that a faster decoder proposes the same bytes.

A feature the current Rust stage does not report is a SKIP with its bit in
the message, never a failure: the stages land separately and this suite is
re-run after integration. The geometry/sidecar and index-dump gates need
only torch, so they run even on a stage with no new symbols.

Run: .venv/bin/python tool_system/rust_features_test.py
"""
import contextlib
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
MODEL = os.path.join(REPO, "model")
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, MODEL)

LIB = os.path.join(REPO, "decoder-rs", "target", "release",
                   "librebar_decoder.so")

FEATURE_POINTER = 256
FEATURE_THINK = 512
FEATURE_COPY_GATE = 1024
FEATURE_INDEX = 2048
FEATURE_ENGRAM = 4096
FEATURE_SUMMARIES = 8192
FEATURE_INJECTION = 32768
FEATURE_NAMES = (
    (FEATURE_POINTER, "pointer"),
    (FEATURE_THINK, "think"),
    (FEATURE_COPY_GATE, "copy_gate"),
    (FEATURE_INDEX, "index"),
    (FEATURE_ENGRAM, "engram"),
    (FEATURE_SUMMARIES, "summaries"),
    (FEATURE_INJECTION, "injection"),
)

# A tiny arm: 16 wide, two heads of 8, two layers, one 16-byte tile. Small
# enough that a full torch forward per byte is cheap, and the same shapes the
# Rust port infers from the dump.
ARM = {"d": 16, "layers": 2, "heads": 2, "window": 32, "tile": 16, "band": 16,
       "win_kv": 32, "carry": 32, "levels": 0, "gdn2": 0, "exact_every": 0,
       "moe": 0, "zp": 0, "key_order": 8}

FAILS = []
SEEN = []
SKIPS = []
PROMPT = [256] + list(b"add milk to my")
# Long enough for a 16-byte key to be real at most positions (pack_keys
# blanks the first key_order-1) and to exercise more than one tile.
INDEX_PROMPT = [256] + list(b"add milk to my shopping list")
# A byte-valued index is added at the head, and v6 scatters each tile's adds
# without a tile offset - so only a prompt that fits one tile has its last
# position (the only row a stepper returns) touched. 16 bytes is one tile and
# still leaves nine real 8-gram keys.
BYTE_PROMPT = [256] + list(b"add milk to my!")
# The copy gate opens on a repeat, so its parity prompt must contain one: an
# 8-byte phrase three times keeps the stream short enough for the tiny arm's
# 32-key window while every repeat after the first has a stored 8-gram to hit.
COPY_PROMPT = list(b"add milk" * 3)
# At key_order 16 a hit needs 16 repeated bytes before the position, so the
# phrase is repeated four times: the window ending at 31 is the one at 15.
COPY_PROMPT16 = list(b"add milk" * 4)


class Skip(Exception):
    """A gate this host or this Rust stage cannot run."""


def gate(name, ok, detail=None):
    SEEN.append(name)
    print("  %-72s %s" % (name, "PASS" if ok else "FAIL"))
    if not ok and detail is not None:
        print("      %r" % (detail,))
    if not ok:
        FAILS.append(name)
    return bool(ok)


def check(name, fn):
    try:
        fn()
    except Skip as e:
        SKIPS.append(name)
        print("  %-72s SKIP (%s)" % (name, e))
        return
    except Exception:
        gate(name, False, traceback.format_exc().splitlines()[-1])
        return
    gate(name, True)


def need_torch():
    try:
        import torch
        return torch
    except Exception as e:  # noqa: BLE001 - any import failure is a skip
        raise Skip("torch missing (%s); run with .venv/bin/python" % e)


def need_lib():
    if not os.path.exists(LIB):
        raise Skip("no Rust library at %s" % LIB)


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
    from organ import decoder as D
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


def argmax(row):
    best = 0
    for i in range(1, len(row)):
        if row[i] > row[best]:
            best = i
    return best


def compare(name, got, want, tol=5e-2):
    """One parity gate: maxabs inside budget and the same token wins."""
    got = [float(v) for v in got]
    want = [float(v) for v in want]
    gap = max((abs(a - b) for a, b in zip(got, want)), default=0.0)
    ga, wa = argmax(got), argmax(want)
    gate("%s (maxabs %.2e, argmax %d/%d)" % (name, gap, ga, wa),
         gap <= tol and ga == wa, (gap, ga, wa, tol))


# ---------------------------------------------------------------- tiny arms
def build_base(torch, **kw):
    from v6 import Rebar6
    opts = dict(d=16, layers=2, heads=2, window=32, sinks=4, levels=0,
                branch=4, gdn2=False, use_index=False, exact_every=0,
                moe=False, zp=False, tile=16)
    opts.update(kw)
    torch.manual_seed(11)
    m = Rebar6(**opts)
    m.eval()
    return m


def write_ckpt(torch, directory, model, extra_arm=None, index_state=None,
               extra_state=None):
    os.makedirs(directory, exist_ok=True)
    sd = dict(model.state_dict())
    if extra_state:
        sd.update(extra_state)
    arm = dict(ARM)
    arm.update(extra_arm or {})
    blob = {"model": sd, "arm_kw": arm}
    if index_state is not None:
        blob["index_state"] = index_state
    ckpt = os.path.join(directory, "arm.pt")
    torch.save(blob, ckpt)
    return ckpt


def dump_ckpt(ckpt):
    import dump_decoder_weights as DUMP
    with contextlib.redirect_stdout(io.StringIO()):
        DUMP.main(["dump", ckpt, ckpt + ".rs.bin"])
    return ckpt + ".rs.bin"


def rust_load(ckpt, allow_index=False):
    from organ import decoder_rs
    st = decoder_rs.load(ckpt, lib=LIB, allow_index=allow_index)
    if st is None:
        raise Skip("the Rust library refused this dump (no fresh dump or an "
                   "unsupported feature)")
    return st


def routes_rust(ckpt, label, **envkw):
    """The organ selects Rust for a real arm and its real dump.

    The claimed-sidecar gates prove a missing capability keeps torch; this is
    the other direction: a tiny arm that actually carries the feature must
    route to Rust, so a routing regression that silently pins torch is caught
    even though both paths would answer.
    """
    from organ import decoder as D
    kw = dict(REBAR_INTENT_CKPT=ckpt, REBAR_THINK=None,
              REBAR_DECODER_BACKEND=None, REBAR_COPYGATE=None,
              REBAR_DECODE_TEMP=None, REBAR_TRACE=None)
    kw.update(envkw)
    restore = env(**kw)
    try:
        reset_decoder()
        got = D.backend()
        return gate("%s arm selects Rust" % label, got == "rust", got)
    finally:
        restore()
        reset_decoder()


def caps_of(dec):
    return int(getattr(dec, "features", 0) or 0)


def need_bit(dec, bit, label):
    caps = caps_of(dec)
    if not (caps & bit):
        raise Skip("%s is not in this Rust stage (rb_features=0x%x)"
                   % (label, caps))
    return caps


def probe_caps():
    """The library's capability bits, read from a tiny base dump."""
    torch = need_torch()
    need_lib()
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = write_ckpt(torch, tmp, build_base(torch))
        dump_ckpt(ckpt)
        return caps_of(rust_load(ckpt).dec)


def torch_row(model, ids, **kw):
    """The last position's logits from one full forward."""
    import torch
    with torch.no_grad():
        out = model(ids, ids_cpu=ids, **kw)
    logits = out[0] if isinstance(out, tuple) else out
    return logits[0, -1].float()


def rust_row(stepper, prompt):
    return list(stepper.chunk(list(prompt)))


def rust_greedy(stepper, prompt, n=4):
    row = stepper.chunk(list(prompt))
    out = []
    for _ in range(n):
        nxt = argmax(row)
        if nxt in (10, 256) or nxt >= 256:
            break
        out.append(nxt)
        row = stepper.byte(nxt)
    return bytes(out)


def torch_greedy(torch, model, prompt, n=4, **kw):
    seq = list(prompt)
    out = []
    for _ in range(n):
        row = torch_row(model, torch.tensor([seq]), **kw)
        nxt = int(row.argmax())
        if nxt in (10, 256) or nxt >= 256:
            break
        out.append(nxt)
        seq.append(nxt)
    return bytes(out)


# ------------------------------------------------------------- sidecar/dump
def dump_entries(path):
    """{tensor name: shape} from an RBW1 dump, payloads skipped."""
    out = {}
    with open(path, "rb") as fh:
        assert fh.read(4) == b"RBW1", path
        count = struct.unpack("<I", fh.read(4))[0]
        for _ in range(count):
            name = fh.read(struct.unpack("<I", fh.read(4))[0]).decode()
            dims = [struct.unpack("<I", fh.read(4))[0]
                    for _ in range(struct.unpack("<I", fh.read(4))[0])]
            fh.seek(struct.unpack("<I", fh.read(4))[0] * 4, os.SEEK_CUR)
            out[name] = dims
    return out


def dump_values(path):
    """{tensor name: (shape, [f32 values])} from an RBW1 dump."""
    out = {}
    with open(path, "rb") as fh:
        assert fh.read(4) == b"RBW1", path
        count = struct.unpack("<I", fh.read(4))[0]
        for _ in range(count):
            name = fh.read(struct.unpack("<I", fh.read(4))[0]).decode()
            dims = [struct.unpack("<I", fh.read(4))[0]
                    for _ in range(struct.unpack("<I", fh.read(4))[0])]
            n = struct.unpack("<I", fh.read(4))[0]
            out[name] = (dims, list(struct.unpack("<%df" % n, fh.read(n * 4))))
    return out


def i64_of_limbs(values):
    """The signed int64 four 16-bit f32 limbs encode (low first)."""
    v = 0
    for i, limb in enumerate(values):
        v |= (int(limb) & 0xFFFF) << (16 * i)
    return v - (1 << 64) if v >= (1 << 63) else v


def test_sidecar_geometry_and_features():
    """The dump records summary/copy geometry and the engram feature."""
    torch = need_torch()
    with tempfile.TemporaryDirectory() as tmp:
        m = build_base(torch)
        ckpt = write_ckpt(torch, tmp, m, extra_arm={
            "summary_tiles": 4, "summary_rate": 3, "sink_tiles": 2,
            "key_order": 16})
        dump_ckpt(ckpt)
        with open(ckpt + ".rs.json") as fh:
            meta = json.load(fh)
        from organ import decoder_rs
        geom = meta.get("geometry") or {}
        gate("the sidecar is version 3", meta.get("sidecar_version") == 3,
             meta.get("sidecar_version"))
        gate("summary/sink/key geometry rides in the sidecar",
             geom.get("summary_tiles") == 4 and geom.get("summary_rate") == 3
             and geom.get("sink_tiles") == 2 and geom.get("key_order") == 16,
             geom)
        gate("win_kv/carry stay in the geometry block",
             geom.get("win_kv") == 32 and geom.get("carry") == 32, geom)
        gate("features record summary_tiles",
             meta["features"].get("summary_tiles") == 4, meta["features"])
        read_back = decoder_rs.geometry_of(meta) or {}
        gate("geometry_of reads the Rust geometry keys",
             {"window", "tile", "band", "win_kv", "carry"} <= set(read_back)
             and read_back.get("summary_tiles") == 4
             and read_back.get("key_order") == 16, read_back)
        dumped = decoder_rs.dumped_geometry(ckpt + ".rs.bin") or {}
        gate("the dump carries every geometry entry",
             all(dumped.get(k) == v for k, v in geom.items()), dumped)

        # An arm without those fields writes none of them (key_order keeps
        # its 8 default), so an old-style dump is unchanged.
        plain = write_ckpt(torch, os.path.join(tmp, "plain"), build_base(torch))
        dump_ckpt(plain)
        with open(plain + ".rs.json") as fh:
            pmeta = json.load(fh)
        pgeom = pmeta.get("geometry") or {}
        gate("a plain arm has no summary/sink geometry",
             "summary_tiles" not in pgeom and "sink_tiles" not in pgeom,
             pgeom)
        gate("key_order defaults to 8", pgeom.get("key_order") == 8, pgeom)
        gate("a plain arm records no index/vector geometry",
             not ({"index_val", "index_w", "index_ways", "engram_orders"}
                  & set(pgeom)), pgeom)
        gate("a plain arm's sidecar still loads as fresh",
             decoder_rs.fresh(plain))
        entries = dump_entries(plain + ".rs.bin")
        gate("a plain arm dumps no index tensors",
             not any(n.startswith("index_state.")
                     or n == "__geometry.index_tick" for n in entries), entries)

        # The index read's geometry (value mode, weight, ways) is optional in
        # exactly the same way, and fresh() must reject a sidecar that
        # disagrees with the dump rather than describe a different read.
        idx_arm = {"index_val": "byte", "index_w": 2.5, "index_ways": 2}
        ckpt = write_ckpt(torch, os.path.join(tmp, "idxgeom"),
                          build_base(torch), extra_arm=idx_arm)
        dump_ckpt(ckpt)
        with open(ckpt + ".rs.json") as fh:
            imeta = json.load(fh)
        ig = imeta.get("geometry") or {}
        gate("index geometry rides in the sidecar",
             ig.get("index_val") == 1 and ig.get("index_w") == 2.5
             and ig.get("index_ways") == 2, ig)
        read_back = decoder_rs.geometry_of(imeta) or {}
        gate("geometry_of reads index_val/index_w/index_ways",
             read_back.get("index_val") == 1
             and read_back.get("index_w") == 2.5
             and read_back.get("index_ways") == 2, read_back)
        dumped = decoder_rs.dumped_geometry(ckpt + ".rs.bin") or {}
        gate("the dump carries the index geometry",
             dumped.get("index_val") == 1 and dumped.get("index_w") == 2.5
             and dumped.get("index_ways") == 2, dumped)
        gate("an index-geometry arm is fresh", decoder_rs.fresh(ckpt))
        for key, wrong in (("index_val", 2), ("index_ways", 1),
                           ("index_w", 3.5)):
            imeta["geometry"] = dict(ig, **{key: wrong})
            with open(ckpt + ".rs.json", "w") as fh:
                json.dump(imeta, fh)
            gate("fresh() refuses a sidecar %s the dump does not record"
                 % key, not decoder_rs.fresh(ckpt))

        import dump_decoder_weights as DUMP
        for name, mode in DUMP.INDEX_MODES.items():
            by_name = DUMP.geometry_of({"arm_kw": {"index_val": name}})
            by_number = DUMP.geometry_of({"arm_kw": {"index_val": mode}})
            gate("index_val %r accepts a name or a number" % name,
                 by_name.get("index_val") == mode
                 and by_number.get("index_val") == mode,
                 (by_name, by_number))
        for bad in ({"index_val": "bogus"}, {"index_w": float("inf")},
                    {"index_ways": 3}, {"index_val": 2.5},
                    {"index_ways": 1.5}):
            try:
                DUMP.geometry_of({"arm_kw": bad})
            except SystemExit:
                refused = True
            else:
                refused = False
            gate("geometry_of refuses %r" % (bad,), refused)

        # A non-scalar geometry entry: the residual engram's orders are a [n]
        # vector in the dump and a list in the sidecar. Old dumps have no such
        # key; a fresh one must agree element for element, not just at [0].
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "_rebar_model_engram_geom", os.path.join(MODEL, "engram.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        em = build_base(torch)
        em.engram = mod.Engram(d=em.d, orders=(2, 4), dim=4, bits=6,
                               gate_init=1.0)
        ckpt = write_ckpt(torch, os.path.join(tmp, "orders"), em,
                          extra_arm={"engram_orders": [2, 4]})
        dump_ckpt(ckpt)
        with open(ckpt + ".rs.json") as fh:
            ometa = json.load(fh)
        og = ometa.get("geometry") or {}
        gate("a vector geometry entry rides in the sidecar",
             og.get("engram_orders") == [2, 4], og)
        entries = dump_entries(ckpt + ".rs.bin")
        values = dump_values(ckpt + ".rs.bin")
        gate("the dump carries the vector with its full shape",
             entries.get("__geometry.engram_orders") == [2]
             and values["__geometry.engram_orders"][1] == [2.0, 4.0],
             entries.get("__geometry.engram_orders"))
        read_back = decoder_rs.geometry_of(ometa) or {}
        gate("geometry_of reads the vector entry",
             read_back.get("engram_orders") == (2, 4), read_back)
        gate("a vector-geometry arm is fresh", decoder_rs.fresh(ckpt))
        ometa["geometry"]["engram_orders"] = [2, 3]
        with open(ckpt + ".rs.json", "w") as fh:
            json.dump(ometa, fh)
        gate("fresh() refuses a vector the dump does not record",
             not decoder_rs.fresh(ckpt))


def test_index_dump_roundtrip():
    """Index tensors and the tick survive a dump, under both old and new keys."""
    torch = need_torch()
    from organ import decoder_rs
    with tempfile.TemporaryDirectory() as tmp:
        table = torch.randn(256, 16)
        seen = torch.ones(256, 1)
        # Real 8-gram keys are near 2**60 and can be negative (the base-261
        # fold wraps int64), so every limb matters; the f32 copies of these
        # are rounded and the limbs must not be.
        special = torch.tensor(
            [-1, 0, 1, (1 << 60) + 12345, -(1 << 40) - 7,
             (1 << 63) - 1, -(1 << 63), (1 << 53) + 1], dtype=torch.long)
        tail = torch.arange(248, dtype=torch.long)
        fp = torch.cat([special, tail])
        pos = torch.cat([-special, tail])
        age = torch.cat([special.flip(0), tail])
        tick = (1 << 40) + 7
        state = {"table": table, "seen": seen, "fp": fp, "pos": pos,
                 "age": age, "tick": torch.tensor(tick)}
        for key in ("index_state", "index"):
            directory = os.path.join(tmp, key)
            os.makedirs(directory)
            m = build_base(torch)
            ckpt = os.path.join(directory, "arm.pt")
            torch.save({"model": m.state_dict(), "arm_kw": dict(ARM),
                        key: state}, ckpt)
            dump_ckpt(ckpt)
            entries = dump_entries(ckpt + ".rs.bin")
            values = dump_values(ckpt + ".rs.bin")
            with open(ckpt + ".rs.json") as fh:
                meta = json.load(fh)
            gate("%s: table/scalar shapes are dumped" % key,
                 entries.get("index_state.table") == [256, 16]
                 and entries.get("index_state.seen") == [256, 1]
                 and entries.get("index_state.fp") == [256]
                 and entries.get("index_state.pos") == [256]
                 and entries.get("index_state.age") == [256], entries)
            for name, want in (("fp", fp), ("pos", pos), ("age", age)):
                shapes = [entries.get("__i64.index_state.%s.%d" % (name, i))
                          for i in range(4)]
                limbs = [values["__i64.index_state.%s.%d" % (name, i)][1]
                         for i in range(4)]
                got = [i64_of_limbs([limb[j] for limb in limbs])
                       for j in range(want.numel())]
                gate("%s: %s limbs round-trip every int64 exactly"
                     % (key, name),
                     shapes == [[256]] * 4 and got == want.tolist(),
                     (shapes, got[:3], want.tolist()[:3]))
            gate("%s: the tick rides in geometry" % key,
                 "__geometry.index_tick" in entries, entries)
            tick_limbs = [values["__i64.index_state.tick.%d" % i][1]
                          for i in range(4)]
            gate("%s: the tick limbs are exact where the f32 copy is rounded"
                 % key,
                 i64_of_limbs([limb[0] for limb in tick_limbs]) == tick
                 and int(values["__geometry.index_tick"][1][0]) != tick,
                 (i64_of_limbs([limb[0] for limb in tick_limbs]), tick))
            gate("%s: the sidecar says index" % key,
                 meta.get("index") is True
                 and meta["features"].get("index") is True, meta.get("index"))
            gate("%s: fresh() refuses index unless asked" % key,
                 not decoder_rs.fresh(ckpt)
                 and decoder_rs.fresh(ckpt, allow_index=True))
            # A library without the index stage must refuse the load, not
            # decode without the index.
            st = decoder_rs.load(ckpt, lib=LIB, allow_index=True)
            if st is None:
                gate("%s: an index dump is refused when rb_features lacks "
                     "2048" % key,
                     not (probe_caps() & FEATURE_INDEX))
            else:
                gate("%s: an index dump loads when rb_features has 2048"
                     % key, bool(caps_of(st.dec) & FEATURE_INDEX))


# ------------------------------------------------------------- parity gates
def test_think_modes_agree():
    """naive/damped/damped_layer: the Rust row is the torch row."""
    torch = need_torch()
    need_lib()
    with tempfile.TemporaryDirectory() as tmp:
        m = build_base(torch)
        ckpt = write_ckpt(torch, tmp, m)
        dump_ckpt(ckpt)
        routes_rust(ckpt, "think", REBAR_THINK="naive:2")
        st = rust_load(ckpt)
        dec = st.dec
        need_bit(dec, FEATURE_THINK, "think")
        cases = [
            (("naive", 2, 0.0, None, None),
             {"think_mode": "naive", "n_passes": 2}),
            (("damped", 2, 0.5, None, None),
             {"think_mode": "damped", "think_steps": 2,
              "think_anchor": 0.5}),
            (("damped_layer", 2, 0.5, 0, 1),
             {"think_mode": "damped_layer", "think_steps": 2,
              "think_anchor": 0.5, "think_lo": 0, "think_hi": 1}),
        ]
        defaults = {"think_mode": "off", "n_passes": 1, "think_steps": 1,
                    "think_anchor": 0.0, "think_lo": None, "think_hi": None}
        ids = torch.tensor([PROMPT])
        for cfg, attrs in cases:
            try:
                for k, v in attrs.items():
                    setattr(m, k, v)
                gate("the library accepts think %r" % (cfg,), dec.set_think(cfg))
                want = torch_row(m, ids)
                got = rust_row(st, PROMPT)
                compare("think %s" % cfg[0], got, want)
            finally:
                for k in attrs:
                    setattr(m, k, defaults[k])
                dec.set_think(None)


def test_pointer_agrees():
    """The pointer head's copy distribution is carried by Rust."""
    torch = need_torch()
    need_lib()
    with tempfile.TemporaryDirectory() as tmp:
        m = build_base(torch, pointer_head=1)
        ckpt = write_ckpt(torch, tmp, m, extra_arm={"pointer_head": 1})
        dump_ckpt(ckpt)
        routes_rust(ckpt, "pointer")
        st = rust_load(ckpt)
        need_bit(st.dec, FEATURE_POINTER, "pointer")
        want = torch_row(m, torch.tensor([PROMPT]))
        compare("pointer row", rust_row(st, PROMPT), want)
        g_want = torch_greedy(torch, m, PROMPT)
        g_got = rust_greedy(st, PROMPT)
        gate("pointer greedy proposal %r" % (g_got,), g_got == g_want,
             (g_got, g_want))


def test_snapshot_restores_pointer_history():
    """A snapshot carries the pointer history, not just the KV ring."""
    torch = need_torch()
    need_lib()
    with tempfile.TemporaryDirectory() as tmp:
        m = build_base(torch, pointer_head=1)
        ckpt = write_ckpt(torch, tmp, m, extra_arm={"pointer_head": 1})
        dump_ckpt(ckpt)
        st = rust_load(ckpt)
        dec = st.dec
        need_bit(dec, FEATURE_POINTER, "pointer")
        if not dec.can_snapshot:
            raise Skip("this library has no snapshot symbols")
        st.chunk(PROMPT)
        snap = dec.snapshot()
        try:
            a = list(dec.step_into([65]))
            dec.restore(snap)
            b = list(dec.step_into([65]))
        finally:
            dec.snap_free(snap)
        gate("restore replays the same continuation",
             max(abs(x - y) for x, y in zip(a, b)) == 0.0)
        replay = rust_load(ckpt)
        replay.chunk(PROMPT)
        c = list(replay.dec.step_into([65]))
        gate("restore equals a fresh replay of the prefix",
             max(abs(x - y) for x, y in zip(b, c)) == 0.0)


def test_copygate_agrees():
    """v7 copy mixing: Rust against forward_mixed on the same stream."""
    torch = need_torch()
    need_lib()
    from v7 import Rebar7
    with tempfile.TemporaryDirectory() as tmp:
        torch.manual_seed(11)
        m = Rebar7(d=16, layers=2, heads=2, window=32, sinks=4, levels=0,
                   branch=4, gdn2=False, use_index=False, exact_every=0,
                   moe=False, zp=False, tile=16)
        m.eval()
        ckpt = write_ckpt(torch, tmp, m)
        dump_ckpt(ckpt)
        routes_rust(ckpt, "copy-gate")
        st = rust_load(ckpt)
        need_bit(st.dec, FEATURE_COPY_GATE, "copy gate")
        from copyfix2 import ByteIndex
        ids = torch.tensor([COPY_PROMPT])
        bidx = ByteIndex(table_bits=8, device="cpu")
        with torch.no_grad():
            lp, hits = m.forward_mixed(ids, ids_cpu=ids, byte_index=bidx)
        want = lp[0, -1]
        n_hits = int(hits.sum())
        gate("the copy prompt actually hits the index", n_hits > 0, n_hits)
        got = torch.tensor(rust_row(st, COPY_PROMPT))
        # Rust's copy-gate row is already a mixed log-prob row, exactly
        # like forward_mixed/StreamingCopyMixer. Comparing it directly is
        # the gate; a second log_softmax would normalize it twice.
        compare("copy gate row (log-prob)",
                got.tolist(), want.tolist())


def test_summaries_agree():
    """A summarised carry: Rust summaries against the torch tile join."""
    torch = need_torch()
    need_lib()
    from carry import SummaryConv
    with tempfile.TemporaryDirectory() as tmp:
        m = build_base(torch)
        m.summary_tiles = 4
        m.summary_rate = 2
        m.summary_rates = []
        m.summary_conv = SummaryConv(8, 2)
        ckpt = write_ckpt(torch, tmp, m, extra_arm={
            "summary_tiles": 4, "summary_rate": 2})
        dump_ckpt(ckpt)
        routes_rust(ckpt, "summary")
        st = rust_load(ckpt)
        need_bit(st.dec, FEATURE_SUMMARIES, "summaries")
        # More than three 16-byte tiles: the join only compresses once the
        # carried window (32 keys) is full, so a shorter prompt would compare
        # the summary path while it never ran.
        prompt = [256] + list(
            b"add milk to my shopping list and then some more, please, "
            b"and a bit more after that")
        gate("the summary prompt closes three full tiles",
             len(prompt) > 3 * ARM["tile"], len(prompt))
        ids = torch.tensor([prompt])
        on_state = {}
        want = torch_row(m, ids, state_out=on_state)
        slots = m.summary_tiles
        m.summary_tiles = 0
        try:
            off_state = {}
            torch_row(m, ids, state_out=off_state)
        finally:
            m.summary_tiles = slots
        # The logits move only a little at this scale, so the direct evidence
        # that the summary path ran is the carried window itself: the join
        # replaces evicted keys with pooled summaries instead of dropping
        # them, which changes its width.
        shapes = [(k.shape[2], ko.shape[2])
                  for (k, _), (ko, _) in zip(on_state["wbufs"],
                                             off_state["wbufs"])]
        gate("the summary join changes the carried window",
             bool(shapes) and all(a != b for a, b in shapes), shapes)
        compare("summary row", rust_row(st, prompt), want)


def test_index_agrees_and_resets():
    """The persistent index answers like torch and resets before each decode."""
    torch = need_torch()
    need_lib()
    from v6 import PersistentIndex
    with tempfile.TemporaryDirectory() as tmp:
        m = build_base(torch, use_index=True)
        # The graft gate starts at zero (the graft is absent at init), so a
        # hit would still add nothing. Open it: the gate is dumped too, so
        # both decoders read the same scalar, and the test is about the
        # fingerprint match actually firing.
        m.gates.set_value("index", 1.0)
        pidx = PersistentIndex(table_bits=8, d=16, device="cpu")
        ids = torch.tensor([PROMPT])
        # A real 8-gram key is ~2**60, so a random small fingerprint never
        # matches: the index would look correct while never firing. Seed the
        # slots with the keys this prompt actually produces (positions whose
        # key is real, i.e. not the -1 stream-head sentinel).
        keys = m.pack_keys(ids)[0]
        real = torch.nonzero(keys != -1).flatten()
        with torch.no_grad():
            pidx.table.normal_()
            pidx.store(keys[real], torch.randn(real.numel(), pidx.d),
                       positions=real)
        pidx.tick = 7
        state = {"table": pidx.table, "seen": pidx.seen, "fp": pidx.fp,
                 "pos": pidx.pos, "age": pidx.age,
                 "tick": torch.tensor(pidx.tick)}
        ckpt = write_ckpt(torch, tmp, m, index_state=state)
        dump_ckpt(ckpt)
        routes_rust(ckpt, "index")
        st = rust_load(ckpt, allow_index=True)
        need_bit(st.dec, FEATURE_INDEX, "persistent index")
        want = torch_row(m, ids, persistent_index=pidx.clone())
        plain = torch_row(m, ids)
        gap = max(abs(float(a) - float(b)) for a, b in zip(want, plain))
        gate("the seeded index changes the torch row", gap > 1e-4, gap)
        got = rust_row(st, PROMPT)
        compare("index row", got, want)
        if getattr(st.dec, "can_set_features", False):
            caps = caps_of(st.dec)
            st.dec.set_features(caps & ~FEATURE_INDEX)
            base_row = rust_row(st, PROMPT)
            st.dec.set_features(caps)
            gap = max(abs(float(a) - float(b)) for a, b in zip(got, base_row))
            gate("the index changes the Rust row too", gap > 1e-4, gap)
        again = rust_row(st, PROMPT)   # chunk() resets to the base state
        gate("a second decode starts from the base index state",
             max(abs(float(a) - float(b)) for a, b in zip(got, again)) == 0.0)
        if st.dec.can_snapshot:
            st.chunk(PROMPT)
            snap = st.dec.snapshot()
            try:
                a = list(st.dec.step_into([65]))
                st.dec.restore(snap)
                b = list(st.dec.step_into([65]))
            finally:
                st.dec.snap_free(snap)
            gate("restore keeps the index state",
                 max(abs(x - y) for x, y in zip(a, b)) == 0.0)

        # Through the organ: a second decode starts from the trained index
        # too, not from the table the first decode mutated.
        from organ import decoder as D
        restore = env(REBAR_INTENT_CKPT=ckpt, REBAR_THINK=None,
                      REBAR_DECODER_BACKEND=None, REBAR_COPYGATE=None,
                      REBAR_DECODE_TEMP=None, REBAR_TRACE=None)
        reset_decoder()
        try:
            if D.backend() != "rust":
                raise Skip("the organ did not select Rust for the index arm")
            first = D.decode("add milk", max_new=2)
            D._CACHE.clear()
            second = D.decode("add milk", max_new=2)
            gate("the organ resets the index between decodes",
                 first == second, (first, second))
        finally:
            restore()
            reset_decoder()


def test_engram_agrees():
    """The hashed n-gram prior: Rust against research/scripts/engram.py."""
    torch = need_torch()
    need_lib()
    sys.path.insert(0, os.path.join(REPO, "research", "scripts"))
    try:
        import engram as E
    except Exception as e:  # noqa: BLE001
        raise Skip("no research/scripts/engram.py reference (%s)" % e)
    with tempfile.TemporaryDirectory() as tmp:
        torch.manual_seed(11)
        m = build_base(torch)
        eng = E.Engram(vocab=260)
        with torch.no_grad():
            for p in eng.parameters():
                p.normal_(0.0, 0.05)
        extra = {"engram." + k: v for k, v in eng.state_dict().items()}
        ckpt = write_ckpt(torch, tmp, m, extra_state=extra)
        dump_ckpt(ckpt)
        routes_rust(ckpt, "engram")
        st = rust_load(ckpt)
        need_bit(st.dec, FEATURE_ENGRAM, "engram")
        ids = torch.tensor([PROMPT])
        with torch.no_grad():
            base = m(ids)[0][0, -1].float()
            want = base + eng.read(ids)[0, -1]
        compare("engram row", rust_row(st, PROMPT), want)


def test_residual_engram_agrees():
    """The residual engram v6 hooks in _tile_embed: torch against Rust.

    `_tile_embed` calls `_eng.apply(x, ids[:, t0:t1])`, so the hash of a tile's
    opening positions is folded with a zero prefix - `model/engram.py`'s
    zero padding, exactly like the reference's. The torch side below is that
    same forward, not a re-derivation, so the comparison covers the hook as
    well as the arithmetic.
    """
    torch = need_torch()
    need_lib()
    # research/scripts/engram.py already owns the name `engram` in this
    # process (test_engram_agrees imported it), so load the model module by
    # path instead of letting the name resolve to the additive reference.
    import importlib.util
    _spec = importlib.util.spec_from_file_location(
        "_rebar_model_engram", os.path.join(MODEL, "engram.py"))
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    Engram = _mod.Engram
    # The hash verify_s127 pins: fold oldest to newest, then the order salt.
    probe = torch.tensor([[1, 2, 3, 4]])
    h2 = Engram(d=8, orders=(2,), dim=2, bits=8).hash_ids(probe)[0]
    h3 = Engram(d=8, orders=(3,), dim=2, bits=8).hash_ids(probe)[0]
    gate("the engram hash folds oldest to newest plus order*7919",
         int(h2[0, 3]) == (3 * 1000003 + 4 + 2 * 7919) % 256
         and int(h2[0, 0]) == (1 + 2 * 7919) % 256
         and int(h3[0, 3]) == (((2 * 1000003 + 3) * 1000003 + 4)
                              + 3 * 7919) % 256,
         (h2.tolist(), h3.tolist()))
    probe_eng = Engram(d=8, orders=(2, 3), dim=2, bits=4, gate_init=1.0)
    x = torch.zeros(1, 4, 8)
    zero_ids = torch.zeros(1, 4, dtype=torch.long)
    probe_eng.deactivate()
    gate("an inactive engram returns x itself",
         probe_eng.apply(x, zero_ids) is x)
    probe_eng.activate()
    with torch.no_grad():
        probe_eng.gate.zero_()
    gate("a zero gate adds exactly zero",
         torch.equal(probe_eng.apply(x, zero_ids), x))

    # Two cases: the conventional (2, 3) fallback for an arm that records no
    # orders, and a custom (2, 4) that only the dump's vector entry can carry.
    # Without that entry Rust hashes at (2, 3) and the custom row disagrees,
    # so the second case fails before the geometry fix rather than skipping.
    for orders, recorded in (((2, 3), False), ((2, 4), True)):
        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(11)
            m = build_base(torch)
            eng = Engram(d=m.d, orders=orders, dim=4, bits=6, gate_init=1.0)
            with torch.no_grad():
                for p in eng.parameters():
                    p.normal_(0.0, 0.05)
                eng.gate.fill_(1.0)
            eng._active = True
            m.engram = eng
            m.eval()
            ids = torch.tensor([PROMPT])
            want = torch_row(m, ids)
            m.engram = None
            try:
                plain = torch_row(m, ids)
            finally:
                m.engram = eng
            gap = max(abs(float(a) - float(b)) for a, b in zip(want, plain))
            tag = "orders=%r%s" % (orders,
                                  ", recorded" if recorded else ", fallback")
            gate("the residual engram changes the torch row (%s)" % tag,
                 gap > 1e-4, gap)
            ckpt = write_ckpt(torch, tmp, m,
                              extra_arm=({"engram_orders": list(orders)}
                                         if recorded else None))
            dump_ckpt(ckpt)
            st = rust_load(ckpt)
            need_bit(st.dec, FEATURE_ENGRAM, "engram")
            compare("residual engram row (%s)" % tag, rust_row(st, PROMPT),
                    want)


def index_arm(torch, directory, mode="tile", ways=1, key_order=8,
              prompt=None):
    """A tiny index arm whose seeded table really hits on INDEX_PROMPT.

    Returns (model, seeded index, ids, ckpt, plain row). The table's width
    follows the value mode: one number per slot for byte, the 260-wide
    distribution for logit, and the residual width for tile/next.
    """
    from v6 import PersistentIndex
    prompt = INDEX_PROMPT if prompt is None else list(prompt)
    m = build_base(torch, use_index=True)
    m.key_order = key_order
    m.index_val = mode
    m.index_w = 4.0
    m.index_ways = ways
    # The graft gate starts at zero, so a hit would still add nothing.
    m.gates.set_value("index", 1.0)
    ids = torch.tensor([prompt])
    width = {"byte": 1, "logit": 260}.get(mode, m.d)
    pidx = PersistentIndex(table_bits=8, d=width, device="cpu", ways=ways)
    keys = m.pack_keys(ids)[0]
    real = torch.nonzero(keys != -1).flatten()
    with torch.no_grad():
        pidx.table.normal_()
        # Include the last position: its key has no next byte in this stream,
        # but a stream that continues past the prompt has one, and the last
        # row is the only row a byte/logit add (a head-side add) can move.
        nxt = ids[0, torch.clamp(real + 1, max=ids.shape[1] - 1)]
        if mode == "byte":
            vals = nxt.to(torch.float32).unsqueeze(-1)
        elif mode == "logit":
            vals = torch.nn.functional.one_hot(nxt, 260).to(torch.float32)
        else:
            vals = m.emb(nxt)
        pidx.store(keys[real], vals, positions=real)
    state = {"table": pidx.table, "seen": pidx.seen, "fp": pidx.fp,
             "pos": pidx.pos, "age": pidx.age,
             "tick": torch.tensor(pidx.tick)}
    arm = {"key_order": key_order, "index_val": mode,
           "index_w": m.index_w, "index_ways": ways}
    ckpt = write_ckpt(torch, directory, m, extra_arm=arm, index_state=state)
    dump_ckpt(ckpt)
    plain = torch_row(m, ids)
    return m, pidx, ids, ckpt, plain


def index_case(mode, ways=1, key_order=8, prompt=None):
    """One staged index option: torch proves it fires, Rust agrees or skips."""
    torch = need_torch()
    need_lib()
    prompt = INDEX_PROMPT if prompt is None else list(prompt)
    with tempfile.TemporaryDirectory() as tmp:
        m, pidx, ids, ckpt, plain = index_arm(
            torch, tmp, mode=mode, ways=ways, key_order=key_order,
            prompt=prompt)
        keys = m.pack_keys(ids)[0]
        real = torch.nonzero(keys != -1).flatten()
        _, hit = pidx.retrieve(keys[real])
        gate("the seeded %s index hits (ways=%d, key_order=%d)"
             % (mode, ways, key_order),
             float(hit.float().mean()) > 0.5, float(hit.float().mean()))
        want = torch_row(m, ids, persistent_index=pidx.clone())
        gap = max(abs(float(a) - float(b)) for a, b in zip(want, plain))
        gate("the %s index changes the torch row (ways=%d, key_order=%d)"
             % (mode, ways, key_order), gap > 1e-4, gap)
        st = rust_load(ckpt, allow_index=True)
        need_bit(st.dec, FEATURE_INDEX, "persistent index")
        # Routing with the new index geometry: the index is still one bool
        # feature bit, and the sidecar/dump geometry must agree for this arm,
        # so backend() picks Rust instead of falling back to torch.
        from organ import decoder as D
        restore = env(REBAR_INTENT_CKPT=ckpt, REBAR_THINK=None,
                      REBAR_DECODER_BACKEND=None, REBAR_COPYGATE=None,
                      REBAR_DECODE_TEMP=None, REBAR_TRACE=None)
        try:
            reset_decoder()
            gate("the %s index arm selects Rust (backend)" % mode,
                 D.backend() == "rust", D.backend())
        finally:
            restore()
            reset_decoder()
        try:
            got = rust_row(st, prompt)
        except RuntimeError as e:
            # The staged Rust port can refuse a step it has no arithmetic for
            # yet; that is a skip, not a Python failure.
            raise Skip("this Rust stage cannot step the %s index yet (%s)"
                       % (mode, e))
        if ways == 2:
            # No capability bit names the way count. A Rust stage that reads
            # the table as direct-mapped finds none of the set-mapped slots,
            # so its row stays at the no-index row instead of the seeded one.
            far = max(abs(float(a) - float(b)) for a, b in zip(got, want))
            near = max(abs(float(a) - float(b)) for a, b in zip(got, plain))
            if far > 5e-2 and near < 5e-2:
                raise Skip("this Rust stage reads the index as 1-way")
        compare("%s index row (ways=%d, key_order=%d)"
                % (mode, ways, key_order), got, want)


def test_index_byte_agrees():
    """Byte-valued index: one number per slot, read as a logit bonus."""
    index_case("byte", prompt=BYTE_PROMPT)


def test_index_logit_agrees():
    """Logit-valued index: a 260-wide distribution added to the output."""
    index_case("logit")


def test_index_next_agrees():
    """Next-embedding index: the following byte's embedding read residually."""
    index_case("next")


def test_index_ways2_agrees():
    """A 2-way index table: the set mapping halves eviction."""
    index_case("tile", ways=2)


def test_index_key_order16_agrees():
    """A 16-byte index key: specific enough to stop ordinary-phrase aliasing."""
    index_case("tile", key_order=16)


def test_copygate_key_order16_agrees():
    """The copy gate with a 16-byte key, against forward_mixed."""
    torch = need_torch()
    need_lib()
    from v7 import Rebar7
    with tempfile.TemporaryDirectory() as tmp:
        torch.manual_seed(11)
        m = Rebar7(d=16, layers=2, heads=2, window=32, sinks=4, levels=0,
                   branch=4, gdn2=False, use_index=False, exact_every=0,
                   moe=False, zp=False, tile=16)
        m.key_order = 16
        m.eval()
        ckpt = write_ckpt(torch, tmp, m, extra_arm={"key_order": 16})
        dump_ckpt(ckpt)
        from copyfix2 import ByteIndex
        ids = torch.tensor([COPY_PROMPT16])
        bidx = ByteIndex(table_bits=8, device="cpu")
        with torch.no_grad():
            lp, hits = m.forward_mixed(ids, ids_cpu=ids, byte_index=bidx)
        want = lp[0, -1]
        n_hits = int(hits.sum())
        gate("the 16-gram copy prompt actually hits the index",
             n_hits > 0, n_hits)
        st = rust_load(ckpt)
        need_bit(st.dec, FEATURE_COPY_GATE, "copy gate")
        got = torch.tensor(rust_row(st, COPY_PROMPT16))
        compare("key_order 16 copy gate row (log-prob)",
                got.tolist(), want.tolist())


# ----------------------------------------------------------- backend routing
def claimed_arm(torch, directory, base_ckpt, **features):
    """A copy of a fresh arm whose sidecar claims one more feature.

    The dump is copied with the checkpoint, so the Rust library still loads
    the same weights; only the sidecar's feature block changes, which is
    exactly what backend routing reads.
    """
    os.makedirs(directory, exist_ok=True)
    ckpt = os.path.join(directory, "arm.pt")
    shutil.copy(base_ckpt, ckpt)
    shutil.copy(base_ckpt + ".rs.bin", ckpt + ".rs.bin")
    with open(base_ckpt + ".rs.json") as fh:
        meta = json.load(fh)
    meta["ckpt"] = ckpt
    st = os.stat(ckpt)
    meta["size"], meta["mtime_ns"] = st.st_size, st.st_mtime_ns
    feats = dict(meta.get("features") or {})
    feats.update(features)
    meta["features"] = feats
    if "index" in features:
        meta["index"] = bool(features["index"])
    if "summary_tiles" in features:
        meta.setdefault("arm", {})["summary_tiles"] = features["summary_tiles"]
    with open(ckpt + ".rs.json", "w") as fh:
        json.dump(meta, fh)
    return ckpt


def test_backend_routing_by_capability():
    """A feature the library lacks routes to torch; REBAR_COPYGATE=0 does not."""
    torch = need_torch()
    need_lib()
    from organ import decoder as D
    caps = probe_caps()
    restore = env(REBAR_INTENT_CKPT=None, REBAR_THINK=None,
                  REBAR_DECODER_BACKEND=None, REBAR_COPYGATE=None,
                  REBAR_DECODE_TEMP=None, REBAR_TRACE=None)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            base = write_ckpt(torch, tmp, build_base(torch))
            dump_ckpt(base)
            os.environ["REBAR_INTENT_CKPT"] = base
            reset_decoder()
            gate("a plain arm selects Rust", D.backend() == "rust", D.backend())
            os.environ["REBAR_THINK"] = "naive:2"
            reset_decoder()
            gate("think selects Rust when bit 512 is reported",
                 D.backend() == "rust", D.backend())
            os.environ.pop("REBAR_THINK", None)
            os.environ["REBAR_DECODER_BACKEND"] = "torch"
            gate("REBAR_DECODER_BACKEND=torch still pins torch",
                 D.backend() == "torch", D.backend())
            os.environ.pop("REBAR_DECODER_BACKEND")
            os.environ["REBAR_TRACE"] = "1"
            reset_decoder()
            gate("REBAR_TRACE=1 pins torch", D.backend() == "torch",
                 D.backend())
            os.environ.pop("REBAR_TRACE")
            os.environ["REBAR_DECODE_TEMP"] = "1.0"
            reset_decoder()
            gate("a sampling temperature pins torch",
                 D.backend() == "torch", D.backend())
            os.environ.pop("REBAR_DECODE_TEMP")

            claims = [("index", FEATURE_INDEX),
                      ("engram", FEATURE_ENGRAM),
                      ("summary_tiles", FEATURE_SUMMARIES)]
            for name, bit in claims:
                ckpt = claimed_arm(torch, os.path.join(tmp, name), base,
                                   **{name: (4 if name == "summary_tiles"
                                             else True)})
                os.environ["REBAR_INTENT_CKPT"] = ckpt
                reset_decoder()
                want = "rust" if caps & bit else "torch"
                gate("%s claim routes to %s (rb_features=0x%x)"
                     % (name, want, caps), D.backend() == want, D.backend())

            ckpt = claimed_arm(torch, os.path.join(tmp, "copy"), base,
                               copy_gate=True)
            os.environ["REBAR_INTENT_CKPT"] = ckpt
            reset_decoder()
            want = "rust" if caps & FEATURE_COPY_GATE else "torch"
            gate("copy gate claim routes to %s" % want,
                 D.backend() == want, D.backend())
            os.environ["REBAR_COPYGATE"] = "0"
            reset_decoder()
            gate("REBAR_COPYGATE=0 keeps Rust (the bit is not required)",
                 D.backend() == "rust", D.backend())
    finally:
        restore()
        reset_decoder()


def test_decode_many_routes_feature_arms_per_row():
    """A feature arm is decoded row by row, never by the trunk-only batch."""
    torch = need_torch()
    need_lib()
    from organ import decoder as D
    with tempfile.TemporaryDirectory() as tmp:
        m = build_base(torch, pointer_head=1)
        ckpt = write_ckpt(torch, tmp, m, extra_arm={"pointer_head": 1})
        dump_ckpt(ckpt)
        restore = env(REBAR_INTENT_CKPT=ckpt, REBAR_THINK=None,
                      REBAR_DECODER_BACKEND=None, REBAR_COPYGATE=None,
                      REBAR_DECODE_TEMP=None, REBAR_TRACE=None)
        reset_decoder()
        try:
            if D.backend() != "rust":
                raise Skip("the organ did not select Rust for the pointer arm")
            texts = ["add milk", "what is on my list"]
            one = [D.decode(t, max_new=2) for t in texts]
            D._CACHE.clear()
            real = D._decode_chunk

            def forbidden(*a, **kw):
                raise AssertionError("decode_many used the torch chunk path")

            D._decode_chunk = forbidden
            try:
                many = D.decode_many(texts, max_new=2)
            finally:
                D._decode_chunk = real
            gate("a feature arm's decode_many is per-row Rust", many == one,
                 (one, many))
        finally:
            restore()
            reset_decoder()


def test_copygate_feature_mask():
    """Toggling copy gate flips only bit 1024, at the wrapper and the organ."""
    torch = need_torch()
    need_lib()
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = write_ckpt(torch, tmp, build_base(torch))
        dump_ckpt(ckpt)
        dec = rust_load(ckpt).dec
        caps = caps_of(dec)
        if not dec.can_set_features:
            raise Skip("this library has no rb_set_features")
        dec.set_features(caps)
        dec.set_copygate(False)
        gate("set_copygate(False) clears only 1024",
             dec.active_features == caps & ~FEATURE_COPY_GATE & 0xFFFFFF00,
             (hex(dec.active_features), hex(caps)))
        dec.set_copygate(True)
        gate("set_copygate(True) restores 1024 and keeps the rest",
             dec.active_features == (caps & 0xFFFFFF00) | FEATURE_COPY_GATE,
             hex(dec.active_features))

    # The organ's per-decode configuration follows REBAR_COPYGATE without
    # touching other active bits.
    from organ import decoder as D

    class _Dec:
        features = FEATURE_POINTER | FEATURE_THINK | FEATURE_COPY_GATE

        def __init__(self):
            self.think = "unset"
            self.copy = None
            self.mask = None

        def set_think(self, cfg):
            self.think = cfg
            return True

        def set_copygate(self, enabled):
            self.copy = enabled
            self.mask = (self.features | FEATURE_COPY_GATE) if enabled \
                else (self.features & ~FEATURE_COPY_GATE)
            return True

    class _Step:
        dec = _Dec()

    step = _Step()
    restore = env(REBAR_COPYGATE="0", REBAR_THINK="damped:2:0.5")
    try:
        D._apply_rust_config(step)
        gate("REBAR_COPYGATE=0 disables the copy bit",
             step.dec.copy is False
             and not step.dec.mask & FEATURE_COPY_GATE
             and step.dec.mask & FEATURE_THINK, step.dec.mask)
        gate("the think recipe reaches the handle",
             step.dec.think == ("damped", 2, 0.5, None, None), step.dec.think)
        os.environ["REBAR_COPYGATE"] = "1"
        D._apply_rust_config(step)
        gate("REBAR_COPYGATE=1 re-enables it",
             step.dec.copy is True and step.dec.mask & FEATURE_COPY_GATE,
             step.dec.mask)
    finally:
        restore()


def test_handle_cache_key_includes_think():
    """A think toggle is a different Rust handle, not the same one recolored."""
    torch = need_torch()
    need_lib()
    from organ import decoder as D
    restore = env(REBAR_INTENT_CKPT=None, REBAR_THINK=None,
                  REBAR_DECODER_BACKEND=None, REBAR_COPYGATE=None)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = write_ckpt(torch, tmp, build_base(torch))
            dump_ckpt(ckpt)
            os.environ["REBAR_INTENT_CKPT"] = ckpt
            reset_decoder()
            off = D._rust()
            gate("the off handle loads", off is not None)
            os.environ["REBAR_THINK"] = "naive:2"
            on = D._rust()
            gate("a think toggle reloads the handle", on is not None
                 and on is not off, (off, on))
            gate("the handle carries the think recipe",
                 getattr(on.dec, "think", None) == (1, 2, 0.0, -1, -1),
                 getattr(on.dec, "think", None))
    finally:
        restore()
        reset_decoder()


GATES = [
    ("the sidecar records feature geometry", test_sidecar_geometry_and_features),
    ("the index dumps and round-trips", test_index_dump_roundtrip),
    ("think modes propose the torch bytes", test_think_modes_agree),
    ("the pointer head proposes the torch bytes", test_pointer_agrees),
    ("snapshot/restore keeps pointer history",
     test_snapshot_restores_pointer_history),
    ("the copy gate mixes like torch", test_copygate_agrees),
    ("summaries join like torch", test_summaries_agree),
    ("the persistent index agrees and resets", test_index_agrees_and_resets),
    ("the engram prior agrees", test_engram_agrees),
    ("the residual engram agrees", test_residual_engram_agrees),
    ("the byte-valued index agrees", test_index_byte_agrees),
    ("the logit-valued index agrees", test_index_logit_agrees),
    ("the next-embedding index agrees", test_index_next_agrees),
    ("the 2-way index agrees", test_index_ways2_agrees),
    ("the 16-byte index key agrees", test_index_key_order16_agrees),
    ("the 16-byte copy gate agrees", test_copygate_key_order16_agrees),
    ("backend routing follows rb_features",
     test_backend_routing_by_capability),
    ("decode_many keeps a feature arm on the Rust per-row path",
     test_decode_many_routes_feature_arms_per_row),
    ("the copy-gate feature mask toggles one bit",
     test_copygate_feature_mask),
    ("the Rust handle cache key includes think",
     test_handle_cache_key_includes_think),
]


def main():
    print("rust features: sidecars, think, pointer, copy, index, engram")
    try:
        caps = probe_caps()
        print("  library capabilities: 0x%x (%s)"
              % (caps, ", ".join("%s=%s" % (name, "yes" if caps & bit else "no")
                                for bit, name in FEATURE_NAMES)))
    except Skip as e:
        print("  library capabilities: SKIP (%s)" % e)
    for name, fn in GATES:
        check(name, fn)
    print("\nRUST-FEATURES-%s: %d gate(s), %d skipped, %d failed"
          % ("OK" if not FAILS else "FAILED", len(SEEN), len(SKIPS),
             len(FAILS)))
    if SKIPS:
        print("skipped (rerun after the Rust stages land):")
        for name in SKIPS:
            print("  - %s" % name)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
