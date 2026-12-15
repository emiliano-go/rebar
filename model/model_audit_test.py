"""Regressions for the confirmed audit bugs, one gate per bug.

Each gate here failed before its fix on the working tree it was written
against, and the comment above it names what the failure looked like:

- pointer history: two identical stateless forwards differed by ~19.6 and
  the module history grew by one entry per call;
- tile geometry: `_tile_tail` used the module constant TILE (64) for a model
  built with tile=32, so the first seven positions of every 32-byte tile were
  admitted with the previous tile's summary;
- naive passes: n_passes=0 raised UnboundLocalError out of `range(npass)`
  instead of a ValueError that names the parameter;
- mask reach: with carry > window the short-tile branch marked every carried
  key visible while the supertile branch bounded it;
- loader: arm_kw keys outside DEFAULTS were dropped, so pointer_head, ptr_*
  weights and tile silently reverted to defaults under strict=False;
- copyfix2: a scanned window applied the stream-head p >= 7 store floor, so
  hits sourced from its first sub-chunk were missed;
- stepper: a tile that built no z summary left tile_n at the tile size, and
  the next call raised "a call crossed a tile edge".

Run it with `.venv/bin/python model/model_audit_test.py`.
"""
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
# model/ as sys.path[0] shadows stdlib compression for bz2 during torch's
# import on py3.14; put it back after torch is loaded.
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]
sys.path.insert(0, os.path.dirname(_HERE))

FAILS = []


def gate(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print("%-62s %s %s" % (name, "ok" if ok else "FAIL",
                          detail if not ok else ""))


def pointer_history(torch):
    from v6 import Rebar6

    torch.manual_seed(1)
    m = Rebar6(d=32, layers=2, levels=4, gdn2=True, use_index=False,
               exact_every=4, moe=True, zp=True, pointer_head=1).eval()
    ids = torch.randint(0, 256, (1, 128))
    with torch.no_grad():
        a, _ = m(ids, ids_cpu=ids)
        n1 = len(m._ptr_hist)
        b, _ = m(ids, ids_cpu=ids)
        n2 = len(m._ptr_hist)
    gate("stateless pointer forwards do not share history",
         torch.equal(a, b), float((a - b).abs().max()))
    gate("stateless pointer history does not grow", n1 == n2 == 1, (n1, n2))

    # The chunked contract is the opposite one: a state dict continues the
    # history across windows and must reproduce the single pass.
    state = {}
    with torch.no_grad():
        c1, _ = m(ids[:, :64], ids_cpu=ids[:, :64], state=state,
                  state_out=state)
        c2, _ = m(ids[:, 64:], ids_cpu=ids[:, 64:], state=state,
                  state_out=state)
        full, _ = m(ids, ids_cpu=ids)
    carried = sum(h[1].shape[1] for h in state.get("_ptr_hist", []))
    diff = float((torch.cat([c1, c2], dim=1) - full).abs().max())
    gate("chunked pointer state continues the history", diff < 1e-5, diff)
    gate("chunked pointer history holds both windows", carried == 128, carried)


def mask_reach(torch):
    from v2 import RebarBlock

    sinks, carried, T = 4, 128, 8
    blk = RebarBlock(32, 4, 32)
    mask = blk._attn_mask(T, sinks + carried + T, torch.device("cpu"))[0, 0]
    n_short = int(mask[0][sinks:sinks + carried].sum())
    gate("carry wider than window is bounded at row 0",
         n_short == 32, n_short)
    # The same rule the T > TILE branch applies: the reference forward at
    # row 0 never saw more than `window` carried keys.
    big = blk._attn_mask(65, sinks + carried + 65, torch.device("cpu"))[0, 0]
    n_big = int(big[0][sinks:sinks + carried].sum())
    gate("short-tile and supertile rows agree on carried reach",
         n_short == n_big == 32, (n_short, n_big))

    # window == carry is the long-standing default: every carried key is
    # visible, and the mask is the old one bit for bit.
    dflt = RebarBlock(32, 4, 128)._attn_mask(
        T, sinks + carried + T, torch.device("cpu"))[0, 0]
    causal = torch.arange(T)[None, :] <= torch.arange(T)[:, None]
    ref = torch.cat([torch.ones(T, sinks + carried, dtype=torch.bool),
                     causal], dim=1)
    gate("window == carry is bit-identical to the old mask",
         torch.equal(dflt, ref))


def tile_geometry(torch):
    from v6 import Rebar6

    torch.manual_seed(2)
    m = Rebar6(d=16, layers=2, heads=4, levels=0, moe=False, zp=False,
               use_index=True, tile=128).eval()

    class Recorder:
        def __init__(self):
            self.positions, self.values = [], []

        def retrieve(self, keys):
            return (torch.zeros(keys.numel(), m.d, device=keys.device),
                    torch.zeros(keys.numel(), 1, device=keys.device))

        def store(self, keys, vals, positions=None):
            self.positions.append(positions.detach().clone())
            self.values.append(vals.detach().clone())

    rec = Recorder()
    ids = torch.randint(0, 256, (1, 128))
    with torch.no_grad():
        m(ids, ids_cpu=ids, persistent_index=rec)
    pos = torch.cat(rec.positions)
    vals = torch.cat(rec.values)
    # A 128-byte reference tile stores positions 7..127, and every one of
    # them is summarised by the mean of that whole tile.
    gate("tile=128 admission uses the model's tile",
         pos.numel() == 121 and bool((pos % 128 >= 7).all()), int(pos.numel()))
    gate("tile=128 builds one summary per tile",
         torch.allclose(vals, vals[0]))


def naive_zero_passes(torch):
    from v6 import Rebar6

    m = Rebar6(d=32, layers=1, levels=0, moe=False, zp=False,
               use_index=False).eval()
    m.think_mode, m.n_passes = "naive", 0
    ids = torch.randint(0, 256, (1, 8))
    try:
        with torch.no_grad():
            m(ids, ids_cpu=ids)
        gate("naive n_passes=0 raises ValueError", False, "no exception")
    except ValueError as e:
        gate("naive n_passes=0 raises ValueError", "n_passes" in str(e), str(e))


def _tiny_arm(path, torch, with_summary=False, summary_meta=True):
    from carry import SummaryConv
    from v6 import Rebar6

    torch.manual_seed(5)
    m = Rebar6(d=32, layers=2, heads=4, levels=0, gdn2=True, use_index=False,
               exact_every=4, moe=False, zp=False, tile=32, pointer_head=1)
    arm = {"d": 32, "layers": 2, "heads": 4, "levels": 0, "gdn2": True,
           "use_index": False, "exact_every": 4, "moe": False, "zp": False,
           "tile": 32, "pointer_head": 1}
    if with_summary:
        m.summary_tiles, m.summary_rate = 4, 2
        m.summary_conv = SummaryConv(8, 2)   # per-head width: d // heads
        if summary_meta:
            arm.update({"summary_tiles": 4, "summary_rate": 2})
    torch.save({"model": m.state_dict(), "arm_kw": arm}, path)
    return m


def loader_architecture(torch):
    from loader import load_arm

    path = os.path.join(tempfile.mkdtemp(), "tiny_arm.pt")
    src = _tiny_arm(path, torch)
    got, ck = load_arm(path)
    report = ck["_load_report"]
    gate("loader keeps pointer_head",
         int(getattr(got, "pointer_head", 0) or 0) == 1)
    gate("loader keeps the ptr weights",
         hasattr(got, "ptr_q") and torch.equal(got.ptr_q.weight,
                                             src.ptr_q.weight))
    gate("loader keeps tile", int(got.tile) == 32, int(got.tile))
    gate("loader reports no unexpected weights",
         not report["unexpected"], report["unexpected"][:4])

    path2 = os.path.join(tempfile.mkdtemp(), "tiny_summary.pt")
    src2 = _tiny_arm(path2, torch, with_summary=True)
    got2, ck2 = load_arm(path2)
    unexpected2 = ck2["_load_report"]["unexpected"]
    gate("loader builds summary_conv instead of dropping it",
         getattr(got2, "summary_conv", None) is not None
         and not [k for k in unexpected2 if k.startswith("summary_conv")],
         unexpected2[:4])
    gate("summary_conv weights load",
         torch.equal(got2.summary_conv.conv.weight,
                     src2.summary_conv.conv.weight))

    path3 = os.path.join(tempfile.mkdtemp(), "tiny_summary_nogeom.pt")
    _tiny_arm(path3, torch, with_summary=True, summary_meta=False)
    try:
        load_arm(path3)
        gate("summary weights without geometry fail loudly", False,
             "no exception")
    except ValueError as e:
        gate("summary weights without geometry fail loudly",
             "summary" in str(e).lower(), str(e))


def scanned_window(torch):
    from copyfix2 import ByteIndex, stream_hits
    from v6 import Rebar6

    torch.manual_seed(3)
    m = Rebar6(d=16, layers=1, levels=0, moe=False, zp=False,
               use_index=False)
    m.tile = 64
    full = torch.randint(0, 256, (1, 96))
    w0, W = 8, 64
    # Plant an 8-gram whose source sits at window position 3 (the first
    # sub-chunk) and repeat it at window position 20.
    full[0, w0 + 20 - 7:w0 + 20 + 1] = full[0, w0 - 4:w0 + 4].clone()
    full[0, w0 + 21] = full[0, w0 + 4]   # same continuation: no ambiguity
    keys_full = m.pack_keys(full)

    h_full, _ = stream_hits(m, full, ByteIndex(device="cpu"))
    bi = ByteIndex(device="cpu")
    stream_hits(m, full[:, :w0], bi)      # the prefix is already indexed
    h_win, _ = stream_hits(m, full[:, w0:w0 + W], bi,
                           keys=keys_full[:, w0:w0 + W])
    gate("scanned window hits match the full stream",
         torch.equal(h_win, h_full[:, w0:w0 + W]))
    gate("a repeat sourced in the window's first sub-chunk hits",
         int(h_win[0, 20]) == 1, int(h_win[0, 20]))

    # A scanned window can carry -1 sentinels anywhere (padded columns are
    # masked to -1); storing them would let a later sentinel retrieve them.
    ids2 = torch.randint(0, 256, (1, 32))
    keys2 = m.pack_keys(ids2)
    keys2[0, 8] = -1
    keys2[0, 20] = -1
    bi2 = ByteIndex(device="cpu")
    h2, _ = stream_hits(m, ids2, bi2, keys=keys2)
    gate("sentinel keys are filtered out of scanned-window stores",
         int(h2[0, 20]) == 0, int(h2[0, 20]))


def stepper_tile_reset(torch):
    from kvcache import SlowStepper
    from v6 import Rebar6

    torch.manual_seed(9)
    m = Rebar6(d=32, layers=2, levels=0, moe=False, zp=False, gdn2=True,
               use_index=False, tile=1024).eval()
    st = SlowStepper(m)
    data = torch.randint(0, 256, (1, 1152))
    try:
        outs = [st.chunk(data[:, i:i + 128])
                for i in range(0, data.shape[1], 128)]
        gate("128-byte chunks cross a tile edge",
             all(bool(torch.isfinite(o).all()) for o in outs))
    except AssertionError as e:
        gate("128-byte chunks cross a tile edge", False, str(e))


def main():
    try:
        import torch
    except Exception as e:  # a suite run without torch still reports
        print("model_audit: skipped, %s: %s" % (type(e).__name__, e))
        return 0
    sys.path.insert(0, _HERE)
    pointer_history(torch)
    mask_reach(torch)
    tile_geometry(torch)
    naive_zero_passes(torch)
    loader_architecture(torch)
    scanned_window(torch)
    stepper_tile_reset(torch)
    print("AUDIT-FAILURES: %d %s" % (len(FAILS), FAILS) if FAILS
          else "MODEL-AUDIT-OK")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
