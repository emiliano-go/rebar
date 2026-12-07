"""Why a speculative round costs 7x its timed call: width, views, or recompiles.

§98 measured a compiled 64-row call at 1.73 ms and the loop's rounds at 13.0 ms
per round (84 B/s emitting 1.09 bytes), so six of those milliseconds are spent
somewhere the timed call does not go. Three candidates, and they are separable:
the round's row width varies with the accepted count, ``trunc`` leaves a strided
view where the timed call had a contiguous buffer, and dynamo holds one graph per
shape.

Each is timed on the same weights after the same 2,048-byte prefill, so the
numbers are comparable to ``call_cost`` in xspec.py. Nothing here asserts; it
reports the three costs side by side so the fix is chosen and not guessed.
"""
import argparse
import json
import os
import time

import torch

from kvcache import Compiled, Stepper


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    from say import build
    return build(ck, dev)


def counters():
    try:
        from torch._dynamo.utils import counters as c
        return {k: dict(v) for k, v in c.items()}
    except Exception:
        return {}


def delta(a, b):
    out = {}
    for k, v in b.items():
        for kk, vv in v.items():
            old = a.get(k, {}).get(kk, 0)
            if vv != old:
                out[f"{k}.{kk}"] = vv - old
    return out


def timed(fn, reps):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


def fresh(m, Cls, head, **kw):
    st = Cls(m, **kw)
    with torch.no_grad():
        st.chunk(head)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--keep", type=int, default=256)
    a = ap.parse_args()

    dev = os.environ.get("REBAR_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
    m = load(a.ckpt, dev)
    g = torch.Generator().manual_seed(3)
    head = torch.randint(0, 256, (1, a.ctx), generator=g).to(dev)
    print(json.dumps({"event": "loaded", "dev": dev, "ctx": a.ctx,
                      "keep": a.keep, "tile": m.tile}), flush=True)

    # A: per-call cost by row width, each on its own steady buffer. Widths that
    # divide 64 never cross a band edge, so the call is one dispatch by
    # construction and the width is the only variable.
    for w in (1, 2, 4, 8, 16, 32, 64):
        ids = torch.randint(0, 256, (1, w), generator=g).to(dev)
        for name, Cls in (("eager", Stepper), ("compiled", Compiled)):
            kw = {"keep": a.keep} if name == "eager" else {"keep": a.keep, "mode": "default"}
            st = fresh(m, Cls, head, **kw)
            c0 = counters()
            ms = timed(lambda: st.byte(ids), a.reps)
            ch = delta(c0, counters())
            print(json.dumps({"event": "width", "engine": name, "w": w,
                              "call_ms": round(ms, 4),
                              "ms_per_row": round(ms / w, 4),
                              "Bps_teacher": round(1e3 * w / ms, 1),
                              "dynamo": ch}), flush=True)

    # B: what trunc leaves behind. Same width, same buffer, one call feeds w rows
    # and hands back the rejected ones exactly as xspec.rollout does.
    for mode in ("view", "copy"):
        st = fresh(m, Compiled, head, keep=a.keep, mode="default")
        w = 16
        ids = torch.randint(0, 256, (1, w), generator=g).to(dev)
        def round_trip():
            with torch.no_grad():
                st.byte(ids)
                drop = w - 1
                st.k = st.k[:, :, :, :st.k.shape[3] - drop]
                st.v = st.v[:, :, :, :st.v.shape[3] - drop]
                st.t -= drop
                if mode == "copy":
                    st.k = st.k.contiguous()
                    st.v = st.v.contiguous()
        c0 = counters()
        ms = timed(round_trip, a.reps)
        ch = delta(c0, counters())
        print(json.dumps({"event": "trunc_mode", "engine": "compiled", "w": w,
                          "trunc": mode, "round_ms": round(ms, 4),
                          "per_call_ms": round(ms, 4),
                          "dynamo": ch}), flush=True)

    # C: a mixed-width stream, which is what a real loop produces.
    st = fresh(m, Compiled, head, keep=a.keep, mode="default")
    # One group of calls sums to exactly 64, so the stream stays on the band grid
    # and no call crosses an edge. Widths are the accepted counts a real round
    # produces, and the group is the shape the loop would emit.
    seq = [1, 3, 2, 1, 16, 1, 8, 32] * 4
    bufs = {w: torch.randint(0, 256, (1, w), generator=g).to(dev) for w in set(seq)}
    c0 = counters()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for w in seq:
            st.byte(bufs[w])
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    print(json.dumps({"event": "mixed", "engine": "compiled", "calls": len(seq),
                      "total_ms": round(ms, 2), "per_call_ms": round(ms / len(seq), 4),
                      "dynamo": delta(c0, counters())}), flush=True)


if __name__ == "__main__":
    main()
