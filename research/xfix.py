"""Which switch makes the compiled step hold one graph across widths.

§98 measured a 64-row call at 1.73 ms and the loop at 13.0 ms per round. The
probe in xprobe_w.py then showed something worse than churn: in that process
every compiled number equalled eager, because dynamo had already hit
``recompile_limit`` and stopped compiling ``_step`` for the rest of the process.
A per-width graph cache is not a cost, it is a cliff, and it is invisible from
the rate alone.

So the question is which switch makes one graph serve every width. Four
candidates, one process each because the limit is per code object and a broken
graph poisons everything after it:

  default  as written
  dyn      assume_static_by_default = False, so no dim is baked in
  limit    recompile_limit raised to 64, so a per-width graph is merely cached
  mark     mark_dynamic on the fed rows and on the carried keys

Each reports the single-row call and the same speculative rate xspec.py
reports, so the winner is chosen by the number that matters and not by the
mechanism.
"""
import argparse
import json
import os
import time

import torch


def setup(variant: str) -> dict:
    """Return the kwargs for Compiled after applying the variant's switch."""
    kw = {"mode": "default", "keep": 256}
    if variant == "default":
        pass
    elif variant == "dyn":
        torch._dynamo.config.assume_static_by_default = False
    elif variant == "limit":
        torch._dynamo.config.recompile_limit = 64
        torch._dynamo.config.cache_size_limit = 64
    elif variant == "mark":
        import kvcache
        orig = kvcache.Compiled.byte

        def byte(self, ids):
            torch._dynamo.mark_dynamic(ids, 1)
            if self.k is not None:
                torch._dynamo.mark_dynamic(self.k, 3)
            return orig(self, ids)
        kvcache.Compiled.byte = byte
    else:
        raise SystemExit(f"unknown variant {variant}")
    return kw


def dynamo():
    try:
        from torch._dynamo.utils import counters
        return {f"{k}.{kk}": vv for k, v in counters.items() for kk, vv in v.items()
                if k in ("frames", "stats")}
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="default")
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--reps", type=int, default=24)
    a = ap.parse_args()

    dev = os.environ.get("REBAR_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
    kw = setup(a.variant)

    import xspec
    from kvcache import Compiled

    m = xspec.load(a.ckpt, dev)
    head = xspec.head_bytes("file:xcode.py", dev, a.ctx)
    gt = xspec.greedy(m, head, 96, dev)

    ms1 = xspec.call_cost(Compiled, m, head, 1, dev, reps=a.reps, **kw)
    ms64 = xspec.call_cost(Compiled, m, head, a.k, dev, reps=a.reps, **kw)
    print(json.dumps({"event": "cost", "variant": a.variant, "w1_ms": round(ms1, 4),
                      "w1_Bps": round(1e3 / ms1, 1),
                      "w%d_ms" % a.k: round(ms64, 4),
                      "dynamo_after_cost": dynamo()}), flush=True)

    for strat in ("copy", "oracle"):
        r = xspec.rollout(Compiled, m, head, gt, a.k, strat, a.budget, dev, **kw)
        print(json.dumps({"event": "rollout", "variant": a.variant, "strat": strat,
                          "calls": len(r["acc"]), "emitted": len(r["out"]),
                          "mean_E": round(len(r["out"]) / len(r["acc"]), 4),
                          "per_round_ms": round(r["sec"] * 1e3 / len(r["acc"]), 3),
                          "Bps": round(len(r["out"]) / r["sec"], 1),
                          "exact": r["exact"], "dynamo": dynamo()}), flush=True)


if __name__ == "__main__":
    main()
