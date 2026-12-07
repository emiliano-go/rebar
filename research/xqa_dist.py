"""Per-distance accuracy for a saved xqa checkpoint.

One average hides the thing this asks: the failing rungs mix short and long
reads, so "0.4375 at 18 names" says nothing about *which* rows fail. Bucketing
the same draws by the bytes between the question's entity and the matching
place turns an arm into a reach curve, and the curve can be compared across
rungs at equal distance — which is the only way to tell "too far to reach"
from "too many look-alikes to pick".

Run: REBAR_DEV=cpu python xqa_dist.py --ckpt /data/ornith-byte/runs/qa_d12_s1.pt --ndist 12
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xqa  # noqa: E402
from xthink import DEV, build  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--scratch", type=int, default=0)
    ap.add_argument("--nfact", type=int, default=1)
    ap.add_argument("--ndist", type=int, default=12)
    ap.add_argument("--n", type=int, default=128, help="rows per seed")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--mode", default="honest")
    ap.add_argument("--requery", type=int, default=0,
                    help="must match the arm's own --requery, or the arm is "
                         "graded on a corpus it was never trained on")
    a = ap.parse_args()

    xqa.NFACT = a.nfact
    xqa.NDIST = a.ndist
    xqa.REQUERY = a.requery
    model = build(a.seq, a.d, a.layers)
    sd = torch.load(a.ckpt, map_location="cpu")
    model.load_state_dict(sd["model"])
    model.to(DEV)

    bins = {}
    for s in range(a.seeds):
        out = xqa.evaluate(model, a.seq, a.n, a.scratch, a.mode,
                           seed=1000 + s, by_dist=True)
        for k, (h, n) in out["bins"].items():
            b = bins.setdefault(int(k), [0, 0])
            b[0] += h
            b[1] += n

    tot_h = sum(v[0] for v in bins.values())
    tot_n = sum(v[1] for v in bins.values())
    print("ckpt %s d=%d ndist=%d nfact=%d mode=%s rows=%d overall=%.4f"
          % (os.path.basename(a.ckpt), a.d, a.ndist, a.nfact, a.mode,
             tot_n, tot_h / tot_n))
    print("%6s %6s %6s %8s" % ("dist", "n", "hit", "acc"))
    for k in sorted(bins):
        h, n = bins[k]
        print("%6d %6d %6d %8.4f" % (k, n, h, h / n))

    print("bands by bytes-from-query")
    print("%9s %6s %8s" % ("band", "n", "acc"))
    for lo, hi in ((4, 8), (8, 16), (16, 24), (24, 32), (32, 40), (40, 10 ** 6)):
        h = sum(v[0] for k, v in bins.items() if lo <= k < hi)
        n = sum(v[1] for k, v in bins.items() if lo <= k < hi)
        print("%4d-%-4d %6d %8s" % (lo, hi - 1, n, ("%.4f" % (h / n)) if n else "-"))


if __name__ == "__main__":
    main()
