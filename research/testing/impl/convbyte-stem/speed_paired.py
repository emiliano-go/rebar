"""Paired prefill/decode overhead: every variant is timed in the same process,
in interleaved rounds, on the same inputs, using CPU time.

The earlier unpaired run had +-10% run-to-run spread, far too wide to resolve a
1-3% candidate overhead.  Interleaving cancels drift and the min over rounds
removes scheduler noise; the stem's isolated cost is timed as well, so the
end-to-end delta can be attributed rather than guessed.

Usage: python speed_paired.py --out speed_paired.json
"""
from __future__ import annotations

import argparse
import json
import time

import torch

import harness
from conv_stem import install, n_stem_params
from speed import VARIANTS, build

PREFILL_T = 512
DECODE_CHUNK = 64
DECODE_ROUNDS = 64          # 4 KiB decoded per model per measurement


def cpu_time(fn):
    t0 = time.process_time()
    fn()
    return time.process_time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--out", default="speed_paired.json")
    args = ap.parse_args()
    harness.pin_cpu()

    models = {name: build(name) for name in VARIANTS}
    ids = torch.randint(0, 256, (1, PREFILL_T),
                        generator=torch.Generator().manual_seed(3))
    chunk = torch.randint(0, 256, (1, DECODE_CHUNK),
                          generator=torch.Generator().manual_seed(5))

    pre = {n: [] for n in models}
    stem = {n: [] for n in models}
    dec = {n: [] for n in models}
    states = {n: {} for n in models}
    for n, m in models.items():
        m(ids)                                  # warmup + state head
        m(ids, state={}, state_out=states[n])

    for _ in range(args.rounds):
        for n, m in models.items():
            pre[n].append(cpu_time(lambda m=m: m(ids)))
            s = getattr(m, "conv_stem", None)
            if s is not None:
                x = torch.randn(1, DECODE_CHUNK, m.d)
                stem[n].append(cpu_time(lambda s=s, x=x: s.stream(x)))
            dec[n].append(cpu_time(
                lambda m=m, n=n: m(chunk, state=states[n], state_out=states[n])))

    def stats(xs):
        xs = sorted(xs)
        return {"min_s": round(xs[0], 6),
                "median_s": round(xs[len(xs) // 2], 6)}

    def paired(xs, base):
        """Median of per-round variant/base ratios.

        Each round times every variant back to back, so a ratio within one
        round is paired and cancels the drift between rounds (CPU frequency,
        a neighbour process) far better than a ratio of minima.
        """
        rs = sorted(v / b for v, b in zip(xs, base) if b > 0)
        return round(rs[len(rs) // 2], 4)

    res = {"prefill_T": PREFILL_T, "decode_chunk": DECODE_CHUNK,
           "rounds": args.rounds, "variants": {}}
    b = None
    for n, m in models.items():
        rec = {"stem_params": n_stem_params(m),
               "total_params": sum(p.numel() for p in m.parameters()),
               "prefill": stats(pre[n]), "decode_chunk": stats(dec[n]),
               "stem_chunk": stats(stem[n]) if stem[n] else None}
        res["variants"][n] = rec
        if n == "base":
            b = rec
    res["overhead_pct_min"] = {}
    for n, rec in res["variants"].items():
        if n == "base":
            continue
        res["overhead_pct_min"][n] = {
            "prefill_ratio_of_min": round(
                100 * (rec["prefill"]["min_s"] / b["prefill"]["min_s"] - 1), 2),
            "decode_ratio_of_min": round(
                100 * (rec["decode_chunk"]["min_s"] / b["decode_chunk"]["min_s"] - 1), 2),
            "prefill_paired_median": round(
                100 * (paired(pre[n], pre["base"]) - 1), 2),
            "decode_paired_median": round(
                100 * (paired(dec[n], dec["base"]) - 1), 2),
        }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
