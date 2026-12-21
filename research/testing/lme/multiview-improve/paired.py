#!/usr/bin/env python3
"""Paired significance between two qa_bench reports.

Pairs rows on (qid, seed, repeat), then reports for EM, F1 and the judge's
per-row correctness (when both reports were judged):

  delta     mean(a) - mean(b) over the paired rows
  ci        percentile bootstrap 95% CI of the paired delta (10k resamples)
  mcnemar   exact two-sided p for the EM flip table (b-only-correct vs
            a-only-correct), the test that ignores unchanged rows
  flips     +gain (b wrong -> a right) / -loss (b right -> a wrong)

Usage: paired.py A.json B.json [--metric em|f1|judge] [--boot 10000]
"""
import argparse
import json
import math
import random


def _key(r):
    return (r.get("qid"), r.get("seed", 0), r.get("repeat", 0))


def _rows(path):
    d = json.load(open(path, encoding="utf-8"))
    return {_key(r): r for r in d["rows"] if r.get("variant", "baseline") == "baseline"}


def _judge_ok(r):
    if isinstance(r.get("judge_label"), bool):
        return r["judge_label"]
    j = r.get("judge")
    if isinstance(j, dict):
        for k in ("correct", "ok", "verdict", "label"):
            if k in j:
                v = j[k]
                if isinstance(v, bool):
                    return v
                if isinstance(v, str):
                    return v.lower() in ("correct", "yes", "true", "1")
                return bool(v)
    for k in ("judge_correct", "judge_ok"):
        if k in r:
            return bool(r[k])
    return None


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p for discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def bootstrap_ci(deltas, n=10000, seed=0):
    if not deltas:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        s = sum(deltas[rng.randrange(len(deltas))] for _ in range(len(deltas)))
        means.append(s / len(deltas))
    means.sort()
    return (means[int(0.025 * n)], means[int(0.975 * n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    A, B = _rows(args.a), _rows(args.b)
    common = sorted(set(A) & set(B))
    out = {"n_paired": len(common), "only_a": len(set(A) - set(B)),
           "only_b": len(set(B) - set(A))}
    for metric in ("em", "f1"):
        da = [float(A[k].get(metric) or 0) for k in common]
        db = [float(B[k].get(metric) or 0) for k in common]
        deltas = [x - y for x, y in zip(da, db)]
        lo, hi = bootstrap_ci(deltas, n=args.boot)
        gain = sum(1 for x, y in zip(da, db) if x and not y)
        loss = sum(1 for x, y in zip(da, db) if y and not x)
        out[metric] = {
            "a": sum(da) / len(da) if da else 0.0,
            "b": sum(db) / len(db) if db else 0.0,
            "delta": sum(deltas) / len(deltas) if deltas else 0.0,
            "ci95": [lo, hi], "gain": gain, "loss": loss,
            "mcnemar_p": mcnemar_exact(gain, loss),
        }
    ja = [_judge_ok(A[k]) for k in common]
    jb = [_judge_ok(B[k]) for k in common]
    if all(x is not None for x in ja) and all(x is not None for x in jb):
        da = [1.0 if x else 0.0 for x in ja]
        db = [1.0 if x else 0.0 for x in jb]
        deltas = [x - y for x, y in zip(da, db)]
        lo, hi = bootstrap_ci(deltas, n=args.boot)
        gain = sum(1 for x, y in zip(da, db) if x and not y)
        loss = sum(1 for x, y in zip(da, db) if y and not x)
        out["judge"] = {
            "a": sum(da) / len(da), "b": sum(db) / len(db),
            "delta": sum(deltas) / len(deltas), "ci95": [lo, hi],
            "gain": gain, "loss": loss, "mcnemar_p": mcnemar_exact(gain, loss),
            "n": len(da)}
    else:
        out["judge"] = None
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
