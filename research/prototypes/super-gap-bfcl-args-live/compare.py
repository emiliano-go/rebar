#!/usr/bin/env python3
"""Paired comparison of two BFCL arm files (same rows, official checker)."""
import json, sys, math

def load(p, category=None):
    d = json.load(open(p))
    rows = d["rows"]
    if category and isinstance(rows, dict):
        rows = rows[category]
    return {r["id"]: bool(r["valid"]) for r in rows}, d

def mcnemar(a, b):
    ids = sorted(set(a) & set(b))
    n01 = sum(1 for i in ids if not a[i] and b[i])
    n10 = sum(1 for i in ids if a[i] and not b[i])
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    # exact binomial two-sided
    p = sum(math.comb(n, k) for k in range(0, min(n01, n10) + 1)) * 2 / (2 ** n)
    return n01, n10, min(1.0, p)

def main():
    args = sys.argv[1:]
    category = None
    if "--category" in args:
        i = args.index("--category")
        category = args[i + 1]
        args = args[:i] + args[i + 2:]
    base, db = load(args[0], category)
    for path in args[1:]:
        arm, da = load(path, category)
        n01, n10, p = mcnemar(base, arm)
        print("%-40s acc %.2f%% -> %.2f%%  (b=%.2f%% a=%.2f%%)  gained %d lost %d  McNemar p=%.4f  %s"
              % (path.split("/")[-1], 100 * sum(base.values()) / len(base),
                 100 * sum(arm.values()) / len(arm), 100 * sum(base.values()) / len(base),
                 100 * sum(arm.values()) / len(arm), n01, n10, p,
                 "SIGNIFICANT" if p < 0.05 else "not significant"))
        # error type transitions
        errs = {}
        for r in da.get("rows", []):
            if not r["valid"]:
                errs[r["error_type"]] = errs.get(r["error_type"], 0) + 1
        print("   arm errors:", errs)

if __name__ == "__main__":
    main()
