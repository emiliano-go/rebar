"""Paired comparison of two LongMemEval runs.

    python training/fusion/pair_runs.py BASE.json TREAT.json [--variant masked]

Reads the ``results.json`` (or a directory holding it) of two runs, keeps the
cases present in both, and reports the paired EM/F1 delta with an exact
McNemar test.  A paired test is the only honest one here: the two runs answer
the same questions, and an unpaired mean hides which cases changed.

WHAT IT REPORTS
  n            cases in both runs
  em/f1        the two means and their difference (treatment - base)
  up/down      cases where the treatment fixed / broke an answer
  p            two-sided exact McNemar on the discordant pairs

It never reads the gold answer from anywhere but the run rows, and never
writes to a run.
"""
import argparse
import json
import math
import os
import sys


def load(path):
    if os.path.isdir(path):
        path = os.path.join(path, "results.json")
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    rows = d.get("rows", d if isinstance(d, list) else [])
    out = {}
    for r in rows:
        key = (r.get("base_qid") or r.get("qid"), r.get("variant", "baseline"))
        out[key] = r
    return out


def binom_two_sided(k, n, p=0.5):
    """Exact two-sided binomial p-value for k successes of n (McNemar)."""
    if n == 0:
        return 1.0
    pk = math.comb(n, k) * p ** k * (1 - p) ** (n - k)
    return min(1.0, sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i)
                       for i in range(n + 1)
                       if math.comb(n, i) * p ** i * (1 - p) ** (n - i) <= pk))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("treat")
    ap.add_argument("--variant", default="",
                    help="only this case variant (masked/shuffled/...)")
    ap.add_argument("--answerable", action="store_true",
                    help="only answerable (non-abstention) cases")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    b, t = load(a.base), load(a.treat)
    keys = sorted(k for k in b if k in t)
    if a.variant:
        keys = [k for k in keys if k[1] == a.variant]
    if a.answerable:
        keys = [k for k in keys if not b[k].get("abst")]
    if not keys:
        print("no paired cases", file=sys.stderr)
        return 2
    em_b = sum(b[k].get("em", 0) for k in keys) / len(keys)
    em_t = sum(t[k].get("em", 0) for k in keys) / len(keys)
    f1_b = sum(b[k].get("f1", 0) for k in keys) / len(keys)
    f1_t = sum(t[k].get("f1", 0) for k in keys) / len(keys)
    up = sum(1 for k in keys if t[k].get("em") and not b[k].get("em"))
    down = sum(1 for k in keys if b[k].get("em") and not t[k].get("em"))
    p = binom_two_sided(up, up + down)
    out = {"n": len(keys), "em_base": round(em_b, 4), "em_treat": round(em_t, 4),
           "em_delta": round(em_t - em_b, 4), "f1_base": round(f1_b, 4),
           "f1_treat": round(f1_t, 4), "f1_delta": round(f1_t - f1_b, 4),
           "up": up, "down": down, "mcnemar_p": round(p, 4)}
    if a.json:
        print(json.dumps(out))
    else:
        print("n=%d" % out["n"])
        print("  EM  base %.4f  treat %.4f  delta %+.4f"
              % (em_b, em_t, em_t - em_b))
        print("  F1  base %.4f  treat %.4f  delta %+.4f"
              % (f1_b, f1_t, f1_t - f1_b))
        print("  fixed %d  broke %d  exact McNemar p=%.4f" % (up, down, p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
