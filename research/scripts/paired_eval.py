"""Paired comparison and exact statistics for Rebar evaluation JSON files.

Reads two per-item result files (A = after/ON, B = before/OFF), joins items
on an input/id key, and reports accuracy with Wilson 95% CIs, the paired
2x2 table, exact two-sided McNemar p-value, continuity-corrected asymptotic
McNemar, McNemar odds ratio with an exact CI, Newcombe risk-difference CI,
and (for reference) unpaired Fisher exact p. Per-group breakdowns are
optional; Benjamini-Hochberg q-values are attached per group family.

Accepted inputs:
- JSON dict with a list under "rows", "items" or "results" (long_e2e and
  battery outputs use "rows"/"items").
- JSON list of objects.
- JSONL, one object per line.
Each item must carry a boolean "ok" (or 0/1). Items with ok null are
counted as skipped (long_e2e gold-abstain rows).

Usage:
  python research/scripts/paired_eval.py --a on.json --b off.json \
      [--key input|id] [--group-by bucket,template] [--json out.json] \
      [--label-a ON --label-b OFF] [--alpha 0.05]
  python research/scripts/paired_eval.py --self-test
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

Z = 1.959963984540054  # two-sided 95% normal quantile


def _ok_value(v):
    if isinstance(v, bool):
        return v
    if v in (0, 1):
        return bool(v)
    return None


def load_rows(path):
    """Return a list of dicts from JSON or JSONL."""
    with open(path) as fh:
        text = fh.read()
    stripped = text.lstrip()
    if not stripped:
        return []
    if stripped[0] in "[{":
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if isinstance(data, dict):
            for k in ("rows", "items", "results"):
                if isinstance(data.get(k), list):
                    return data[k]
            return [data]
        if isinstance(data, list):
            return data
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def index_rows(rows, key):
    out = {}
    skipped = 0
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            continue
        k = r.get(key)
        if k is None and key == "auto":
            k = r.get("input", r.get("id"))
        if k is None:
            raise SystemExit("paired_eval: row %d has no %r key" % (i, key))
        k = str(k)
        ok = _ok_value(r.get("ok"))
        if ok is None:
            skipped += 1
            continue
        if k in out:
            raise SystemExit("paired_eval: duplicate key %r" % k)
        out[k] = (ok, r)
    return out, skipped


def wilson(k, n, z=Z):
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1))
    return min(1.0, 2.0 * tail * (0.5 ** n))


def mcnemar_chi2(b, c):
    n = b + c
    if n == 0:
        return 0.0, 1.0
    chi2 = max(0.0, (abs(b - c) - 1.0) ** 2 / n)
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return chi2, p


def _binom_cdf(k, n, p):
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    # stable recurrence
    q = 1.0 - p
    term = q ** n
    total = term
    for i in range(k):
        term *= (n - i) / (i + 1) * p / q
        total += term
    return min(1.0, max(0.0, total))


def clopper_pearson(k, n, alpha=0.05):
    if n <= 0:
        return (0.0, 1.0)
    lo_a, hi_a = alpha / 2.0, 1.0 - alpha / 2.0
    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            mid = (a + b) / 2.0
            # P(X >= k | p) = 1 - CDF(k-1)
            if 1.0 - _binom_cdf(k - 1, n, mid) > alpha / 2.0:
                b = mid
            else:
                a = mid
        lo = (a + b) / 2.0
    if k == n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            mid = (a + b) / 2.0
            if _binom_cdf(k, n, mid) > alpha / 2.0:
                a = mid
            else:
                b = mid
        hi = (a + b) / 2.0
    return (lo, hi)


def mcnemar_or_ci(b, c, alpha=0.05):
    if b + c == 0:
        return None, None, None
    point = (b / c) if c else (float("inf") if b else 1.0)
    n = b + c
    lo_p, hi_p = clopper_pearson(b, n, alpha)
    lo = lo_p / (1.0 - lo_p) if lo_p < 1.0 else float("inf")
    hi = hi_p / (1.0 - hi_p) if hi_p < 1.0 else float("inf")
    return point, lo, hi


def newcombe_rd(p_a, l_a, h_a, p_b, l_b, h_b):
    rd = p_a - p_b
    lo = rd - math.sqrt((p_a - l_a) ** 2 + (h_b - p_b) ** 2)
    hi = rd + math.sqrt((h_a - p_a) ** 2 + (p_b - l_b) ** 2)
    return max(-1.0, lo), min(1.0, hi)


def fisher_exact(a, b, c, d):
    """Two-sided Fisher exact p for table [[a,b],[c,d]]."""
    r1, r2 = a + b, c + d
    c1, n = a + c, a + b + c + d
    if n == 0 or c1 == 0 or r1 == 0 or r2 == 0:
        return 1.0
    denom = math.comb(n, c1)

    def prob(i):
        if i < 0 or i > r1 or c1 - i < 0 or c1 - i > r2:
            return 0.0
        return (math.comb(r1, i) * math.comb(r2, c1 - i)) / denom

    obs = prob(a)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    total = 0.0
    for i in range(lo, hi + 1):
        p = prob(i)
        if p <= obs + 1e-12:
            total += p
    return min(1.0, max(0.0, total))


def cohen_h(p_a, p_b):
    return 2.0 * math.asin(math.sqrt(max(0.0, min(1.0, p_a)))) \
        - 2.0 * math.asin(math.sqrt(max(0.0, min(1.0, p_b))))


def ratio(num, den):
    if den == 0:
        return None if num == 0 else float("inf")
    return num / den


def _bh(pvals):
    """Benjamini-Hochberg q-values aligned with pvals; None stays None."""
    idx = sorted((p, i) for i, p in enumerate(pvals) if p is not None)
    m = len(idx)
    out = [None] * len(pvals)
    run = 1.0
    for rank in range(m, 0, -1):
        p, i = idx[rank - 1]
        q = min(run, p * m / rank)
        run = q
        out[i] = q
    return out


def compare(items_a, items_b, label_a, label_b, alpha=0.05):
    """items_*: dict key -> (ok, row). Returns stat dict."""
    keys = sorted(set(items_a) & set(items_b))
    n = len(keys)
    if n == 0:
        return {"n": 0, "error": "no paired items"}
    n11 = n10 = n01 = n00 = 0
    for k in keys:
        oa = items_a[k][0]
        ob = items_b[k][0]
        if oa and ob:
            n11 += 1
        elif oa and not ob:
            n10 += 1
        elif not oa and ob:
            n01 += 1
        else:
            n00 += 1
    a_ok = n11 + n10
    b_ok = n11 + n01
    p_a, p_b = a_ok / n, b_ok / n
    l_a, h_a = wilson(a_ok, n)
    l_b, h_b = wilson(b_ok, n)
    chi2, p_asym = mcnemar_chi2(n10, n01)
    p_exact = mcnemar_exact(n10, n01)
    or_point, or_lo, or_hi = mcnemar_or_ci(n10, n01, alpha)
    rd_lo, rd_hi = newcombe_rd(p_a, l_a, h_a, p_b, l_b, h_b)
    p_fisher = fisher_exact(a_ok, n - a_ok, b_ok, n - b_ok)
    res = {
        "n": n,
        "a": {"label": label_a, "ok": a_ok, "acc": p_a,
              "wilson": [l_a, h_a]},
        "b": {"label": label_b, "ok": b_ok, "acc": p_b,
              "wilson": [l_b, h_b]},
        "paired": {"n11": n11, "n00": n00, "b_a_ok_b_fail": n10,
                   "c_a_fail_b_ok": n01},
        "mcnemar": {
            "exact_p": p_exact,
            "asymptotic_chi2": chi2,
            "asymptotic_p": p_asym,
            "or": or_point,
            "or_ci": [or_lo, or_hi],
        },
        "fisher_unpaired_p": p_fisher,
        "risk_difference": p_a - p_b,
        "risk_difference_ci": [rd_lo, rd_hi],
        "risk_ratio": ratio(p_a, p_b),
        "odds_ratio": ratio(p_a / (1 - p_a) if p_a < 1 else float("inf"),
                            p_b / (1 - p_b) if p_b < 1 else float("inf")),
        "cohen_h": cohen_h(p_a, p_b),
        "delta_b_minus_c": (n10 - n01) / n,
        "keys": keys,
    }
    return res


def _fmt_ci(ci):
    if isinstance(ci, (list, tuple)) and len(ci) == 2:
        if any(v is None for v in ci):
            return "[n/a]"
        if any(isinstance(v, float) and math.isinf(v) for v in ci):
            return "[%s, %s]" % (
                "inf" if math.isinf(ci[0]) else "%.3f" % ci[0],
                "inf" if math.isinf(ci[1]) else "%.3f" % ci[1])
        return "[%.3f, %.3f]" % (ci[0], ci[1])
    if ci is None:
        return "[n/a]"
    return str(ci)


def load_pair(path_a, path_b, key):
    rows_a = load_rows(path_a)
    rows_b = load_rows(path_b)
    if key == "auto":
        use_key = "input" if any("input" in r for r in rows_a + rows_b) else "id"
    else:
        use_key = key
    idx_a, skip_a = index_rows(rows_a, use_key)
    idx_b, skip_b = index_rows(rows_b, use_key)
    return idx_a, idx_b, use_key, skip_a, skip_b


def run_pair(args):
    idx_a, idx_b, use_key, skip_a, skip_b = load_pair(
        args.a, args.b, args.key)
    common = sorted(set(idx_a) & set(idx_b))
    overall = compare(idx_a, idx_b, args.label_a, args.label_b, args.alpha)
    groups = {}
    if args.group_by:
        fields = [f.strip() for f in args.group_by.split(",") if f.strip()]
        for field in fields:
            buckets = defaultdict(lambda: ({"_a": {}, "_b": {}}))
            for k in common:
                ra = idx_a[k][1]
                rb = idx_b[k][1]
                va = ra.get(field, ra.get("meta", {}).get(field)
                            if isinstance(ra.get("meta"), dict) else None)
                vb = rb.get(field, rb.get("meta", {}).get(field)
                            if isinstance(rb.get("meta"), dict) else None)
                # Prefer the A-side advertised value; fall back to B then
                # "unknown" so rows from older outputs still group together.
                val = va if va is not None else vb
                if val is None:
                    val = "unknown"
                val = str(val)
                buckets[val]["_a"][k] = idx_a[k]
                buckets[val]["_b"][k] = idx_b[k]
            g = {}
            for val, b in sorted(buckets.items()):
                g[val] = compare(b["_a"], b["_b"], args.label_a,
                                 args.label_b, args.alpha)
            # BH across groups using exact McNemar p
            qs = _bh([g[v]["mcnemar"]["exact_p"] for v in g])
            for v, q in zip(g, qs):
                g[v]["mcnemar"]["q_bh"] = q
            groups[field] = g
    out = {
        "tool": "paired_eval",
        "a": os.path.abspath(args.a),
        "b": os.path.abspath(args.b),
        "key": use_key,
        "alpha": args.alpha,
        "n_rows": {
            "a": len(idx_a) + skip_a,
            "b": len(idx_b) + skip_b,
            "a_skipped": skip_a,
            "b_skipped": skip_b,
            "paired": len(common),
            "only_a": len(set(idx_a) - set(idx_b)),
            "only_b": len(set(idx_b) - set(idx_a)),
        },
        "overall": overall,
        "groups": groups,
    }
    return out


def print_report(out):
    n = out["n_rows"]
    print("paired_eval: %s (%s) vs %s (%s); key=%s" % (
        os.path.basename(out["a"]), "A", os.path.basename(out["b"]), "B",
        out["key"]))
    print("  rows a=%d b=%d paired=%d skipped_a=%d skipped_b=%d "
          "only_a=%d only_b=%d" % (
              n["a"], n["b"], n["paired"], n["a_skipped"], n["b_skipped"],
              n["only_a"], n["only_b"]))
    o = out["overall"]
    if not o.get("n"):
        print("  " + str(o.get("error", "no paired items")))
        return
    a, b, p = o["a"], o["b"], o["paired"]
    m = o["mcnemar"]
    print("  overall: %s %d/%d (%.1f%%) %s vs %s %d/%d (%.1f%%) %s" % (
        a["label"], a["ok"], o["n"], 100 * a["acc"], _fmt_ci(a["wilson"]),
        b["label"], b["ok"], o["n"], 100 * b["acc"], _fmt_ci(b["wilson"])))
    print("  paired: both_ok=%d both_fail=%d b=%d c=%d | exact McNemar "
          "p=%.4g | asym chi2=%.3f p=%.4g | OR=%s CI=%s" % (
              p["n11"], p["n00"], p["b_a_ok_b_fail"], p["c_a_fail_b_ok"],
              m["exact_p"], m["asymptotic_chi2"], m["asymptotic_p"],
              ("%.3f" % m["or"]) if isinstance(m["or"], float) else str(m["or"]),
              _fmt_ci(m["or_ci"])))
    print("  RD=%.3f CI=%s | RR=%s | OR=%s | Fisher(unpaired) p=%.4g | "
          "Cohen h=%.3f" % (
              o["risk_difference"], _fmt_ci(o["risk_difference_ci"]),
              o["risk_ratio"], o["odds_ratio"], o["fisher_unpaired_p"],
              o["cohen_h"]))
    for field, g in (out.get("groups") or {}).items():
        print("  by %s:" % field)
        for val, res in g.items():
            if not res.get("n"):
                continue
            mm = res["mcnemar"]
            print("    %-22s %d/%d vs %d/%d | exact p=%.4g q=%.4g "
                  "| b=%d c=%d" % (
                      val[:22], res["a"]["ok"], res["n"], res["b"]["ok"],
                      res["n"], mm["exact_p"], mm.get("q_bh", float("nan")),
                      res["paired"]["b_a_ok_b_fail"],
                      res["paired"]["c_a_fail_b_ok"]))


def self_test():
    fails = []

    def check(name, cond, detail=""):
        if not cond:
            fails.append(name)
        print("%-44s %s %s" % (name, "ok" if cond else "FAIL", detail))

    p = mcnemar_exact(14, 2)
    check("mcnemar exact b=14 c=2 ~ 0.00418",
          abs(p - 0.004181) < 2e-5, "p=%.6f" % p)
    check("mcnemar exact b=0 c=0 == 1.0",
          mcnemar_exact(0, 0) == 1.0)
    lo, hi = wilson(20, 64)
    check("wilson 20/64 ~ [0.212,0.434]",
          abs(lo - 0.212) < 0.003 and abs(hi - 0.434) < 0.003,
          "[%.4f,%.4f]" % (lo, hi))
    pf = fisher_exact(20, 44, 8, 56)
    check("fisher 20/64 vs 8/64 ~ 0.01766",
          abs(pf - 0.01766) < 2e-3, "p=%.5f" % pf)
    check("fisher perfect separation equals 1/choose",
          abs(fisher_exact(10, 0, 0, 10)
              - 2.0 / math.comb(20, 10)) < 1e-12)
    orp, orlo, orhi = mcnemar_or_ci(14, 2)
    check("mcnemar OR point 7", abs(orp - 7.0) < 1e-9,
          "OR=%.3f CI=[%.3f,%.3f]" % (orp, orlo, orhi))
    # synthetic paired compare: A fixes 5 B-only, breaks 1
    ia = {str(i): (True, {"id": str(i)}) for i in range(10)}
    ib = {str(i): (i < 5, {"id": str(i)}) for i in range(10)}
    res = compare(ia, ib, "A", "B")
    check("compare table counts", res["paired"]["b_a_ok_b_fail"] == 5
          and res["paired"]["c_a_fail_b_ok"] == 0
          and res["a"]["ok"] == 10 and res["b"]["ok"] == 5)
    check("compare exact p matches function",
          abs(res["mcnemar"]["exact_p"] - mcnemar_exact(5, 0)) < 1e-12)
    q = _bh([0.01, 0.04, 0.03])
    check("BH q values", max(q) <= 0.04 + 1e-12 and q[0] <= q[2] + 1e-12)
    print("paired_eval self-test: %s" % (
        "FAIL " + ", ".join(fails) if fails else "ok"))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--key", default="auto", choices=("auto", "input", "id"))
    ap.add_argument("--group-by", default="")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--json", default="")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.a or not args.b:
        ap.error("--a and --b are required (or use --self-test)")
    out = run_pair(args)
    print_report(out)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
