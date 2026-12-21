#!/usr/bin/env python3
"""Paired before/after analysis of two official BFCL summaries.

Both files are ``BFCL_OFFICIAL_JSON`` outputs from ``bfcl_official.py`` run
with the same harness and checker, differing only in ``BFCL_CALL_FUSION``.
Rows are paired by instance id; the exact McNemar test is the two-sided
binomial on the discordant pairs.

Usage:
  python paired.py before.json after.json [--out paired.json]
"""
import argparse
import json
import math
import os


def _mcnemar(gained, lost):
    """Exact two-sided McNemar p-value (binomial, p=0.5)."""
    n = gained + lost
    if not n:
        return None
    k = min(gained, lost)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def _calls(row):
    return row.get("calls") or []


def _call_count(rows):
    return sum(len(_calls(r)) for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    before = json.load(open(args.before, encoding="utf-8"))
    after = json.load(open(args.after, encoding="utf-8"))
    report = {"before": os.path.abspath(args.before),
              "after": os.path.abspath(args.after),
              "sections": {}, "categories": {}}
    for section in before["sections"]:
        b, a = before["sections"][section], after["sections"][section]
        report["sections"][section] = {
            "before": b, "after": a, "delta_pp": 100.0 * (a - b)}
        print("%-12s %7.2f -> %7.2f  %+6.2f pp"
              % (section, 100.0 * b, 100.0 * a, 100.0 * (a - b)))
    for category, bcat in before["categories"].items():
        acat = after["categories"].get(category)
        if acat is None:
            continue
        brows = {r["id"]: r for r in before["rows"].get(category, [])}
        arows = {r["id"]: r for r in after["rows"].get(category, [])}
        ids = sorted(set(brows) & set(arows))
        gained = [i for i in ids if arows[i]["valid"] and not brows[i]["valid"]]
        lost = [i for i in ids if brows[i]["valid"] and not arows[i]["valid"]]
        changed = [i for i in ids
                   if _calls(arows[i]) != _calls(brows[i])]
        entry = {
            "n": len(ids),
            "before_correct": bcat["correct_count"],
            "after_correct": acat["correct_count"],
            "delta_pp": 100.0 * (acat["accuracy"] - bcat["accuracy"]),
            "gained": len(gained), "lost": len(lost),
            "mcnemar_p": _mcnemar(len(gained), len(lost)),
            "calls_before": _call_count(brows.values()),
            "calls_after": _call_count(arows.values()),
            "rows_with_changed_calls": len(changed),
            "gained_ids": gained, "lost_ids": lost,
        }
        report["categories"][category] = entry
        print("%-22s %4d/%4d -> %4d/%4d  %+6.2f pp  +%d/-%d  p=%s  "
              "calls %d->%d (%d rows)"
              % (category, entry["before_correct"], entry["n"],
                 entry["after_correct"], entry["n"], entry["delta_pp"],
                 entry["gained"], entry["lost"],
                 "n/a" if entry["mcnemar_p"] is None
                 else "%.4g" % entry["mcnemar_p"],
                 entry["calls_before"], entry["calls_after"],
                 entry["rows_with_changed_calls"]))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
