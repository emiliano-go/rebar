#!/usr/bin/env python3
"""Paired latency/RSS summary of qa_bench reports for several arms.

Every arm runs the same --sample selection, so rows pair by qid: the report
prints each arm's wall time and per-case median/p95 plus the per-case paired
delta with a bootstrap CI, which is what survives host-load noise.
"""
import argparse
import json
import random
import statistics


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    rows = {r["qid"]: r for r in d["rows"] if r.get("variant") == "baseline"}
    return d["summary"], rows


def boot(deltas, n=4000, seed=0):
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        means.append(sum(rng.choice(deltas) for _ in deltas) / len(deltas))
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", help="NAME=PATH.json")
    ap.add_argument("--base", default=None, help="arm name to pair against")
    args = ap.parse_args(argv)
    arms = {}
    for spec in args.arms:
        name, path = spec.split("=", 1)
        arms[name] = load(path)
    print("%-10s %8s %8s %8s %8s %8s %7s" % ("arm", "wall_s", "median", "p95",
                                            "max", "sum_lat", "EM"))
    for name, (summary, rows) in arms.items():
        lat = sorted(r["latency_s"] for r in rows.values())
        rss = sorted(r["rss_kb"] for r in rows.values())
        print("%-10s %8.1f %8.2f %8.2f %8.2f %8.1f %7.4f  rss_med %.1fMB"
              % (name, summary["elapsed_s"], statistics.median(lat),
                 lat[int(0.95 * (len(lat) - 1))], max(lat), sum(lat),
                 summary.get("em", 0), statistics.median(rss) / 1024.0))
    if args.base and args.base in arms:
        base = arms[args.base][1]
        for name, (summary, rows) in arms.items():
            if name == args.base:
                continue
            common = sorted(set(base) & set(rows))
            deltas = [rows[q]["latency_s"] - base[q]["latency_s"]
                      for q in common]
            lo, hi = boot(deltas)
            ratio = (statistics.median([rows[q]["latency_s"] for q in common])
                     / statistics.median([base[q]["latency_s"] for q in common]))
            print("paired %s vs %s: n=%d median_delta=%+.2fs "
                  "CI[%+.2f,%+.2f] ratio=%.2fx"
                  % (name, args.base, len(common),
                     statistics.median(deltas), lo, hi, ratio))


if __name__ == "__main__":
    main()
