#!/usr/bin/env python3
"""Aggregate bench_pread.py repetitions into tables and a residual estimate."""
import csv
import json
import os
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "summary.csv")


def med(xs):
    xs = [x for x in xs if x not in ("", None)]
    return statistics.median(float(x) for x in xs) if xs else float("nan")


def spread(xs):
    xs = [float(x) for x in xs if x not in ("", None)]
    if len(xs) < 2:
        return 0.0
    m = statistics.median(xs)
    return (max(xs) - min(xs)) / m * 100 if m else 0.0


def fmt(v, nd=1):
    return f"{v:.{nd}f}"


def main():
    if not os.path.exists(PATH):
        sys.exit(f"missing {PATH}")
    rows = list(csv.DictReader(open(PATH)))
    raw_path = os.path.join(HERE, "raw_runs.jsonl")
    raw_rows = ([json.loads(line) for line in open(raw_path)] if os.path.exists(raw_path) else [])
    ok = [r for r in rows if not r.get("error")]
    bad = [r for r in rows if r.get("error")]
    groups = defaultdict(list)
    for r in ok:
        key = (r["mode"], r["cache"], int(r["size"]), int(r["workers"]), r["align"],
               int(r["file_align"]), int(r["buf_align"]))
        groups[key].append(r)

    def agg(key):
        rs = groups[key]
        return {
            "n": len(rs),
            "tput": med([r["throughput_mib_s"] for r in rs]),
            "iops": med([r["iops"] for r in rs]),
            "p50": med([r["p50_us"] for r in rs]),
            "p95": med([r["p95_us"] for r in rs]),
            "p99": med([r["p99_us"] for r in rs]),
            "cpu": med([r["cpu_pct"] for r in rs]),
            "spread": spread([r["throughput_mib_s"] for r in rs]),
        }

    out = []
    w = out.append
    w("# Generated tables\n")
    w(f"Rows: {len(rows)} total, {len(ok)} successful, {len(bad)} failed.  ")
    w("Each cell is the median over repetitions; `spread%` is (max-min)/median "
      "of throughput across repetitions.\n")
    if bad:
        w("## Failed runs\n")
        w("| mode | size | workers | align | error |")
        w("|---|---|---|---|---|")
        for r in bad:
            w(f"| {r['mode']} | {r['size']} | {r['workers']} | {r['align']} | {r['error'][:160]} |")
        w("")

    w("## Correctness\n")
    verified = [r["verify"] for r in raw_rows if r.get("verify")]
    pages = sum(int(v["pages_checked"]) for v in verified)
    full = sum(int(v["full_compares"]) for v in verified)
    fails = sum(int(v["failure_count"]) for v in verified)
    w(f"{len(verified)} runs x 200 sample reads: {pages} page headers checked, "
      f"{full} full-content comparisons, {fails} failures.\n")

    order = [("buffered", "off0"), ("buffered", "off512"), ("buffered", "off2048"),
             ("buffered", "off1"), ("direct", "off0_buf0"), ("direct", "off512_buf0"),
             ("direct", "off0_buf512"), ("direct", "off1_buf0")]

    for size in (4096, 65536, 1048576):
        w(f"## size = {size} bytes\n")
        w("| mode | align | workers | MiB/s | IOPS | p50 us | p95 us | p99 us | CPU% | spread% |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for mode, align in order:
            for workers in (1, 4, 16):
                key = (mode, "cold" if mode == "buffered" else "n/a", size, workers,
                       align, {"off0": 0, "off512": 512, "off2048": 2048, "off1": 1,
                               "off0_buf0": 0, "off512_buf0": 512, "off0_buf512": 0,
                               "off1_buf0": 1}[align],
                       0 if align != "off0_buf512" else 512)
                if key not in groups:
                    continue
                a = agg(key)
                w(f"| {mode} | {align} | {workers} | {fmt(a['tput'])} | {a['iops']:.0f} | "
                  f"{fmt(a['p50'])} | {fmt(a['p95'])} | {fmt(a['p99'])} | {fmt(a['cpu'])} | "
                  f"{fmt(a['spread'])} |")
        w("")

    w("## Concurrency scaling (throughput at N workers / 1 worker)\n")
    w("| mode | size | align | 4w/1w | 16w/1w | 16w/4w |")
    w("|---|---|---|---|---|---|")
    for mode, align in order:
        for size in (4096, 8192, 16384, 65536, 1048576):
            vals = {}
            for workers in (1, 4, 16):
                key = (mode, "cold" if mode == "buffered" else "n/a", size, workers,
                       align, {"off0": 0, "off512": 512, "off2048": 2048, "off1": 1,
                               "off0_buf0": 0, "off512_buf0": 512, "off0_buf512": 0,
                               "off1_buf0": 1}[align],
                       0 if align != "off0_buf512" else 512)
                if key in groups:
                    vals[workers] = agg(key)["tput"]
            if len(vals) == 3 and vals[1]:
                w(f"| {mode} | {size} | {align} | {vals[4]/vals[1]:.2f} | "
                  f"{vals[16]/vals[1]:.2f} | {vals[16]/vals[4]:.2f} |")
    w("")

    w("## Alignment effect (throughput relative to off0 at the same mode/size/workers)\n")
    w("| mode | size | workers | off512 | off2048 | off1 | buf512 |")
    w("|---|---|---|---|---|---|---|")
    for mode in ("buffered", "direct"):
        base_align = "off0" if mode == "buffered" else "off0_buf0"
        for size in (4096, 8192, 16384, 65536, 1048576):
            for workers in (1, 4, 16):
                base = None
                for align in ([base_align] if mode == "buffered" else [base_align]):
                    key = (mode, "cold" if mode == "buffered" else "n/a", size, workers,
                           align, 0, 0)
                    if key in groups:
                        base = agg(key)["tput"]
                if not base:
                    continue
                variants = ([("off512", 512, 0), ("off2048", 2048, 0), ("off1", 1, 0), None]
                            if mode == "buffered" else
                            [("off512_buf0", 512, 0), None, ("off1_buf0", 1, 0),
                             ("off0_buf512", 0, 512)])
                cells = []
                for v in variants:
                    if v is None:
                        cells.append("-")
                        continue
                    align, delta, boff = v
                    key = (mode, "cold" if mode == "buffered" else "n/a", size, workers,
                           align, delta, boff)
                    cells.append(f"{agg(key)['tput']/base:.3f}" if key in groups else "-")
                w(f"| {mode} | {size} | {workers} | " + " | ".join(cells) + " |")
    w("")

    warm = [r for r in rows if r.get("cache") == "warm" and not r.get("error")]
    if warm:
        w("## Warm page-cache control (4 KiB, 16 workers)\n")
        w("| align | MiB/s | IOPS | p50 us | p99 us | CPU% |")
        w("|---|---|---|---|---|---|")
        for r in warm:
            w(f"| {r['align']} | {float(r['throughput_mib_s']):.1f} | {float(r['iops']):.0f} | "
              f"{float(r['p50_us']):.1f} | {float(r['p99_us']):.1f} | {float(r['cpu_pct']):.1f} |")
        w("")

    spreads = [spread(g) for g in
               ([r["throughput_mib_s"] for r in rows_g] for rows_g in groups.values())]
    load = [float(r["loadavg_before"]) for r in rows if r.get("loadavg_before")]
    w("## Residuals / noise\n")
    w(f"- Median throughput spread across repetitions: {fmt(med(spreads))}% "
      f"(max {fmt(max(spreads))}%).")
    if load:
        w(f"- 1-min load average during runs: min {min(load):.2f}, median {med(load):.2f}, "
          f"max {max(load):.2f} on {os.cpu_count()} CPUs.")

    text = "\n".join(out) + "\n"
    with open(os.path.join(HERE, "TABLES.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
