#!/usr/bin/env python3
"""Regenerate the tables in README.md from raw/*.jsonl (min across repeats).

usage: summarize.py            # prints markdown tables
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")


def load(name):
    best = {}
    load_line = ""
    for line in open(os.path.join(RAW, name)):
        line = line.strip()
        if not line:
            continue
        if not line.startswith("{"):
            if line.startswith("load_"):
                load_line += line + " "
            continue
        d = json.loads(line)
        k = (d["variant"], d["rows"], d["shard_rows"])
        if k not in best or d["min_ms"] < best[k]["min_ms"]:
            best[k] = d
    return best, load_line.strip()


def main_table(best):
    print("| variant | rows | median ms | min ms | p90 ms | rows/s (min) |")
    print("|---|---|---|---|---|---|")
    for r in (1, 32, 128):
        for v in ("f32_scalar", "i8_scalar", "f32_avx2_rb8", "i8_fma_avx2_rb8", "i8_madd_avx2_rb8"):
            d = best[(v, r, 3008)]
            print(f"| {v} | {r} | {d['median_ms']:.4f} | {d['min_ms']:.4f} | {d['p90_ms']:.4f} | {d['rows_per_s']:.1f} |")


def ratio_table(best):
    print("| rows | i8_fma / f32_avx2 | i8_madd / f32_avx2 | i8_scalar / f32_scalar | i8_fma / f32_scalar |")
    print("|---|---|---|---|---|")
    for r in (1, 32, 128):
        f32a = best[("f32_avx2_rb8", r, 3008)]["min_ms"]
        f32s = best[("f32_scalar", r, 3008)]["min_ms"]
        print(f"| {r} | {f32a / best[('i8_fma_avx2_rb8', r, 3008)]['min_ms']:.2f}x | "
              f"{f32a / best[('i8_madd_avx2_rb8', r, 3008)]['min_ms']:.2f}x | "
              f"{f32s / best[('i8_scalar', r, 3008)]['min_ms']:.2f}x | "
              f"{f32s / best[('i8_fma_avx2_rb8', r, 3008)]['min_ms']:.2f}x |")


def sweep_table(best):
    shards = (256, 512, 1024, 1504, 2048, 3008, 4096, 6016)
    print("| shard rows | int8 KiB | f32 KiB | i8_fma ns/w | f32_avx2 ns/w | i8_madd ns/w |")
    print("|---|---|---|---|---|---|")
    for sh in shards:
        def nsw(v, kib):
            d = best[(v, 1, sh)]
            return d["min_ms"] * 1e6 / (sh * 128)
        print(f"| {sh} | {sh * 128 / 1024:.0f} | {sh * 128 * 4 / 1024:.0f} | "
              f"{nsw('i8_fma_avx2_rb8', 0):.3f} | {nsw('f32_avx2_rb8', 0):.3f} | {nsw('i8_madd_avx2_rb8', 0):.3f} |")


if __name__ == "__main__":
    one, load1 = load("single.jsonl")
    eight, load8 = load("eight.jsonl")
    sweep, load_s = load("sweep.jsonl")
    print("## single thread (per-core shard, 3008 rows)\n")
    print(f"load: {load1}\n")
    main_table(one)
    print("\n## ratios (min)\n")
    ratio_table(one)
    print("\n## 8 threads, aggregate (same shard per core)\n")
    print(f"load: {load8}\n")
    main_table(eight)
    print("\n## L2 sweep, single thread, rows=1\n")
    print(f"load: {load_s}\n")
    sweep_table(sweep)
