#!/usr/bin/env python3
"""Minima of the paired A/B runs (ab.sh): f16 rates as ratios over f32.

Every rep is kept; the minimum time (maximum tok/s) is the least-contended
sample, which is the closest this shared box gets to the kernel's own speed.
usage: ab_summary.py [raw-dir]
"""
import glob
import json
import os
import re
import sys


def parse(path):
    out = {}
    for line in open(path):
        f = line.split()
        if not f:
            continue
        if f[0] == "prefill" and len(f) > 2 and f[1] != "cold":
            m = re.search(r"\((\d+) tok/s", line)
            if m:
                out["prefill"] = float(m.group(1))
        elif f[0] == "decode":
            m = re.search(r"\((\d+) tok/s", line)
            if m:
                out["decode"] = float(m.group(1))
        elif f[0] == "resident":
            out["rss"] = float(f[1])
    return out


def main():
    raw = sys.argv[1] if len(sys.argv) > 1 else "raw"
    best = {}
    for path in glob.glob(os.path.join(raw, "ab-*.txt")):
        m = re.match(r"ab-(.+)-T(\d+)-r(\d+)\.txt", os.path.basename(path))
        if not m:
            continue
        mode, t = m.group(1), int(m.group(2))
        row = parse(path)
        b = best.setdefault((mode, t), {"prefill": 0.0, "decode": 0.0, "rss": 0.0})
        b["prefill"] = max(b["prefill"], row.get("prefill", 0))
        b["decode"] = max(b["decode"], row.get("decode", 0))
        b["rss"] = max(b["rss"], row.get("rss", 0))
    out = {}
    for t in (1, 4, 8, 16):
        if ("f32", t) not in best:
            continue
        ref = best[("f32", t)]
        for mode in ("f32", "f16-all", "f16-matvec"):
            if (mode, t) not in best:
                continue
            b = best[(mode, t)]
            row = {
                "prefill_tok_s": b["prefill"],
                "decode_tok_s": b["decode"],
                "prefill_ratio": b["prefill"] / ref["prefill"],
                "decode_ratio": b["decode"] / ref["decode"],
                "rss_mb": b["rss"],
            }
            out.setdefault(mode, {})[t] = row
            print(
                f"{mode:11s} T={t:2d}  prefill {b['prefill']:8.0f} tok/s "
                f"({row['prefill_ratio']:.2f}x)  decode {b['decode']:8.0f} tok/s "
                f"({row['decode_ratio']:.2f}x)  RSS {b['rss']:.1f} MB"
            )
    with open(os.path.join(raw, "ab-summary.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
