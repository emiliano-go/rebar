#!/usr/bin/env python3
"""Aggregate the raw bench sweep into per-mode/thread ratios over f32.

Reads raw/bench-<mode>-T<threads>-r<rep>.txt written by bench.sh and prints
one row per (mode, threads) with the best (min) prefill and decode rates, the
ratio to the f32 best at the same thread count, and the resident high-water.

usage: summarize.py [raw-dir] [--json out.json]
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
        if f[0] == "load":
            out["load_ms"] = float(f[1])
        elif f[0] == "prefill" and len(f) > 2 and f[1] != "cold":
            m = re.search(r"\((\d+) tok/s", line)
            if m:
                out["prefill_tok_s"] = float(m.group(1))
        elif f[0] == "decode":
            m = re.search(r"\((\d+) tok/s", line)
            if m:
                out["decode_tok_s"] = float(m.group(1))
        elif f[0] == "resident":
            out["resident_mb"] = float(f[1])
    return out


def main():
    raw = sys.argv[1] if len(sys.argv) > 1 else "raw"
    rows = {}
    for path in glob.glob(os.path.join(raw, "bench-*.txt")):
        m = re.match(r"bench-(.+)-T(\d+)-r(\d+)\.txt", os.path.basename(path))
        if not m:
            continue
        mode, t, _rep = m.group(1), int(m.group(2)), m.group(3)
        rows.setdefault((mode, t), []).append(parse(path))
    table = {}
    for (mode, t), reps in rows.items():
        best = {
            "prefill_tok_s": max(r.get("prefill_tok_s", 0) for r in reps),
            "decode_tok_s": max(r.get("decode_tok_s", 0) for r in reps),
            "resident_mb": max(r.get("resident_mb", 0) for r in reps),
            "load_ms": min(r.get("load_ms", 0) for r in reps),
            "reps": len(reps),
        }
        table.setdefault(mode, {})[t] = best
    base = table.get("f32", {})
    out = {}
    for mode in ("f16-all", "f16-emb", "f16-blocks", "f16-all-matvec", "f32"):
        for t in (1, 4, 8, 16):
            if mode not in table or t not in table[mode]:
                continue
            b = table[mode][t]
            ref = base.get(t, {})
            row = {
                "threads": t,
                "prefill_tok_s": b["prefill_tok_s"],
                "decode_tok_s": b["decode_tok_s"],
                "resident_mb": b["resident_mb"],
                "load_ms": b["load_ms"],
                "reps": b["reps"],
                "prefill_ratio": b["prefill_tok_s"] / ref.get("prefill_tok_s", 1) if ref else None,
                "decode_ratio": b["decode_tok_s"] / ref.get("decode_tok_s", 1) if ref else None,
                "rss_ratio": b["resident_mb"] / ref.get("resident_mb", 1) if ref else None,
            }
            out.setdefault(mode, {})[t] = row
            print(
                f"{mode:14s} T={t:2d}  prefill {row['prefill_tok_s']:8.0f} tok/s "
                f"({row['prefill_ratio'] or 1:.2f}x)  decode {row['decode_tok_s']:8.0f} tok/s "
                f"({row['decode_ratio'] or 1:.2f}x)  RSS {row['resident_mb']:.1f} MB"
            )
    if "--json" in sys.argv:
        path = sys.argv[sys.argv.index("--json") + 1]
        with open(path, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
