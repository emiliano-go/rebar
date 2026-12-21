#!/usr/bin/env python3
"""Aggregate results.jsonl from run_matrix.sh into a table.

Every number is computed from the recorded runs; nothing is assumed about
what a variant should have done. Speed ratios are against the baseline's own
minimum, and parity comes from the single record pass per variant.
"""
import json
import statistics
import sys
from collections import defaultdict

ORDER = [
    "base",
    "kv_f16",
    "kv_int8",
    "weights_f16",
    "skip25",
    "skip50",
    "route_0.9",
    "route_1.0",
    "prefetch_8",
    "prefetch_16",
    "prefetch_32",
    "window_64",
    "window_256",
    "weights_f16_prefetch16",
]


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else float("nan")


def main(path):
    timing = defaultdict(list)
    paired = defaultdict(list)
    record = {}
    block_base = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            j = json.loads(line)
            if j["pass"] == "timing":
                timing[j["label"]].append(j)
                # A round-robin block starts at each baseline run: pair every
                # variant in it with that baseline so a load swing cancels.
                if j["label"] == "base":
                    block_base = j["decode_tok_s_min"]
                elif block_base:
                    paired[j["label"]].append(j["decode_tok_s_min"] / block_base)
            else:
                record[j["label"]] = j
    labels = [l for l in ORDER if l in timing] + [l for l in timing if l not in ORDER]
    base = timing["base"]
    base_dec = min(j["decode_tok_s_min"] for j in base)
    base_pre = min(j["prefill_tok_s_min"] for j in base)

    hdr = (
        f"{'variant':22} {'n':>3} {'kv_mode':>7} {'kv_MB':>6} {'rss_MB':>7} "
        f"{'dec_min':>8} {'dec_med':>8} {'x':>6} {'pair_x':>6} {'pre_min':>8} {'pre_x':>6} "
        f"{'maxabs':>9} {'top1':>6} {'kl':>9} {'ce_got':>7} {'skip%':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for label in labels:
        rs = timing[label]
        dec = [j["decode_tok_s_min"] for j in rs]
        pre = [j["prefill_tok_s_min"] for j in rs]
        rss = statistics.median(j["rss_mb"] for j in rs)
        kvmb = rs[0]["kv_bytes"] / 1e6
        rec = record.get(label)
        if rec and rec.get("parity"):
            p = rec["parity"]
            maxabs, top1, kl, ce = p["max_abs"], p["top1"], p["kl"], p["ce_got"]
        else:
            maxabs = top1 = kl = ce = float("nan")
        if rec:
            run, skip = rec["layers_run"], rec["layers_skipped"]
        else:
            run = skip = 0
        skippct = 100.0 * skip / (run + skip) if run + skip else 0.0
        px = statistics.median(paired[label]) if paired[label] else float("nan")
        print(
            f"{label:22} {len(rs):>3} {rs[0]['kv_mode']:>7} {kvmb:>6.2f} {rss:>7.2f} "
            f"{min(dec):>8.0f} {med(dec):>8.0f} {min(dec)/base_dec:>6.2f} "
            f"{px:>6.2f} "
            f"{min(pre):>8.0f} {min(pre)/base_pre:>6.2f} "
            f"{maxabs:>9.5f} {top1:>6.3f} {kl:>9.6f} {ce:>7.3f} {skippct:>6.1f}"
        )

    print()
    print(f"baseline decode min {base_dec:.0f} tok/s, prefill min {base_pre:.0f} tok/s")
    print(f"baseline decode median {med([j['decode_tok_s_min'] for j in base]):.0f} tok/s")
    print("x = variant min / baseline min (higher is faster)")
    print("pair_x = median over rounds of variant/base decode, same round")
    print("n = timing repetitions (each is min over its own rounds)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results.jsonl")
