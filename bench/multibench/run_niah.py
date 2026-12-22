#!/usr/bin/env python3
"""Pillar 4a: needle-in-a-haystack retrieval over REBAR's external archive."""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time

from common import ROOT, configure_env, latency_summary, rss_mb, write_json

configure_env()
from organ.consumer.rust_organ import RustOrgan  # noqa: E402

WORK = "/data/agent-work/tmp/mb_niah"
VOCAB = ("harbor ledger quarry meadow lantern copper willow granite "
         "tunnel orchard beacon marble timber prairie compass furnace "
         "junction lattice mercury portfolio capsule terrace bramble").split()
PIERS = ("north", "south", "east", "west", "upper", "lower")


def filler_doc(rng, nbytes, doc_id):
    words = []
    while sum(len(w) + 1 for w in words) < nbytes:
        words.append(rng.choice(VOCAB))
    return doc_id, ("FIELD NOTES %s\n%s\n" % (doc_id, " ".join(words))).encode()


def needle_doc(pier, code):
    return "The maintenance code for the %s pier is %s." % (pier, code)


def build_haystack(size_bytes, depth, decoys, seed=20261222, chunk=800):
    rng = random.Random(seed + size_bytes + int(depth * 1000) + decoys)
    items = []
    n = max(1, size_bytes // chunk)
    for i in range(n):
        items.append(filler_doc(rng, chunk, "filler-%05d" % i))
    true_code = "N-%04d" % rng.randrange(1000, 9999)
    pos = min(len(items), max(0, int(len(items) * depth)))
    items.insert(pos, ("needle-true", needle_doc("north", true_code).encode()))
    for j in range(decoys):
        p = rng.randrange(0, len(items) + 1)
        pier = PIERS[(j + 1) % len(PIERS)]
        code = "%s-%04d" % (pier[0].upper(), rng.randrange(1000, 9999))
        items.insert(p, ("needle-decoy-%d" % j,
                         needle_doc(pier, code).encode()))
    return items, true_code


def run_case(size_bytes, depth, decoys, binary, work):
    archive = os.path.join(work, "arch_%d_%d_%d" % (size_bytes, int(depth * 100), decoys))
    shutil.rmtree(archive, ignore_errors=True)
    organ = RustOrgan(binary, archive)
    items, true_code = build_haystack(size_bytes, depth, decoys)
    t0 = time.perf_counter()
    try:
        organ.ingest_blobs(items)
        ingest_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        hits = organ.search_hits(
            "What is the maintenance code for the north pier?", k=10)
        search_s = time.perf_counter() - t0
    finally:
        organ.close()
    ranked = [h.get("doc_id") for h in hits]
    rank = ranked.index("needle-true") + 1 if "needle-true" in ranked else None
    shutil.rmtree(archive, ignore_errors=True)
    return {
        "haystack_bytes": sum(len(b) for _, b in items),
        "approx_tokens": sum(len(b) for _, b in items) // 4,
        "depth": depth, "decoys": decoys, "true_code": true_code,
        "docs": len(items), "rank": rank,
        "recall_at_1": rank == 1, "recall_at_10": rank is not None,
        "top10": ranked,
        "ingest_seconds": round(ingest_s, 3),
        "search_seconds": round(search_s, 4),
    }


def accidental_hit(size_bytes, binary, work):
    """No needle for the queried pier: does the product abstain or invent a code?"""
    from common import Context
    rng = random.Random(9911 + size_bytes)
    items = [filler_doc(rng, 800, "filler-%05d" % i)
             for i in range(max(1, size_bytes // 800))]
    # Add a needle for the wrong pier, so the archive is nonempty but the
    # question is unanswerable.
    items.insert(len(items) // 2,
                 ("needle-south", needle_doc("south", "S-4242").encode()))
    text = "\n".join(b.decode() for _, b in items)
    with Context(text, "haystack.txt") as ctx:
        status, value, _span, ms = ctx.ask(
            "What is the maintenance code for the north pier?", "span")
    return {
        "haystack_bytes": size_bytes,
        "status": status,
        "abstain": status == "abstain",
        "value": str(value)[:200],
        "ms": round(ms, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/agent-work/tmp/multibench-results/niah.json")
    ap.add_argument("--sizes", default="4096,8192,16384,32768,65536,131072")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--decoys", default="3")
    args = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    binary = os.environ.get("REBAR_ORGAN_RS_BIN") or os.path.join(
        ROOT, "organ-rs/target/release/rebar-organ")
    rows = []
    for size in [int(x) for x in args.sizes.split(",") if x.strip()]:
        for depth in [float(x) for x in args.depths.split(",") if x.strip()]:
            for decoys in [int(x) for x in args.decoys.split(",") if x.strip()]:
                row = run_case(size, depth, decoys, binary, WORK)
                rows.append(row)
                print("bytes=%-7d ~tok=%-6d depth=%.1f decoys=%d rank=%s ingest=%.2fs search=%.3fs"
                      % (row["haystack_bytes"], row["approx_tokens"], depth,
                         decoys, row["rank"], row["ingest_seconds"],
                         row["search_seconds"]))
    accidental = [accidental_hit(int(x), binary, WORK)
                  for x in args.sizes.split(",") if x.strip()]
    n = max(1, len(rows))
    report = {
        "benchmark": "RULER-style needle retrieval over REBAR external archive",
        "note": "adapted: archive retrieval, not a long-context model score; 1k-32k tokens = 4k-128k bytes",
        "rows": rows,
        "recall_at_1": round(sum(r["recall_at_1"] for r in rows) / n, 4),
        "recall_at_10": round(sum(r["recall_at_10"] for r in rows) / n, 4),
        "latency_ms": latency_summary([r["search_seconds"] * 1000 for r in rows]),
        "ingest_ms": latency_summary([r["ingest_seconds"] * 1000 for r in rows]),
        "unanswerable": accidental,
        "unanswerable_false_positive_rate": round(
            sum(1 for r in accidental if not r["abstain"]) / len(accidental), 4)
        if accidental else 0.0,
        "peak_rss_mb": rss_mb(),
    }
    write_json(args.out, report)
    print("NIAH-DONE r@1=%.1f%% r@10=%.1f%% unanswerable-fp=%.1f%%"
          % (100 * report["recall_at_1"], 100 * report["recall_at_10"],
             100 * report["unanswerable_false_positive_rate"]))


if __name__ == "__main__":
    main()
