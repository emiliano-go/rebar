#!/usr/bin/env python3
"""Measure the join path: Rust verdict plus the Python span fallback.

`join_on_record` is the consumer's multi-subject attestation gate. The Rust
organ answers the exact-stem question; when it cannot, `consumer_text` scans
the virtual document's spans with the trailing-e tolerance. This benchmark
keeps both halves honest and reports, per case, the median wall time of

  * the Rust verdict alone (`rust`),
  * the whole `join_on_record`, cold (span stems built now) and warm.

Run from the repository root with an interpreter that has the organ importable:

    TMPDIR=/data/agent-work/tmp .venv/bin/python perf/bench_join.py
    TMPDIR=/data/agent-work/tmp .venv/bin/python perf/bench_join.py --docs 500 \
        --work /data/agent-work/tmp/bench_join --json-out /data/agent-work/tmp/join.json

The corpus and archive are deterministic and reused across runs, so two
checkouts measure the same bytes (pass --work to keep them somewhere with
space; /tmp is often quota-limited). Numbers are machine-specific.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time


def build_corpus(folder, n_docs):
    os.makedirs(folder, exist_ok=True)
    topics = [("supplier", "delivery", "penalty clause", "warehouse"),
              ("invoice", "reconciliation", "audit", "payment"),
              ("maintenance", "schedule", "spare parts", "downtime"),
              ("shipping", "carrier", "lead time", "customs"),
              ("payroll", "overtime", "timesheet", "approval"),
              ("inventory", "stock level", "reorder point", "shrinkage"),
              ("customer", "escalation", "refund", "warranty"),
              ("security", "badge access", "incident", "rotation")]
    for i in range(n_docs):
        t = topics[i % len(topics)]
        body = ["# Operations note %04d" % i]
        for s in range(6):
            body.append("\n## %s %d" % (t[s % len(t)].title(), s))
            body.append(
                "The %s review covered %s and %s. The team agreed to revisit the %s "
                "after the next %s. Delivery lead times improved to %d days and the "
                "warehouse capacity stayed at %d%%." % (
                    t[0], t[1], t[2], t[3], t[0],
                    10 + (i + s) % 20, 60 + (i * 7 + s * 3) % 40))
        with open(os.path.join(folder, "note_%04d.md" % i), "w", encoding="utf-8") as fh:
            fh.write("\n".join(body) + "\n")


def pct(values, q):
    xs = sorted(values)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def bench(fn, n):
    vals = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        vals.append((time.perf_counter() - t0) * 1000.0)
    return {"p50": round(statistics.median(vals), 4), "p95": round(pct(vals, 0.95), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd(), help="checkout to measure")
    ap.add_argument("--docs", type=int, default=200)
    ap.add_argument("--work", default=os.path.join(
        os.environ.get("TMPDIR", "/tmp"), "rebar-bench-join"))
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    for p in (root, os.path.join(root, "organ"), os.path.join(root, "organ", "consumer"),
              os.path.join(root, "model")):
        if p not in sys.path:
            sys.path.insert(0, p)
    corpus = os.path.join(args.work, "docs")
    archive = os.path.join(args.work, "archive")
    build_corpus(corpus, args.docs)
    os.environ["REBAR_ORGAN_RS_ARCHIVE"] = archive
    os.environ.setdefault("REBAR_ORGAN_RS_BIN",
                          os.path.join(root, "organ-rs", "target", "release", "rebar-organ"))
    os.environ["REBAR_TOTEM"] = "0"

    import ingest
    import consumer_text as ct

    paths = sorted(os.path.join(corpus, n) for n in os.listdir(corpus))
    t0 = time.perf_counter()
    _doc, _L, ctx = ingest.ingest_files(paths)
    ingest_ms = (time.perf_counter() - t0) * 1000.0
    rust = ctx["rust"]
    out = {"root": root, "docs": args.docs, "sections": len(ctx.get("sections") or []),
           "ingest_ms": round(ingest_ms, 2), "cases": {}}

    cases = {
        "cooccur_exact": ["suppl", "deliv"],
        "trailing_e": ["leave", "suppl"],
        "absent_stem": ["suppl", "zzzzz"],
        "present_no_join": ["badge", "payroll"],
        "three_stems": ["suppl", "deliv", "note"],
    }
    for name, stems in cases.items():
        rust._join_cache._items.clear()
        r = bench(lambda: rust.join_on_record(stems), 20)
        ctx.pop("_spanstems", None)
        ctx.pop("_join_spans_cache", None)
        cold = bench(lambda: ct.join_on_record(stems, ctx), 5)
        warm = bench(lambda: ct.join_on_record(stems, ctx), 20)
        out["cases"][name] = {"rust": r, "full_cold": cold, "full_warm": warm}

    words = ["supplier delivery", "invoice reconciliation", "warehouse capacity",
             "maintenance schedule", "carrier lead time", "payroll overtime",
             "inventory reorder", "customer refund", "badge access", "penalty clause"]
    queries = [words[i % len(words)] + " note %04d" % (i % args.docs) for i in range(50)]
    ctx.pop("_spanstems", None)
    ctx.pop("_join_spans_cache", None)
    for q in queries:  # warm: build the span stems once, as a session would
        rust._join_cache._items.clear()
        ct.join_on_record(ct.anchor_stems(q), ctx)
    t0 = time.perf_counter()
    for q in queries:
        rust._join_cache._items.clear()
        ct.join_on_record(ct.anchor_stems(q), ctx)
    warm_ms = (time.perf_counter() - t0) * 1000.0
    out["mixed_50_warm_ms"] = round(warm_ms, 2)
    out["mixed_50_warm_ms_per_query"] = round(warm_ms / len(queries), 3)

    print(json.dumps(out, indent=2, sort_keys=True))
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(out, fh, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
