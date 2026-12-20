#!/usr/bin/env python3
"""Collect multi-view answer pools for saved LongMemEval cases, one trace per case.

The multi-view organ (``organ/consumer/multiview.py``) already manufactures a
pool of independent readings per question and records the whole pool when
``REBAR_MULTIVIEW_TRACE`` is set.  That trace is the support graph the AAP
answer-act policy needs; this driver runs the real engine serially so each
case's trace lines land in their own file, then keeps the ordinary qa_bench
row beside it.

No model server, no GPU, no gold is read by the engine.  The output is a
scratch directory with ``rows.jsonl``, ``traces/<qid>.jsonl`` and a manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))

import longmemeval_run as L  # noqa: E402
import qa_bench as Q  # noqa: E402


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _dataset_path():
    return getattr(L, "DEFAULT_DATASET", None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True, help="scratch root for cases")
    ap.add_argument("--out", default=None,
                    help="rows.jsonl (default <work>/rows.jsonl)")
    ap.add_argument("--trace-dir", default=None,
                    help="per-case traces (default <work>/traces)")
    ap.add_argument("--limit", type=int, default=0, help="first N cases")
    ap.add_argument("--sample", type=int, default=0,
                    help="deterministic type-balanced N-case slice")
    ap.add_argument("--split", choices=["all", "dev", "heldout"],
                    default="all")
    ap.add_argument("--qid", action="append", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--shard", type=int, default=0,
                    help="run only cases with index %% shards == shard")
    ap.add_argument("--shards", type=int, default=1,
                    help="number of disjoint collector processes")
    ap.add_argument("--multiview", default="1",
                    help="REBAR_MULTIVIEW setting (default 1)")
    args = ap.parse_args(argv)

    os.makedirs(args.work, exist_ok=True)
    out_path = args.out or os.path.join(args.work, "rows.jsonl")
    trace_dir = args.trace_dir or os.path.join(args.work, "traces")
    os.makedirs(trace_dir, exist_ok=True)

    cases = L.load_cases()
    picked = L.split_cases(
        Q.select_cases(cases, limit=args.limit or None,
                       sample=args.sample or None, qids=args.qid,
                       seed=args.seed),
        args.split)

    done = {}
    if args.resume and os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                done[row["qid"]] = row
        print("resume: %d rows already collected" % len(done), flush=True)

    os.environ["REBAR_MULTIVIEW"] = str(args.multiview)
    started = time.time()
    rows = list(done.values())
    with open(out_path, "a" if args.resume else "w", encoding="utf-8") as out:
        for index, case in enumerate(picked):
            if args.shards > 1 and index % args.shards != args.shard:
                continue
            qid = case["question_id"]
            if qid in done:
                continue
            trace = os.path.join(trace_dir, qid + ".jsonl")
            if os.path.exists(trace):
                os.unlink(trace)
            os.environ["REBAR_MULTIVIEW_TRACE"] = trace
            t0 = time.time()
            row = L.run_case(index, case, args.work, timeout=args.timeout)
            row["collect_s"] = round(time.time() - t0, 3)
            row["trace_path"] = os.path.relpath(trace, args.work)
            out.write(json.dumps(row) + "\n")
            out.flush()
            rows.append(row)
            print("[%d/%d] %s %s %s %.1fs" % (
                index + 1, len(picked), qid, row.get("status"),
                row.get("type"), row["collect_s"]), flush=True)

    manifest = {
        "schema": "aap-pool-collection/v1",
        "root": ROOT,
        "commit": os.popen("git -C %s rev-parse HEAD" % ROOT).read().strip(),
        "dataset": _dataset_path(),
        "dataset_sha256": (_sha(_dataset_path())
                           if _dataset_path() and os.path.exists(
                               _dataset_path()) else None),
        "split": args.split, "seed": args.seed,
        "shard": args.shard, "shards": args.shards,
        "requested": len(picked), "collected": len(rows),
        "multiview": str(args.multiview),
        "elapsed_s": round(time.time() - started, 1),
        "env": {k: os.environ.get(k) for k in (
            "REBAR_FASTPATH_LIB", "REBAR_ORGAN_RS_BIN", "TMPDIR")},
    }
    with open(os.path.join(args.work, "manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    print("wrote %s (%d rows)" % (out_path, len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
