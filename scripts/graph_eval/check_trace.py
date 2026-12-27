#!/usr/bin/env python3
"""Completeness check for a graph-eval run: every turn closed once, with its required records.

Usage: check_trace.py RUN_DIR [--baseline BASELINE_JSON]
With --baseline, also reports rows whose valid flag differs from the baseline run.
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--baseline", default=None)
    args = ap.parse_args(argv)

    turns = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(args.run_dir, "trace", "graph-trace-*.jsonl"))):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                turns[rec["turn"]].append(rec)

    problems = Counter()
    verdict = {}
    for turn_id, recs in turns.items():
        kinds = [r["type"] for r in recs]
        if kinds.count("turn_start") != 1:
            problems["turn_start_count"] += 1
        if kinds.count("turn_end") != 1:
            problems["turn_end_count"] += 1
        if "decision" not in kinds:
            problems["no_decision"] += 1
        if not any(r["type"] == "event" and r.get("name") == "verdict" for r in recs):
            problems["no_verdict"] += 1
        if kinds and kinds[-1] != "turn_end":
            problems["turn_end_not_last"] += 1
        proposed = any(r["type"] == "decision" and r.get("chosen") for r in recs)
        if proposed and "graph" not in kinds and not any(
                r.get("name") == "rejected" for r in recs if r["type"] == "event"):
            problems["proposed_without_graph"] += 1
        end = [r for r in recs if r["type"] == "turn_end"]
        ver = [r for r in recs if r["type"] == "event" and r.get("name") == "verdict"]
        if ver:
            verdict[turn_id] = bool(ver[-1]["data"].get("valid"))

    print("turns=%d records=%d" % (len(turns), sum(len(v) for v in turns.values())))
    print("problems=%s" % (dict(problems) or "none"))

    if args.baseline:
        with open(args.baseline, encoding="utf-8") as fh:
            base = json.load(fh)
        base_valid = {}
        for cat, rows in base.get("rows", {}).items():
            for row in rows:
                base_valid[row["id"]] = bool(row["valid"])
        diff = []
        compared = 0
        for turn_id, ok in verdict.items():
            row_id = turn_id.split(":", 1)[1]
            if row_id in base_valid:
                compared += 1
                if base_valid[row_id] != ok:
                    diff.append(row_id)
        print("compared=%d differs=%d %s" % (compared, len(diff), diff[:20]))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
