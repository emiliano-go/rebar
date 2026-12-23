#!/usr/bin/env python3
"""Turn saved tau2 runs into the results table (markdown).

    python bench/tau2/report.py \
        --run baseline=/data/agent-work/tmp/tau2_baseline \
        --run improved=/data/agent-work/tmp/tau2_v4 \
        --out /data/agent-work/tmp/tau2_rebar_results.md

A run directory holds ``<tag>_<domain>_<task>.json`` files written by
``run.py``.  Only task ids present in both runs are compared for the
win/loss column; every run's own aggregate is over all its tasks.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict


def load_run(path: str) -> dict:
    """(domain, task_id) -> reward, read from the per-task JSON files."""
    rows = {}
    for fp in glob.glob(os.path.join(path, "*_*_*.json")):
        base = os.path.basename(fp)
        if base.endswith("_summary.json") or "_work" in base:
            continue
        try:
            data = json.load(open(fp))
        except (ValueError, OSError):
            continue
        row = data.get("row") or {}
        if "task_id" not in row or "domain" not in row:
            continue
        rows[(row["domain"], str(row["task_id"]))] = {
            "reward": row.get("reward"),
            "seconds": row.get("seconds"),
            "messages": row.get("messages"),
            "error": row.get("error") or "",
        }
    return rows


def aggregate(rows: dict) -> dict:
    by = defaultdict(list)
    for (domain, _tid), row in rows.items():
        by[domain].append(row)
    out = {}
    for domain, items in by.items():
        rewards = [r["reward"] for r in items if r["reward"] is not None]
        out[domain] = {
            "n": len(items),
            "scored": len(rewards),
            "pass": sum(1 for r in rewards if r >= 1.0),
            "mean": (sum(rewards) / len(rewards)) if rewards else 0.0,
            "seconds": sum((r["seconds"] or 0) for r in items),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[],
                    help="label=directory")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    runs = []
    for spec in args.run:
        label, _, path = spec.partition("=")
        runs.append((label, path, load_run(path)))

    lines = ["# Rebar on tau2-bench", ""]
    lines.append("| run | domain | tasks | scored | pass@1 | mean reward | minutes |")
    lines.append("|---|---|---|---|---|---|---|")
    for label, _path, rows in runs:
        for domain, a in sorted(aggregate(rows).items()):
            lines.append("| %s | %s | %d | %d | %d/%d | %.3f | %.1f |" % (
                label, domain, a["n"], a["scored"], a["pass"], a["scored"],
                a["mean"], (a["seconds"] or 0) / 60.0))
    if len(runs) >= 2:
        (la, _pa, ra), (lb, _pb, rb) = runs[0], runs[-1]
        common = sorted(set(ra) & set(rb))
        wins = [k for k in common
                if (rb[k]["reward"] or 0) > (ra[k]["reward"] or 0)]
        losses = [k for k in common
                  if (rb[k]["reward"] or 0) < (ra[k]["reward"] or 0)]
        ties = [k for k in common
                if (rb[k]["reward"] or 0) == (ra[k]["reward"] or 0)]
        lines += ["", "## %s -> %s on the same tasks" % (la, lb), ""]
        lines.append("- compared: %d tasks" % len(common))
        lines.append("- wins: %d, losses: %d, ties: %d" % (
            len(wins), len(losses), len(ties)))
        if wins:
            lines.append("- won: " + ", ".join("%s/%s" % k for k in wins))
        if losses:
            lines.append("- lost: " + ", ".join("%s/%s" % k for k in losses))
    text = "\n".join(lines) + "\n"
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
