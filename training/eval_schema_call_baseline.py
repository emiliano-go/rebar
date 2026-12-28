"""Measure the existing PCG/SchemaCallDecoder baseline on the same held-out data.

This is the "before" number for the planner comparison: the same Savant
family holdout and the same BFCL first-N instances, decoded by
``SchemaCallDecoder``.  Evaluation only - no training happens here.

    .venv-cuda/bin/python training/eval_schema_call_baseline.py \
        --ckpt /data/agent-work/tmp/schema_call_head.pt \
        --savant-data /data/agent-work/tmp/savant_fc_10k/live_multiple.jsonl \
        --savant-limit 100 --bfcl-splits simple --bfcl-limit 50 --device cpu
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.schema_call_decoder import SchemaCallDecoder  # noqa: E402
from training.function_planner_data import load_function_rows  # noqa: E402
from training.function_planner_eval import (  # noqa: E402
    aggregate,
    grade_bfcl,
    grade_savant,
    load_bfcl_split,
)


def _specs(functions):
    return {str(f["name"]): (f,) for f in functions if isinstance(f, dict)
            and f.get("name")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get(
        "REBAR_SCHEMA_CALL_CKPT",
        str(ROOT / "models" / "schema_call_decoder" / "schema_call_head.pt")))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--savant-data", nargs="*", default=[])
    ap.add_argument("--savant-limit", type=int, default=100)
    ap.add_argument("--bfcl-dir", default=os.environ.get("BFCL_V3_DIR", ""))
    ap.add_argument("--v4-dir",
                    default=os.environ.get("BFCL_V4_DATA", ""))
    ap.add_argument("--bfcl-splits", nargs="*", default=[])
    ap.add_argument("--bfcl-limit", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    try:
        from training.eval_guard import bfcl_eval_function_names
        exclude = bfcl_eval_function_names()
    except Exception:
        exclude = set()
    decoder = SchemaCallDecoder(ckpt=args.ckpt, device=args.device)
    report = {}

    if args.savant_data:
        rows, stats = load_function_rows(
            args.savant_data, limit=args.savant_limit or None,
            exclude_function_names=exclude)
        graded = []
        for row in rows:
            pred = decoder.generate(
                row["query"], _specs(row["functions"]),
                max_new_tokens=args.max_new_tokens)
            graded.append(grade_savant(pred, row["calls"], row["functions"]))
        report["savant"] = {"metrics": aggregate(graded), "rows": stats}
        print("savant %s" % json.dumps(report["savant"], sort_keys=True),
              flush=True)

    for split in args.bfcl_splits:
        bfcl_dir = args.bfcl_dir if split == "simple" else args.v4_dir
        rows = load_bfcl_split(bfcl_dir, split, limit=args.bfcl_limit)
        graded = []
        for row in rows:
            pred = decoder.generate(
                row["query"], _specs(row["functions"]),
                max_new_tokens=args.max_new_tokens)
            graded.append(grade_bfcl(pred, row["gold"]))
        report[split] = {"metrics": aggregate(graded)}
        print("%s %s" % (split, json.dumps(report[split], sort_keys=True)),
              flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
        print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
