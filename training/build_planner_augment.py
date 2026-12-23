"""Build augmented planner training files from clean Savant/open rows.

    .venv-cuda/bin/python training/build_planner_augment.py \
        --data /data/agent-work/tmp/savant_fc_10k/*.jsonl \
        --out-dir /data/agent-work/tmp/planner_aug

The output jsonl files keep the planner row shape, so the trainer consumes
them with --data.  BFCL rows are excluded by function identity through
training.eval_guard, exactly like the unaugmented pipeline.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.function_planner_augment import (  # noqa: E402
    build_augmented,
    write_families,
)
from training.function_planner_data import load_function_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out-dir", default="/data/agent-work/tmp/planner_aug")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--binding-per-row", type=int, default=3)
    ap.add_argument("--selection-per-row", type=int, default=2)
    ap.add_argument("--multicall", type=int, default=5000)
    ap.add_argument("--no-call", type=int, default=5000)
    ap.add_argument("--max-tools", type=int, default=8)
    ap.add_argument("--max-per-file", type=int, default=0)
    args = ap.parse_args()

    paths = [Path(p) for p in args.data]
    bind_dir = Path("/data/agent-work/tmp/savant_fc_bind")
    if bind_dir.is_dir():
        paths.extend(Path(p) for p in sorted(glob.glob(str(bind_dir / "*.jsonl"))))
    try:
        from training.eval_guard import bfcl_eval_function_names
        exclude = bfcl_eval_function_names()
    except Exception as exc:
        print("eval_guard unavailable (%s); refusing to augment" % exc)
        raise SystemExit(2)
    rows, stats = load_function_rows(paths, limit=args.limit or None,
                                     exclude_function_names=exclude)
    print("clean rows %s" % stats, flush=True)

    rng = random.Random(args.seed)
    families = build_augmented(
        rows, rng, binding_per_row=args.binding_per_row,
        selection_per_row=args.selection_per_row,
        multicall=args.multicall, no_call=args.no_call,
        max_tools=args.max_tools)
    counts = write_families(families, args.out_dir,
                            max_per_file=args.max_per_file)
    payload = {"input_rows": len(rows), "counts": counts,
               "args": vars(args)}
    with open(Path(args.out_dir) / "stats.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
