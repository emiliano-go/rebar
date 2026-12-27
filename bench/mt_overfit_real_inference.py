"""Exactness of the overfit gate through the production FunctionPlanner.

This deliberately goes through FunctionPlanner.generate() (checkpoint load,
encoder_state restore, candidate encoding, count-aware decode) instead of the
in-memory training evaluate() loop.  Usage:

    PYTHONPATH=. .venv/bin/python bench/mt_overfit_real_inference.py \
        --data /data/agent-work/open_mt/overfit_200_reachable.jsonl \
        --ckpt /data/agent-work/tmp/overfit200_list.pt --limit 200
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.function_planner import FunctionPlanner, calls_equal


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=2048)
    a = ap.parse_args()

    rows = [json.loads(line) for line in open(a.data)]
    if a.limit:
        rows = rows[:a.limit]
    planner = FunctionPlanner(ckpt=a.ckpt, max_length=a.max_len)
    exact = 0
    shown = 0
    for i, row in enumerate(rows):
        pred = planner.generate(row["query"], row["functions"])
        gold = row.get("calls") or []
        if calls_equal(pred, gold):
            exact += 1
        elif shown < 5:
            shown += 1
            print("MISS", i, "gold", gold, "pred", pred)
    print(json.dumps({"n": len(rows), "exact": exact,
                      "exact_rate": exact / max(1, len(rows))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
