"""Compare saved grounded-QA stage snapshots by question and report transitions."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

V12 = Path("/data/agent-work/bigloop-eval/bible/v12_v3_run/stages.jsonl")
V13 = Path("/data/agent-work/bigloop-eval/bible/v13_answerability_run/stages.jsonl")
OUT = Path("/data/agent-work/grounded_training/v13_vs_v12_transitions.json")


def load(path: Path):
    rows = {}
    for line in path.open(encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            rows[row["q"]] = row
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", type=Path, default=V12)
    parser.add_argument("--after", type=Path, default=V13)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    before = load(args.before)
    after = load(args.after)
    transitions = collections.Counter()
    by_category = collections.defaultdict(collections.Counter)
    rows = []
    for question, old in before.items():
        new = after.get(question)
        if new is None:
            continue
        transition = f"{old['verdict']}->{new['verdict']}"
        transitions[transition] += 1
        by_category[old.get("cat", "")][transition] += 1
        rows.append({
            "q": question, "cat": old.get("cat"),
            "before": old["verdict"], "after": new["verdict"],
            "before_value": old.get("value", ""), "after_value": new.get("value", ""),
        })
    summary = {
        "before": dict(collections.Counter(row["verdict"] for row in before.values())),
        "after": dict(collections.Counter(row["verdict"] for row in after.values())),
        "transitions": dict(transitions),
        "by_category": {key: dict(value) for key, value in by_category.items()},
        "rows": rows,
    }
    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("before", "after", "transitions")},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
