"""Evaluate the production passage-answerability selection on open and SQuAD rows.

Open holdout is the promotion metric. SQuAD is read-only diagnostics and is
never used to choose the model or threshold.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

from organ.grounded import choose
from organ.grounded.policy import load_policy

HARD = Path("/data/agent-work/grounded_training/hard_chooser_features.jsonl")
SQUAD = Path("/data/agent-work/grounded_training/squad_v2_eval_features.jsonl")
OUT = Path("/data/agent-work/grounded_training/passage_answerability_eval.json")


def load_groups(path: Path):
    groups = collections.defaultdict(list)
    for line in path.open(encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            groups[(row.get("split", "squad"), row["row_id"])].append(row)
    return groups


def evaluate(groups, stored):
    stats = collections.Counter()
    by_kind = collections.defaultdict(collections.Counter)
    decisions = collections.Counter()
    for (_split, _row_id), items in groups.items():
        question = items[0]["question"]
        sentences = [item["sentence"] for item in items]
        rows = [item["features"] for item in items]
        verifier_map = {
            sentence: float(row[4]) * 4.0
            for sentence, row in zip(sentences, rows)
        }
        selected, info = choose.select_from_features(
            question, sentences, rows, stored,
            verifier=lambda q, ss: [verifier_map.get(s, 0.0) for s in ss])
        decisions[info.get("decision", "?")] += 1
        good = any(items[i]["label"] for i in selected)
        kind = items[0].get("row_kind") or (
            "answerable" if any(item["label"] for item in items)
            else "unanswerable")
        outcome = ("right" if good else "wrong") if selected else "declined"
        stats[outcome] += 1
        by_kind[kind][outcome] += 1
    return stats, by_kind, decisions


def main():
    stored = load_policy()
    hard = load_groups(HARD)
    holdout = {key: value for key, value in hard.items() if key[0] == "holdout"}
    open_stats, open_kind, open_dec = evaluate(holdout, stored)
    squad = load_groups(SQUAD)
    squad_stats, squad_kind, squad_dec = evaluate(squad, stored)
    result = {
        "open_holdout": {
            "overall": dict(open_stats),
            "by_kind": {k: dict(v) for k, v in open_kind.items()},
            "decisions": dict(open_dec),
        },
        "squad_eval_read_only": {
            "overall": dict(squad_stats),
            "by_kind": {k: dict(v) for k, v in squad_kind.items()},
            "decisions": dict(squad_dec),
        },
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
