#!/usr/bin/env python3
"""Run the grounded loop graph on representative failures with a step journal."""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from organ.grounded import engine, loop  # noqa: E402

BIBLE = Path("/data/agent-work/bigloop-eval/bible/v9_run/stages.jsonl")
SQUAD_ROWS = Path("/data/agent-work/grounded_training/squad_v2_eval_rows.jsonl")
SQUAD_FEATS = Path("/data/agent-work/grounded_training/squad_v2_eval_features.jsonl")
OUT = Path("/data/agent-work/grounded_training/loop_trace_failures.jsonl")
W = np.array([1.8658933788147796, 0.30540391289676616,
              1.323605568279565, -3.654170593467264, 0.25489430958113535])


def baseline_p(feat):
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(np.dot(W, feat))))))


def pick_bible():
    rows = {r["q"]: r for r in map(json.loads, BIBLE.read_text().splitlines()) if r}
    wanted = [
        ("declined_gold", "What river did Naaman wash in?"),
        ("declined_gold", "Who survived the fiery furnace?"),
        ("wrong_gold", "Who was the wife of Abraham?"),
        ("wrong_gold", "Who killed Goliath?"),
        ("declined_gold", "What is the meaning of grace?"),
    ]
    out = []
    for tag, q in wanted:
        if q in rows:
            out.append((tag, q, [(p, "bible.md") for p in rows[q].get("passages") or []]))
    return out


def pick_squad():
    feats = collections.defaultdict(list)
    for line in SQUAD_FEATS.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            feats[r["row_id"]].append(r)
    rows = {r["row_id"]: r for r in map(json.loads, SQUAD_ROWS.read_text().splitlines()) if r}
    ans_decl = None
    unans_wrong = None
    for rid, items in feats.items():
        top = max(items, key=lambda it: baseline_p(it["features"]))
        p = baseline_p(top["features"])
        if any(it["label"] == 1 for it in items) and p < 0.51 and ans_decl is None:
            ans_decl = rid
        if not any(it["label"] == 1 for it in items) and p >= 0.51 and unans_wrong is None:
            unans_wrong = rid
    out = []
    for tag, rid in (("squad_answerable_declined", ans_decl),
                     ("squad_unanswerable_wrong", unans_wrong)):
        if rid and rid in rows:
            q = rows[rid]["question"]
            out.append((tag, q, [(rows[rid]["context"], "context.md")]))
    return out


def main():
    cases = pick_bible() + pick_squad()
    models = engine._models()
    steps = []

    def log(rec):
        steps.append(rec)
        with OUT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    OUT.write_text("", encoding="utf-8")
    summaries = []
    for tag, q, passages in cases:
        def retrieve(_query, passages=passages):
            return passages
        res = loop.run(q, retrieve, models, log=log)
        moves = [(m.kind, m.outcome, m.reason) for m in res.state.moves]
        summaries.append({"case": tag, "q": q, "status": res.status,
                          "moves": moves, "search_count": res.state.searches})
        print(json.dumps(summaries[-1], ensure_ascii=False), flush=True)
    print("saved", OUT, "steps", len(steps))


if __name__ == "__main__":
    main()
