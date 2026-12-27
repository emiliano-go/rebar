#!/usr/bin/env python3
"""Convert open SQuAD v2 into paragraph-context extractive reader rows.

Output matches training/train_web_extractor.py input:
  {"question", "context", "answers": [{"text","start","end"}]}
Unanswerable questions keep an empty answers list so the reader learns to
abstain on paragraphs that do not contain the answer.  Open data only.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def convert(path: str, limit: int, seed: int, positive_ratio: float):
    with open(path) as f:
        data = json.load(f)
    rows: List[Dict[str, Any]] = []
    for article in data.get("data") or []:
        for para in article.get("paragraphs") or []:
            context = str(para.get("context") or "")
            for qa in para.get("qas") or []:
                answers = []
                for ans in qa.get("answers") or []:
                    text = str(ans.get("text") or "")
                    start = int(ans.get("answer_start", -1))
                    if start >= 0 and text and context[start:start + len(text)] == text:
                        answers.append({"text": text, "start": start,
                                        "end": start + len(text)})
                if qa.get("is_impossible") or not answers:
                    answers = []
                rows.append({
                    "question": str(qa.get("question") or ""),
                    "context": context,
                    "answers": answers,
                    "id": str(qa.get("id") or ""),
                })
    rng = random.Random(seed)
    rng.shuffle(rows)
    if limit and len(rows) > limit:
        # Keep the requested positive/unanswerable balance.
        pos = [r for r in rows if r["answers"]]
        neg = [r for r in rows if not r["answers"]]
        n_pos = min(len(pos), int(limit * positive_ratio))
        n_neg = min(len(neg), limit - n_pos)
        rows = pos[:n_pos] + neg[:n_neg]
        rng.shuffle(rows)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train",
                    default=os.path.join(ROOT,
                                         "data/open_squad/train-v2.0.json"))
    ap.add_argument("--val",
                    default=os.path.join(ROOT, "data/open_squad/dev-v2.0.json"))
    ap.add_argument(
        "--train-out",
        default=os.path.join(ROOT,
                             "data/open_plan/reader_para_train.jsonl"))
    ap.add_argument(
        "--val-out",
        default=os.path.join(ROOT, "data/open_plan/reader_para_val.jsonl"))
    ap.add_argument("--train-limit", type=int, default=30000)
    ap.add_argument("--val-limit", type=int, default=5000)
    ap.add_argument("--positive-ratio", type=float, default=0.65)
    ap.add_argument("--seed", type=int, default=47)
    args = ap.parse_args()
    train = convert(args.train, args.train_limit, args.seed,
                    args.positive_ratio)
    val = convert(args.val, args.val_limit, args.seed + 1,
                  args.positive_ratio)
    for path, rows in ((args.train_out, train), (args.val_out, val)):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        pos = sum(bool(r["answers"]) for r in rows)
        print("WROTE %s rows=%d answerable=%d unanswerable=%d"
              % (path, len(rows), pos, len(rows) - pos))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
