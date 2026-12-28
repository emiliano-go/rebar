"""Calibration rows from real web passages: (question, passages, sentences holding a gold answer).

Read from the saved results of eval/web_find (its own questions, its dev/test split). A sentence
containing the gold answer counts as right, which is generous: some mention it without stating it.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from organ.grounded.quote import spans


def make(results: Path, limit_passages: int = 6):
    out = []
    for line in Path(results).read_text().splitlines():
        row = json.loads(line)
        docs = [p["text"] for p in row.get("top") or []][:limit_passages]
        if not docs:
            continue
        gold = []
        if row["gold"] != ["ABSTAIN"]:
            for s in spans(docs):
                sentence = docs[s.src][s.start:s.start + s.length]
                if any(re.search(g, sentence, re.I) for g in row["gold"]):
                    gold.append(sentence)
        out.append((row["q"], docs, gold))
    return out
