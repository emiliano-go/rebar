#!/usr/bin/env python3
"""Build (query, child, label) pairs for the decision-1 chunk ranker.

Open data only (MuSiQue); no BFCL content.  For every decomposition step:

- query  = the substituted natural sub-question (same conversion as the
  rewriter data builder)
- positive child = the supporting-paragraph sentence containing the step
  answer
- hard negatives  = other sentences from the SAME paragraph plus one
  sentence from a distractor paragraph of the same question

Children are built exactly like the runtime chunk store: readable
sentences with citation marks stripped, so the ranker sees the text
distribution it will score at inference time.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import os
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]

from build_query_rewriter_data import hop_query  # noqa: E402
from organ.web_reasoning import (  # noqa: E402
    _CITATION_MARK_RE,
    _readable_sentence,
    norm_space,
    sentences,
)


def para_children(paragraph_text: str) -> List[str]:
    out = []
    for sent in sentences(norm_space(paragraph_text)):
        sent = norm_space(_CITATION_MARK_RE.sub("", sent))
        if _readable_sentence(sent):
            out.append(sent)
    return out


def build_pairs(row: Dict[str, Any], rng: random.Random,
                n_same: int = 2) -> List[Dict[str, Any]]:
    dec = row.get("question_decomposition") or []
    answers = [str((h.get("answer") or "")).strip() for h in dec]
    if len(dec) < 2 or not all(answers):
        return []
    paragraphs = row.get("paragraphs") or []
    if isinstance(paragraphs, str):
        try:
            paragraphs = json.loads(paragraphs)
        except Exception:
            paragraphs = []
    if not isinstance(paragraphs, list) or not paragraphs:
        return []
    pairs: List[Dict[str, Any]] = []
    for i, step in enumerate(dec):
        query = hop_query(step, i, answers[:i])
        if not query:
            continue
        answer = answers[i]
        try:
            idx = int(step.get("paragraph_support_idx"))
        except (TypeError, ValueError):
            continue
        if not (0 <= idx < len(paragraphs)):
            continue
        support = para_children(
            str(paragraphs[idx].get("paragraph_text") or ""))
        if not support:
            continue
        low = answer.lower()
        positives = [c for c in support if low and low in c.lower()]
        if not positives:
            continue
        positive = positives[0]
        negatives = [c for c in support if c != positive]
        rng.shuffle(negatives)
        chosen = negatives[:n_same]
        if len(paragraphs) > 1:
            others = [p for j, p in enumerate(paragraphs) if j != idx]
            other = others[rng.randrange(len(others))]
            other_children = para_children(
                str(other.get("paragraph_text") or ""))
            if other_children:
                chosen.append(
                    other_children[rng.randrange(len(other_children))])
        if not chosen:
            continue
        chain_id = str(row.get("id") or "")
        pairs.append({
            "row_id": "%s:%d" % (chain_id, i),
            "query": query,
            "passage": positive,
            "is_positive": 1,
        })
        for child in chosen:
            pairs.append({
                "row_id": "%s:%d" % (chain_id, i),
                "query": query,
                "passage": child,
                "is_positive": 0,
            })
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/open_musique/chains_all.jsonl")
    ap.add_argument("--out",
                    default="data/open_plan/chunk_ranker_train.jsonl")
    ap.add_argument("--max-pairs", type=int, default=60000)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    args = ap.parse_args()
    rng = random.Random(41)
    rows = []
    with open(args.data) as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    rng.shuffle(rows)
    per_chain: List[List[Dict[str, Any]]] = []
    total = 0
    for row in rows:
        if not row.get("answerable"):
            continue
        chain_pairs = build_pairs(row, rng)
        if chain_pairs:
            per_chain.append(chain_pairs)
            total += len(chain_pairs)
            if total >= args.max_pairs:
                break
    n_val = max(1, int(len(per_chain) * args.val_fraction))
    val_rows = [p for chain in per_chain[:n_val] for p in chain]
    train_rows = [p for chain in per_chain[n_val:] for p in chain]
    with open(args.out, "w") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out.replace(".jsonl", "_val.jsonl"), "w") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pos = sum(int(r["is_positive"]) for r in train_rows)
    print("WROTE %s pairs=%d train=%d val=%d pos_train=%d" % (
        args.out, total, len(train_rows), len(val_rows), pos))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
