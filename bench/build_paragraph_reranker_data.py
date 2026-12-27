#!/usr/bin/env python3
"""Build HotpotQA distractor-setting paragraph pairs for a paragraph reranker.

Open data only: data/open_hotpotqa/reader_train.jsonl (HotpotQA distractor
setting, 2 gold + 8 distractor paragraphs per question).  Each example yields
10 (query, paragraph) pairs; the paragraphs whose title is in supporting_facts
are positives.  No BFCL row is read or written.

Output rows:
  {"row_id", "query", "title", "passage", "is_positive"}
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def paragraph_text(title: str, sentences: List[str]) -> str:
    return (str(title or "").strip() + ". "
            + " ".join(str(s) for s in (sentences or [])).strip()).strip()


def build(rows: List[Dict[str, Any]], max_chars: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for ex in rows:
        row_id = str(ex.get("id") or ex.get("_id") or "")
        query = str(ex.get("question") or "").strip()
        context = ex.get("context") or {}
        titles = list(context.get("title") or [])
        sentences = list(context.get("sentences") or [])
        support = ex.get("supporting_facts") or {}
        gold_titles = set(str(t) for t in (support.get("title") or []))
        if not row_id or not query or len(titles) != len(sentences):
            continue
        for title, sents in zip(titles, sentences):
            text = paragraph_text(title, sents)
            if max_chars:
                text = text[:max_chars]
            out.append({
                "row_id": row_id,
                "query": query,
                "title": str(title),
                "passage": text,
                "is_positive": 1 if str(title) in gold_titles else 0,
            })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data",
        default=os.path.join(ROOT, "data/open_hotpotqa/reader_train.jsonl"))
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT,
                             "bench/web_rerun/paragraph_reranker_train.jsonl"))
    ap.add_argument("--max-chars", type=int, default=1400)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rows: List[Dict[str, Any]] = []
    with open(args.data) as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if args.limit and len(rows) >= args.limit:
                break
    pairs = build(rows, args.max_chars)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for r in pairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pos = sum(r["is_positive"] for r in pairs)
    print("WROTE %s examples=%d pairs=%d positives=%d (%.1f%%)"
          % (args.out, len(rows), len(pairs), pos,
             100.0 * pos / max(1, len(pairs))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
