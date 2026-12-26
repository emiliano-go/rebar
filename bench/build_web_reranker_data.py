#!/usr/bin/env python3
"""Build open-web (subquestion, passage) pairs for a passage reranker.

Only open HotpotQA teacher chains are read.  No BFCL data is used.  For each
teacher hop we collect the normal runtime passages, label passages that contain
the teacher's resolved answer, and keep hard negatives from the current ranker
plus a few random negatives.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tool_system")]

from organ import web_ircot, web_research  # noqa: E402
from organ.web_cache import WebCache  # noqa: E402
from organ.web_candidate_selector import matches_gold  # noqa: E402
from organ.web_reasoning import plan_question  # noqa: E402

try:
    import bfcl_v4_official as V4  # noqa: E402
except Exception:
    V4 = None


def load_rows(pattern: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = data.get("rows") or []
        rows.extend(data)
    rows.sort(key=lambda r: (str(r.get("id", "")), int(r.get("index", 0))))
    return rows


def _ranked_unique(ranked, limit: int):
    out, seen = [], set()
    for p in ranked:
        key = (getattr(p, "url", ""), getattr(p, "text", ""))
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
        if len(out) >= limit:
            break
    return out


def run_hop(row: Dict[str, Any], hop: int, subq: str, label: str,
            cache: WebCache, max_pages: int, timeout_s: float,
            rng: random.Random) -> List[Dict[str, Any]]:
    if not subq or not label:
        return []
    plan = plan_question(subq)
    kind = plan.final_kind or "name"
    query = subq.rstrip("?")
    hits = cache.search(
        query, False, timeout_s,
        lambda: V4.local_web_search(
            query, timeout_s=timeout_s, snippets=False))
    def fetch_fn(url: str, timeout: float) -> str:
        return cache.fetch(
            url, timeout,
            lambda: web_research._fetch_page_html(url, timeout))
    passages = web_ircot._collect_ircot(
        hits, hop + 1, max_pages, fetch_fn, timeout_s)
    if not passages:
        return []
    ranked = web_ircot.rank_passages(passages, query, kind)
    pos = [p for p in passages if matches_gold(p.text, label)]
    # Prefer high-ranked positives; keep at most two.
    ranked_pos = [p for p in ranked if matches_gold(p.text, label)]
    positives = _ranked_unique(ranked_pos + pos, 2)
    negatives = _ranked_unique(
        [p for p in ranked if not matches_gold(p.text, label)], 4)
    # Hard negatives from all passages (not just the current top 8).
    extra = [p for p in passages
             if not matches_gold(p.text, label)
             and (getattr(p, "url", ""), getattr(p, "text", "")) not in {
                 (q.url, q.text) for q in negatives}]
    rng.shuffle(extra)
    negatives = _ranked_unique(negatives + extra, 6)
    out: List[Dict[str, Any]] = []
    for p, is_pos in [(p, True) for p in positives] + [
            (p, False) for p in negatives]:
        out.append({
            "row_id": row.get("id"),
            "index": row.get("index"),
            "hop": hop,
            "query": subq,
            "label": label,
            "passage": getattr(p, "text", "")[:1200],
            "url": getattr(p, "url", ""),
            "title": getattr(p, "title", ""),
            "rank": int(getattr(p, "rank", 0)),
            "score": float(getattr(p, "score", 0.0)),
            "is_positive": 1 if is_pos else 0,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--teacher",
        default="bench/web_rerun/teacher_open_dev_*.json")
    ap.add_argument("--extra-teacher",
                    default="bench/web_rerun/teacher_open_dev2_*.json")
    ap.add_argument("--out", default="bench/web_rerun/reranker_train_open.jsonl")
    ap.add_argument("--cache", default="bench/web_cache_open")
    ap.add_argument("--max-pages", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if V4 is None:
        raise SystemExit("bfcl_v4_official import failed")
    rows = load_rows(args.teacher) + load_rows(args.extra_teacher)
    if args.limit:
        rows = rows[:args.limit]
    cache = WebCache(args.cache)
    rng = random.Random(args.seed)
    examples: List[Dict[str, Any]] = []
    for row in rows:
        subqs = [str(q) for q in (row.get("subquestions") or [])]
        labels = [str(x) for x in (row.get("intermediate") or [])]
        labels.append(str(row.get("final_answer") or ""))
        print("row %s hops=%d" % (row.get("index"), len(subqs)), flush=True)
        for hop, subq in enumerate(subqs):
            if not subq:
                continue
            label = labels[hop] if hop < len(labels) else labels[-1]
            examples.extend(run_hop(
                row, hop, subq, label, cache, args.max_pages,
                args.timeout, rng))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    pos = sum(ex["is_positive"] for ex in examples)
    print("WROTE %s pairs=%d positive=%d (%.1f%%)"
          % (args.out, len(examples), pos,
             100.0 * pos / max(1, len(examples))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
