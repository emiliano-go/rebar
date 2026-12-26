#!/usr/bin/env python3
"""Build teacher-forced candidate-pool data for the web selector.

Uses only open HotpotQA questions and teacher chains.  No BFCL rows are
read.  Observations come from the same local search/fetch stack the runtime
uses, and labels are the teacher's resolved intermediate/final answers.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tool_system")]

from organ import web_ircot, web_research  # noqa: E402
from organ.web_cache import WebCache  # noqa: E402
from organ.web_candidate_selector import (  # noqa: E402
    build_candidate_pool,
    feature_vector,
    matches_gold,
)
from organ.web_reasoning import plan_question  # noqa: E402

try:
    import bfcl_v4_official as V4  # noqa: E402
except Exception:
    V4 = None


def load_rows(pattern: str) -> List[Dict[str, Any]]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = data.get("rows") or []
        rows.extend(data)
    rows.sort(key=lambda r: int(r.get("index", 0)))
    return rows


def run_mode(row: Dict[str, Any], mode: str, cache: WebCache,
             qa: web_ircot.ExtractiveQAReader,
             max_pages: int, timeout_s: float) -> List[Dict[str, Any]]:
    subqs = [str(q) for q in (row.get("subquestions") or [])]
    labels = [str(x) for x in (row.get("intermediate") or [])]
    labels.append(str(row.get("final_answer") or ""))
    out: List[Dict[str, Any]] = []
    fetch_fn = None
    if mode == "fetch":
        def fetch_fn(url: str, timeout: float) -> str:
            return cache.fetch(
                url, timeout,
                lambda: web_research._fetch_page_html(url, timeout))
    for hop, subq in enumerate(subqs):
        if not subq:
            continue
        label = labels[hop] if hop < len(labels) else labels[-1]
        plan = plan_question(subq)
        kind = plan.final_kind or "name"
        modifiers = list(plan.modifiers or [])
        query = subq.rstrip("?")
        if mode == "fetch":
            hits = cache.search(
                query, False, timeout_s,
                lambda: V4.local_web_search(
                    query, timeout_s=timeout_s, snippets=False))
        else:
            hits = cache.search(
                query, True, timeout_s,
                lambda: V4.local_web_search(
                    query, timeout_s=timeout_s, snippets=True))
        passages = web_ircot._collect_ircot(
            hits, hop + 1, max_pages, fetch_fn, timeout_s)
        ranked = web_ircot.rank_passages(
            passages, query, kind)[:8]
        got = qa.answer(subq, ranked)
        qa_candidates = list(getattr(qa, "last_candidates", []) or [])
        pool = build_candidate_pool(
            ranked, subq, kind, qa_candidates, modifiers)
        candidates = []
        oracle_candidate = False
        for rec in pool:
            pos = matches_gold(str(rec.get("value") or ""), label)
            oracle_candidate = oracle_candidate or pos
            item = {
                "value": rec.get("value"),
                "kind": sorted(rec.get("kinds") or []),
                "score": rec.get("score"),
                "qa_score": rec.get("qa_score"),
                "label": 1 if pos else 0,
                "features": feature_vector(
                    rec, subq, kind, modifiers),
            }
            candidates.append(item)
        qa_selected = got.get("answer") if got else ""
        qa_correct = bool(got and matches_gold(qa_selected, label))
        out.append({
            "row_id": row.get("id"),
            "index": row.get("index"),
            "original_question": row.get("question"),
            "hop": hop,
            "subquestion": subq,
            "expected_kind": kind,
            "modifiers": modifiers,
            "label": label,
            "mode": mode,
            "n_passages": len(passages),
            "n_ranked": len(ranked),
            "n_candidates": len(candidates),
            "oracle_candidate": oracle_candidate,
            "qa_selected": qa_selected,
            "qa_correct": qa_correct,
            "candidates": candidates,
        })
        print("  hop %d/%d candidates=%d oracle=%s qa=%r"
              % (hop + 1, len(subqs), len(candidates),
                 oracle_candidate, qa_selected[:60]), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--teacher", default="bench/web_rerun/teacher_open_hotpot_*.json")
    ap.add_argument("--out", default="bench/web_rerun/selector_train.jsonl")
    ap.add_argument("--mode", choices=("fetch", "snippet", "both"),
                    default="fetch")
    ap.add_argument("--cache", default="bench/web_cache")
    ap.add_argument("--max-pages", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if V4 is None:
        raise SystemExit("bfcl_v4_official import failed")
    rows = load_rows(args.teacher)
    if args.limit:
        rows = rows[:args.limit]
    cache = WebCache(args.cache)
    qa = web_ircot.get_qa_reader()
    modes = ["fetch", "snippet"] if args.mode == "both" else [args.mode]
    examples: List[Dict[str, Any]] = []
    for row in rows:
        for mode in modes:
            print("row %s mode %s" % (row.get("index"), mode), flush=True)
            examples.extend(run_mode(
                row, mode, cache, qa, args.max_pages, args.timeout))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    n = len(examples)
    with_pos = sum(ex["oracle_candidate"] for ex in examples)
    qa_correct = sum(ex["qa_correct"] for ex in examples)
    print("WROTE %s examples=%d oracle_candidate=%d (%.1f%%) "
          "qa_correct=%d (%.1f%%)"
          % (args.out, n, with_pos, 100.0 * with_pos / max(n, 1),
             qa_correct, 100.0 * qa_correct / max(n, 1)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
