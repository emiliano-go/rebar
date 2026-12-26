#!/usr/bin/env python3
"""Diagnose BFCL v4 web failures: retrieval miss vs answer-selection miss.

Runs the same reader as ``bfcl_v4_official.run_web_search`` but records the
passages and candidate lists the reader saw.  For every row it reports whether
the gold answer was present in a passage, reached the candidate list, or was
only lost at final selection.

Usage::

    PYTHONPATH=tool_system:. BFCL_OFFICIAL_DATA=... \
      .venv/bin/python bench/web_failure_diag.py --limit 5 --out diag.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tool_system"))

import bfcl_v4_official as V4  # noqa: E402
from organ import web_reasoning, web_research  # noqa: E402

V3 = V4.V3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", choices=V4.WEB_SEARCH,
                    default="web_search_base")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--ids", default="",
                    help="comma-separated row ids; overrides start/limit")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    directory = V4.data_dir()
    all_entries = V4.load_instances(V4.dataset_path(args.category, directory))
    all_possible = V4.load_possible_list(args.category, directory)
    if args.ids:
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        indices = [i for i, e in enumerate(all_entries) if e["id"] in wanted]
    else:
        indices = list(range(args.start, args.start + args.limit))
    entries = [all_entries[i] for i in indices]
    possible = [all_possible[i] for i in indices]
    checker = V4._official_agentic_checker()
    snippet_mode = args.category == "web_search_base"

    seen_passages = []
    seen_candidates = []
    original_collect = web_reasoning._collect
    original_candidates = web_reasoning.candidates_for

    def collect(hits, hop, max_pages, fetch_fn, timeout_s):
        out = original_collect(hits, hop, max_pages, fetch_fn, timeout_s)
        seen_passages.extend(out)
        return out

    def candidates_for(*a, **kw):
        out = original_candidates(*a, **kw)
        seen_candidates.append({
            "kind": kw.get("kind", a[1] if len(a) > 1 else ""),
            "target_hop": kw.get("target_hop"),
            "values": [c.value for c in out[:20]],
        })
        return out

    web_reasoning._collect = collect
    web_reasoning.candidates_for = candidates_for
    rows = []
    try:
        for idx, entry in enumerate(entries):
            seen_passages.clear()
            seen_candidates.clear()
            query = V3.user_text(entry)
            started = __import__("time").time()
            result = web_reasoning.run_web_reasoning(
                query,
                search_fn=lambda q, t: V4.local_web_search(
                    q, timeout_s=t, snippets=snippet_mode),
                fetch_fn=None if snippet_mode else web_research._fetch_page_html,
                max_pages=int(os.environ.get("BFCL_WEB_MAX_PAGES", "4")),
                timeout_s=float(os.environ.get("BFCL_WEB_TIMEOUT", "8")),
                max_hops=int(os.environ.get("BFCL_WEB_MAX_HOPS", "3")),
            )
            gold = possible[idx] if idx < len(possible) else []
            passages = list(seen_passages)
            candidates = list(seen_candidates)
            value = result.get("value") or ""
            final_answer = result.get("answer") or ""
            gold_in_passage = any(
                checker(p.text, gold).get("valid") for p in passages)
            gold_in_evidence = any(
                checker(e.get("text", ""), gold).get("valid")
                for e in result.get("evidence") or [])
            gold_in_candidates = any(
                checker(v, gold).get("valid")
                for c in candidates for v in c["values"])
            rows.append({
                "id": entry["id"],
                "gold": gold,
                "valid": bool(checker(value, gold).get("valid")),
                "primary_valid": bool(checker(final_answer, gold).get("valid"))
                if final_answer else False,
                "answer": final_answer,
                "selected": final_answer,
                "status": result.get("status"),
                "reason": result.get("reason"),
                "confidence": result.get("confidence"),
                "gold_in_passage": gold_in_passage,
                "gold_in_evidence": gold_in_evidence,
                "gold_in_candidates": gold_in_candidates,
                "passage_count": len(passages),
                "candidate_count": len(candidates),
                "candidates": candidates,
                "hops": result.get("hops") or [],
                "sources": result.get("sources") or [],
                "latency_s": round(__import__("time").time() - started, 2),
            })
            print("  %s gold_in_passage=%s gold_in_candidates=%s valid=%s"
                  % (entry["id"], gold_in_passage, gold_in_candidates,
                     rows[-1]["valid"]), flush=True)
    finally:
        web_reasoning._collect = original_collect
        web_reasoning.candidates_for = original_candidates

    counts = {
        "rows": len(rows),
        "valid": sum(r["valid"] for r in rows),
        "gold_in_passage": sum(r["gold_in_passage"] for r in rows),
        "gold_in_candidates": sum(r["gold_in_candidates"] for r in rows),
        "gold_in_evidence": sum(r["gold_in_evidence"] for r in rows),
        "retrieval_miss": [
            r["id"] for r in rows if not r["gold_in_passage"]],
        "selection_miss": [
            r["id"] for r in rows
            if r["gold_in_passage"] and not r["valid"]],
    }
    payload = {"category": args.category, "counts": counts, "rows": rows}
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print("WROTE", args.out)
    else:
        print(text)
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
