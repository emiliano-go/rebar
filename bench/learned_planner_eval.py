#!/usr/bin/env python3
"""Evaluate the open-trained T5 next-subquestion planner on BFCL web rows.

This is an evaluation harness only: BFCL rows are never written to training
data.  It reports both the last-hop answer and a QA answer to the original
question over all collected evidence.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tool_system")]

from organ import web_ircot, web_research  # noqa: E402
from organ.web_cache import WebCache  # noqa: E402
from organ.web_learned_planner import next_subquestion  # noqa: E402
from organ.web_reasoning import plan_question  # noqa: E402

import bfcl_v4_official as V4  # noqa: E402


def preserve_case(answer: str, got: Dict[str, Any]) -> str:
    if not answer:
        return ""
    passage = got.get("passage")
    text = getattr(passage, "text", "") if passage is not None else ""
    match = re.search(re.escape(str(answer)), text, re.I)
    return match.group(0) if match else str(answer)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=20)
    ap.add_argument("--end", type=int, default=40)
    ap.add_argument("--cache", default="bench/web_cache_full")
    ap.add_argument("--max-hops", type=int, default=4)
    ap.add_argument("--max-pages", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--out", default="bench/web_rerun/learned_planner_20_40.json")
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(
        "/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data/"
        "BFCL_v4_web_search.json")]
    golds = {}
    for line in open(
            "/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data/"
            "possible_answer/BFCL_v4_web_search.json"):
        r = json.loads(line)
        golds[r["id"]] = r["ground_truth"]
    cache = WebCache(args.cache)
    qa = web_ircot.get_qa_reader()
    V4.V3._prepare_bfcl()
    V4.install_v4_checker_shims()
    V4.V3._setup_work()
    checker = V4._official_agentic_checker()
    out_rows = []
    for i in range(args.start, args.end):
        row = rows[i]
        question = row["question"][0][0]["content"]
        def search(q, t):
            return cache.search(
                q, False, t,
                lambda: V4.local_web_search(q, timeout_s=t, snippets=False))
        def fetch(url, t):
            return cache.fetch(
                url, t,
                lambda: web_research._fetch_page_html(url, t))
        prev: List[str] = []
        all_passages = []
        hop_info = []
        for hop in range(1, args.max_hops + 1):
            subq = next_subquestion(question, prev)
            if not subq or subq.lower() in {p.lower() for p in prev}:
                break
            if subq.strip().upper() == "<DONE>":
                break
            if not subq.rstrip().endswith("?"):
                break
            hits = search(subq, args.timeout)
            passages = web_ircot._collect_ircot(
                hits, hop, args.max_pages, fetch, args.timeout)
            kind = plan_question(subq).final_kind or "name"
            ranked = web_ircot.rank_passages(passages, subq, kind)
            got = qa.answer(subq, ranked)
            if got is None:
                aux = web_ircot._collect_aux(
                    hits, hop, args.max_pages, fetch, args.timeout)
                if aux:
                    got = qa.answer(subq, web_ircot.rank_passages(
                        aux, subq, kind))
                    if got is not None:
                        passages = list(passages) + list(aux)
            ans = preserve_case(
                str((got or {}).get("answer") or ""), got or {})
            hop_info.append({
                "hop": hop,
                "subquestion": subq,
                "answer": ans,
            })
            if not ans:
                break
            prev.append(ans)
            all_passages.extend(passages)
        last_answer = prev[-1] if prev else ""
        original_answer = ""
        if all_passages:
            kind0 = plan_question(question).final_kind or "name"
            ranked0 = web_ircot.rank_passages(
                all_passages, question, kind0)
            got0 = qa.answer(question, ranked0)
            original_answer = preserve_case(
                str((got0 or {}).get("answer") or ""), got0 or {})
        gold = golds[row["id"]]
        last_ok = bool(last_answer) and bool(
            checker(last_answer, gold).get("valid"))
        orig_ok = bool(original_answer) and bool(
            checker(original_answer, gold).get("valid"))
        out_rows.append({
            "id": row["id"],
            "question": question,
            "gold": gold,
            "hops": hop_info,
            "last_answer": last_answer,
            "original_answer": original_answer,
            "last_valid": last_ok,
            "original_valid": orig_ok,
        })
        print("%s hops=%d last=%r(%s) orig=%r(%s)" % (
            row["id"], len(hop_info), last_answer, last_ok,
            original_answer, orig_ok), flush=True)
    summary = {
        "n": len(out_rows),
        "last_primary": 100.0 * sum(r["last_valid"] for r in out_rows)
        / max(1, len(out_rows)),
        "original_primary": 100.0 * sum(r["original_valid"] for r in out_rows)
        / max(1, len(out_rows)),
        "rows": out_rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("WROTE %s n=%d last=%.1f original=%.1f" % (
        args.out, summary["n"], summary["last_primary"],
        summary["original_primary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
