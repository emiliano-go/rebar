#!/usr/bin/env python3
"""Looped query-rewriter evaluation on BFCL web rows (eval-only, no training).

Loop per row:
  1. Attempt the ORIGINAL question over the accumulated pool
     (reader-confidence stop gate).  Stop on a confident span.
  2. Otherwise ask the learned rewriter for the next query; stop on
     repetition or empty output.
  3. Search, collect chunk-store children, rank, read; append the resolved
     answer and one evidence sentence to the state.

Reports per row: hops, queries, resolved, final answer, pool-recall
(passage_any) and primary validity via the official checker.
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
from organ.web_reasoning import plan_question  # noqa: E402
from organ.web_query_rewriter import next_query  # noqa: E402

import bfcl_v4_official as V4  # noqa: E402


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def preserve_case(answer: str, got: Dict[str, Any]) -> str:
    if not answer:
        return ""
    passage = got.get("passage")
    text = getattr(passage, "text", "") if passage is not None else ""
    match = re.search(re.escape(str(answer)), text, re.I)
    return match.group(0) if match else str(answer)


def passage_any_hit(pool, golds: List[str]) -> bool:
    texts = [_norm(getattr(p, "text", "")) for p in pool]
    for gold in golds:
        g = _norm(gold)
        if g and any(g in t for t in texts):
            return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=20)
    ap.add_argument("--end", type=int, default=40)
    ap.add_argument("--cache", default="bench/web_cache_p2_dev")
    ap.add_argument("--max-hops", type=int, default=4)
    ap.add_argument("--max-pages", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--stop-min-score", type=float,
                    default=float(os.environ.get(
                        "REBAR_WEB_STOP_MIN_SCORE", "4.0")))
    ap.add_argument("--out", default="bench/web_rerun/rewriter_loop_20_40.json")
    ap.add_argument("--context-retry", type=int, default=1,
                    help="on an empty reader answer retry once with the "
                         "accumulated pool before dropping the hop")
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

    def search(q, t):
        return cache.search(
            q, False, t,
            lambda: V4.local_web_search(q, timeout_s=t, snippets=False))

    def fetch(url, t):
        return cache.fetch(
            url, t,
            lambda: web_research._fetch_page_html(url, t))

    out_rows = []
    for i in range(args.start, args.end):
        row = rows[i]
        question = row["question"][0][0]["content"]
        gold = golds[row["id"]]
        queries: List[str] = []
        resolved: List[str] = []
        evidence: List[str] = []
        pool: List[Any] = []
        answer = ""
        answer_src = ""
        hop_log = []
        for hop in range(1, args.max_hops + 1):
            # 1. Reader-confidence stop gate on the ORIGINAL question.
            if pool:
                kind0 = plan_question(question).final_kind or "name"
                ranked0 = web_ircot.rank_passages(pool, question, kind0)
                got0 = qa.answer(question, ranked0)
                if got0 is not None and got0["score"] >= args.stop_min_score:
                    answer = preserve_case(str(got0["answer"]), got0)
                    answer_src = "stop_gate"
                    break
            # 2. Next query from the learned rewriter.
            query = next_query(
                question, queries, resolved, evidence, hop=hop)
            query = re.sub(r"\s+", " ", str(query or "")).strip()
            # Accept any substantive query: the rewriter often drops the
            # trailing "?" and search engines do not need one; a word-count
            # guard catches the empty/garbage case.
            words = query.split()
            if (len(words) < 3 or len(query) > 160
                    or query.lower() in {q.lower() for q in queries}):
                break
            queries.append(query)
            # 3. Search, collect, read.
            hits = search(query, args.timeout)
            passages = web_ircot.collect_pages_reranked(
                query, hits, hop, args.max_pages, fetch, args.timeout)
            pool = list(pool) + list(passages)
            kind = plan_question(query).final_kind or "name"
            ranked = web_ircot.rank_passages(passages, query, kind)
            got = qa.answer(query, ranked)
            if got is None:
                aux = web_ircot._collect_aux(
                    hits, hop, args.max_pages, fetch, args.timeout)
                if aux:
                    pool = list(pool) + list(aux)
                    got = qa.answer(
                        query, web_ircot.rank_passages(aux, query, kind))
            ans = preserve_case(str((got or {}).get("answer") or ""),
                                got or {})
            hop_log.append({
                "hop": hop,
                "query": query,
                "answer": ans,
            })
            if not ans and args.context_retry:
                # Context retry (not a query retry): read the accumulated
                # pool (previous hops + this hop) once before giving up.
                try:
                    ranked_pool = web_ircot.rank_passages(pool, query, kind)
                    got_retry = qa.answer(query, ranked_pool)
                except Exception:
                    got_retry = None
                ans_retry = preserve_case(
                    str((got_retry or {}).get("answer") or ""),
                    got_retry or {})
                if ans_retry:
                    ans = ans_retry
                    hop_log[-1]["answer"] = ans
                    hop_log[-1]["retry"] = "context_pool"
            if not ans:
                break
            resolved.append(ans)
            passage = (got or {}).get("passage")
            if passage is not None:
                evidence.append(str(
                    getattr(passage, "text", "") or "")[:240])
        # Final attempt over the accumulated pool.
        if not answer and pool:
            kind0 = plan_question(question).final_kind or "name"
            ranked0 = web_ircot.rank_passages(pool, question, kind0)
            got0 = qa.answer(question, ranked0)
            if got0 is not None:
                answer = preserve_case(str(got0["answer"]), got0)
                answer_src = "final_attempt"
        if not answer and resolved:
            answer = resolved[-1]
            answer_src = "last_resolved"
        primary_ok = bool(answer) and bool(
            checker(answer, gold).get("valid"))
        recall = passage_any_hit(pool, gold)
        out_rows.append({
            "id": row["id"],
            "question": question,
            "gold": gold,
            "hops": hop_log,
            "answer": answer,
            "answer_src": answer_src,
            "primary_valid": primary_ok,
            "passage_any": recall,
        })
        print("%s hops=%d src=%s ans=%r(%s) recall=%s" % (
            row["id"], len(hop_log), answer_src, answer, primary_ok,
            recall), flush=True)
    summary = {
        "n": len(out_rows),
        "primary": 100.0 * sum(r["primary_valid"] for r in out_rows)
        / max(1, len(out_rows)),
        "passage_any": 100.0 * sum(r["passage_any"] for r in out_rows)
        / max(1, len(out_rows)),
        "stop_gate_frac": 100.0 * sum(
            1 for r in out_rows if r["answer_src"] == "stop_gate")
        / max(1, len(out_rows)),
        "rows": out_rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("WROTE %s n=%d primary=%.1f passage_any=%.1f stop_gate=%.1f" % (
        args.out, summary["n"], summary["primary"], summary["passage_any"],
        summary["stop_gate_frac"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
