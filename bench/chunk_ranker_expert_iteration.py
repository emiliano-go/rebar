#!/usr/bin/env python3
"""Expert iteration for the decision-1 chunk ranker on OPEN web data.

Runs the looped rewriter over held-out MuSiQue chains with real local
search (never BFCL rows), verifies each hop against the teacher's step
answer, and emits contrastive (query, child, label) pairs:

- reward 1: the ranker's top-1 child contains the teacher's step answer
  (keep the pair; the choice was right)
- corrective 1/0: when the top-1 child is wrong but the answer IS in the
  hop pool, the answer-bearing child becomes a positive and the wrong
  top-1 becomes a hard negative

Retrain training/train_chunk_ranker.py on the emitted file to close the
loop (SL round 2 = rejection sampling with a dense, verifier-backed
per-step reward; no policy-gradient needed at this scale).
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

os.environ.setdefault("REBAR_WEB_CHUNK_RANKER", "1")

from organ import web_ircot, web_research  # noqa: E402
from organ.web_cache import WebCache  # noqa: E402
from organ.web_reasoning import plan_question  # noqa: E402
from organ.web_query_rewriter import next_query  # noqa: E402

import bfcl_v4_official as V4  # noqa: E402

sys.path[:0] = [os.path.join(ROOT, "bench")]
from build_query_rewriter_data import hop_query  # noqa: E402


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/open_musique/chains_all.jsonl")
    ap.add_argument("--ranker-val",
                    default="data/open_plan/chunk_ranker_train_val.jsonl")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--cache", default="bench/web_cache_p3_open")
    ap.add_argument("--max-hops", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--out",
                    default="data/open_plan/chunk_ranker_round2.jsonl")
    args = ap.parse_args()

    # Only chains the SL ranker never trained on.
    val_chain_ids = set()
    with open(args.ranker_val) as f:
        for line in f:
            row = json.loads(line)
            val_chain_ids.add(str(row["row_id"]).rsplit(":", 1)[0])
    chains = []
    with open(args.data) as f:
        for line in f:
            row = json.loads(line)
            if (row.get("answerable") and row.get("id") in val_chain_ids):
                chains.append(row)
    chains = chains[:args.limit]
    print("chains=%d (held-out from SL)" % len(chains), flush=True)

    cache = WebCache(args.cache)
    qa = web_ircot.get_qa_reader()

    def search(q, t):
        return cache.search(
            q, False, t,
            lambda: V4.local_web_search(q, timeout_s=t, snippets=False))

    def fetch(url, t):
        return cache.fetch(
            url, t,
            lambda: web_research._fetch_page_html(url, t))

    pairs: List[Dict[str, Any]] = []
    stats = {"hops": 0, "top1_reward": 0, "pool_hit": 0,
             "chains_final": 0, "chains": 0}
    for row in chains:
        dec = row.get("question_decomposition") or []
        answers = [str((h.get("answer") or "")).strip() for h in dec]
        if len(dec) < 2 or not all(answers):
            continue
        question = str(row.get("question") or "").strip()
        if not question:
            continue
        stats["chains"] += 1
        queries: List[str] = []
        resolved: List[str] = []
        evidence: List[str] = []
        chain_ok = True
        for i, step in enumerate(dec):
            if i >= args.max_hops:
                break
            query = next_query(
                question, queries, resolved, evidence, hop=i + 1)
            query = re.sub(r"\s+", " ", str(query or "")).strip()
            if (len(query.split()) < 3 or len(query) > 160
                    or query.lower() in {q.lower() for q in queries}):
                chain_ok = False
                break
            queries.append(query)
            hits = search(query, args.timeout)
            passages = web_ircot._collect_ircot(
                hits, i + 1, 4, fetch, args.timeout)
            if not passages:
                chain_ok = False
                break
            kind = plan_question(query).final_kind or "name"
            ranked = web_ircot.rank_passages(passages, query, kind)
            stats["hops"] += 1
            teacher = answers[i]
            low = _norm(teacher)
            if not low:
                chain_ok = False
                break
            top1 = ranked[0]
            if low in _norm(top1.text):
                stats["top1_reward"] += 1
                pairs.append({
                    "row_id": "%s:%d" % (row["id"], i),
                    "query": query,
                    "passage": top1.text,
                    "is_positive": 1,
                })
            else:
                gold_child = next(
                    (p for p in ranked if low in _norm(p.text)), None)
                if gold_child is not None:
                    stats["pool_hit"] += 1
                    pairs.append({
                        "row_id": "%s:%d" % (row["id"], i),
                        "query": query,
                        "passage": gold_child.text,
                        "is_positive": 1,
                    })
                    pairs.append({
                        "row_id": "%s:%d" % (row["id"], i),
                        "query": query,
                        "passage": top1.text,
                        "is_positive": 0,
                    })
            got = qa.answer(query, ranked)
            ans = str((got or {}).get("answer") or "").strip()
            if not ans:
                chain_ok = False
                break
            resolved.append(ans)
            passage = (got or {}).get("passage")
            if passage is not None:
                evidence.append(str(
                    getattr(passage, "text", "") or "")[:240])
        final_ok = (_norm(answers[-1]) and resolved
                    and _norm(resolved[-1]) == _norm(answers[-1]))
        if final_ok:
            stats["chains_final"] += 1
        print("%s hops=%d top1_reward=%d pool_hit=%d final=%s" % (
            row["id"], stats["hops"], stats["top1_reward"],
            stats["pool_hit"], bool(final_ok)), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print("WROTE %s pairs=%d stats=%s" % (args.out, len(pairs), stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
