#!/usr/bin/env python3
"""In-domain ROI recall on cached BFCL pages (guard + dev rows).

For each row: take the final query the pipeline actually asked (from the
oracle_ablation artifact), replay its cached search hits and fetched pages,
build the chunk store with REBAR_WEB_ROI=1 metadata, and find the children
whose text contains a gold answer.  The gold ROI is the ROI of those
children.  We then measure how well the lexical ranking and the existing
MiniLM chunk ranker put that ROI in the top-k across all ROIs of the pool.

This is a ranking measurement only: no reader, no new fetches, no training.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tool_system")]

os.environ.setdefault("REBAR_WEB_ROI", "1")
os.environ.setdefault("REBAR_WEB_BHC_TEXT", "0")

from organ import web_ircot  # noqa: E402
from organ.web_cache import WebCache  # noqa: E402
from organ.web_reasoning import plan_question, rank_passages  # noqa: E402


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="bench/web_cache_norm_full")
    ap.add_argument("--artifacts", nargs="+", default=[
        "bench/web_rerun/oracle_norm_0_20.json",
        "bench/web_rerun/oracle_norm_20_40.json"])
    ap.add_argument("--max-pages", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--out", default="bench/web_rerun/roi_recall.json")
    args = ap.parse_args()

    rows = []
    for path in args.artifacts:
        rows.extend(json.load(open(path))["rows"])

    cache = WebCache(args.cache)

    def miss():
        raise KeyError("cache miss")

    def search(q, t):
        return cache.search(q, False, t, miss)

    def fetch(url, t):
        return cache.fetch(url, t, miss)

    examples = []
    stats = Counter()
    for row in rows:
        q = row.get("final_query") or ""
        if not q:
            q = str(row.get("final_question") or "").rstrip("?")[:240]
        if not q:
            stats["no_query"] += 1
            continue
        try:
            hits = search(q, args.timeout)
        except KeyError:
            stats["cache_miss_hits"] += 1
            continue
        try:
            passages = web_ircot._collect_ircot(
                hits, 1, args.max_pages, fetch, args.timeout)
        except KeyError:
            stats["cache_miss_page"] += 1
            continue
        prose = [p for p in passages
                 if getattr(p, "kind", "") not in ("title", "table", "dd")]
        golds = [norm(g) for g in row.get("gold", []) if norm(g)]
        gold_kids = [p for p in prose if getattr(p, "roi_index", -1) >= 0
                     and any(g in norm(p.text) for g in golds)]
        if not gold_kids:
            stats["no_gold_child"] += 1
            continue
        rois = {}
        for p in prose:
            if getattr(p, "roi_index", -1) >= 0 and getattr(p, "roi_text", ""):
                rois.setdefault((p.url, p.roi_index), p.roi_text)
        gold_rois = {(p.url, p.roi_index) for p in gold_kids
                     if (p.url, p.roi_index) in rois}
        if not rois or not gold_rois:
            stats["no_gold_roi"] += 1
            continue
        keys = list(rois)
        kind = plan_question(q).final_kind or "name"
        # Lexical baseline: ROI order = order of its best-ranked child.
        ranked_children = rank_passages(list(passages), q, kind)
        lex_order = []
        for p in ranked_children:
            if getattr(p, "kind", "") in ("title", "table", "dd"):
                continue
            key = (p.url, getattr(p, "roi_index", -1))
            if key in rois and key not in lex_order:
                lex_order.append(key)
        for key in keys:
            if key not in lex_order:
                lex_order.append(key)
        lex_rank = min(lex_order.index(k) + 1 for k in gold_rois)

        # Existing MiniLM chunk ranker: pointwise logit on (query, ROI text).
        try:
            from organ.web_chunk_ranker import score as ranker_score
            scores = ranker_score(
                q, [SimpleNamespace(text=rois[k]) for k in keys])
            order = sorted(range(len(keys)),
                           key=lambda i: (-scores[i], i))
            ranks = {keys[i]: i + 1 for i in order}
            ranker_rank = min(ranks[k] for k in gold_rois)
            ranker_status = "ok"
        except Exception as exc:
            ranker_rank = -1
            ranker_status = "%s: %s" % (type(exc).__name__, exc)
        examples.append({
            "id": row["id"], "query": q, "n_rois": len(keys),
            "gold_rois": len(gold_rois), "lex_rank": lex_rank,
            "ranker_rank": ranker_rank, "ranker_status": ranker_status,
        })
        stats["examples"] += 1

    n = len(examples)
    out = {
        "n_examples": n,
        "stats": dict(stats),
        "recall_lex": {k: 100.0 * sum(1 for e in examples
                                      if e["lex_rank"] <= k) / max(1, n)
                       for k in (1, 3, 5, 10)},
        "recall_ranker": {k: 100.0 * sum(1 for e in examples
                                         if 0 < e["ranker_rank"] <= k)
                          / max(1, n) for k in (1, 3, 5, 10)},
        "ranker_status": dict(Counter(e["ranker_status"] for e in examples)),
        "examples": examples,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps({k: out[k] for k in (
        "n_examples", "stats", "recall_lex", "recall_ranker")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
