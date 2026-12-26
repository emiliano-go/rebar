#!/usr/bin/env python3
"""Attribute dev (rows 20-39) no-snippet primary failures to pipeline stages.

Buckets, checked in order for every incorrect row:
  planner_wrong  : final_question resolves to an entity not matching gold
  recall         : gold never appears in any pooled passage of the final hop
  ranking        : gold in pool, but not in the top-10 prose contexts the
                   reader sees
  reader         : gold in reader contexts, MiniLM returns wrong span/None
  override       : MiniLM span would have matched gold, runtime answer did not
"""
from __future__ import annotations

import json, os, re, sys
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tool_system")]

from organ import web_ircot, web_research
from organ.web_cache import WebCache
from organ.web_reasoning import plan_question, _collect  # noqa
import bfcl_v4_official as V4

def norm(t):
    return re.sub(r"\s+", " ", str(t or "").lower()).strip()

def main() -> int:
    import bfcl_v4_official as V4
    rows = V4.load_instances(V4.dataset_path("web_search_no_snippet", V4.data_dir()))
    possible = V4.load_possible_list("web_search_no_snippet", V4.data_dir())
    V4.V3._prepare_bfcl(); V4.install_v4_checker_shims(); V4.V3._setup_work()
    checker = V4._official_agentic_checker()
    cache = WebCache("bench/web_cache_p3r2_dev")
    qa = web_ircot.get_qa_reader()
    def search(q, t):
        return cache.search(q, False, t, lambda: V4.local_web_search(q, timeout_s=t, snippets=False))
    def fetch(url, t):
        return cache.fetch(url, t, lambda: web_research._fetch_page_html(url, t))
    out = []
    for i in range(20, 40):
        row = rows[i]
        q = row["question"][0][0]["content"]
        gold = possible[i]
        r = web_ircot.run_web_reasoning_ircot(q, search, fetch_fn=fetch, max_pages=4, timeout_s=8.0, max_hops=3)
        ans = str(r.get("answer") or "")
        finalq = str(r.get("final_question") or q)
        ok = bool(ans) and bool(checker(ans, list(gold)).get("valid"))
        bucket = "ok"
        detail = ""
        if not ok:
            hits = search(finalq, 8.0)
            pool = _collect(hits, 3, 4, fetch, 8.0)
            kind = plan_question(finalq).final_kind or "name"
            ranked = web_ircot.rank_passages(pool, finalq, kind)
            prose = [p for p in ranked if p.kind not in ("title", "table", "dd")]
            visible = prose[:10]
            g_norm = [norm(g) for g in gold if norm(g)]
            in_pool = [g for g in g_norm if any(g in norm(p.text) for p in pool)]
            in_vis = [g for g in g_norm if any(g in norm(p.text) for p in visible)]
            got = qa.answer(finalq, ranked)
            span = str((got or {}).get("answer") or "")
            span_ok = bool(span) and any(span.lower() == g or g in span.lower() or span.lower() in g for g in g_norm)
            if not in_pool:
                bucket = "recall"
            elif not in_vis:
                bucket = "ranking"
            elif not span_ok:
                bucket = "reader"
                detail = "span=%r" % span
            else:
                bucket = "override"
                detail = "span=%r runtime=%r" % (span, ans)
        out.append({"id": row["id"], "bucket": bucket, "answer": ans,
                    "final_question": finalq, "gold": gold, "detail": detail})
        print("%s %-8s ans=%r finalq=%r %s" % (row["id"], bucket, ans[:60], finalq[:70], detail), flush=True)
    json.dump(out, open("bench/web_rerun/loss_attribution_dev_20_40.json", "w"), indent=2)
    from collections import Counter
    print("BUCKETS", dict(Counter(r["bucket"] for r in out)))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
