#!/usr/bin/env python3
"""Live test of the direct topic path: 2-3 queries, top 2-3 pages, no keyword loop."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tool_system")]

import bfcl_v4_official as V4  # noqa: E402
from organ import web_ircot, web_research  # noqa: E402

try:
    from bench.web_topic_keyword_probe import terms, domain, topic_overlap
except Exception:
    from web_topic_keyword_probe import terms, domain, topic_overlap  # type: ignore


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--max-pages", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--topics", default="")
    args = ap.parse_args()
    topics = [t.strip() for t in args.topics.split("|") if t.strip()] or [
        "remote work best practices",
        "lithium iron phosphate battery recycling",
        "urban heat island mitigation",
        "sourdough starter hydration",
        "Mediterranean diet evidence",
        "Rust ownership and borrowing",
        "sleep hygiene recommendations",
        "direct air carbon capture",
        "Roman concrete durability",
        "small team software engineering",
        "how to start a bicycle repair shop",
        "best smart home hubs 2026",
    ]
    rows = []
    for topic in topics:
        queries_seen = []
        fetch_seen = []
        fetch_ok = []

        def search_fn(q, timeout):
            queries_seen.append(q)
            try:
                return list(V4.local_web_search(
                    q, timeout_s=timeout, snippets=True) or [])
            except Exception:
                return []

        def fetch_fn(url, timeout):
            fetch_seen.append(url)
            try:
                body = web_research._fetch_page_html(url, timeout) or ""
            except Exception:
                body = ""
            if body:
                fetch_ok.append(url)
            return body

        question = "Summarize the key points about %s." % topic
        t0 = time.time()
        try:
            res = web_ircot.run_web_reasoning_ircot(
                question, search_fn=search_fn, fetch_fn=fetch_fn,
                max_pages=args.max_pages, timeout_s=args.timeout, max_hops=3)
            err = ""
        except Exception as exc:
            res = {}
            err = "%s: %s" % (type(exc).__name__, exc)
        elapsed = round(time.time() - t0, 2)
        chunks = res.get("chunks") or []
        text = " ".join(str(c.get("text") or "") for c in chunks).lower()
        tt = set(terms(topic))
        coverage = (round(sum(1 for w in tt if w in text) / len(tt), 3)
                    if tt else 0.0)
        urls = [str(s.get("url") or "") for s in (res.get("sources") or [])]
        doms = sorted({domain(u) for u in urls if domain(u)})
        rec = {
            "topic": topic,
            "status": res.get("status"),
            "mode": res.get("mode"),
            "queries": res.get("queries") or queries_seen,
            "search_calls": len(queries_seen),
            "fetch_attempts": len(fetch_seen),
            "fetch_ok": len(fetch_ok),
            "fetch_unique": len(set(fetch_seen)),
            "selected_urls": urls,
            "selected_domains": doms,
            "n_sources": len(urls),
            "n_chunks": len(chunks),
            "n_evidence": len(res.get("evidence") or []),
            "topic_term_coverage_in_chunks": coverage,
            "has_heading_chunks": any(
                str(c.get("text") or "").strip() in {
                    "Benefits", "Management", "Key findings",
                    "Fewer handoffs", "Clear ownership", "Trade-offs"}
                for c in chunks),
            "abstain_reason": res.get("abstain_reason") or res.get("reason") or "",
            "error": err,
            "elapsed_s": elapsed,
        }
        rows.append(rec)
        print("%-42s %-6s q=%d fetch=%d/%d src=%d dom=%d chunks=%d cov=%.2f %.1fs%s"
              % (topic[:42], rec["status"], rec["search_calls"],
                 rec["fetch_ok"], rec["fetch_attempts"], rec["n_sources"],
                 len(doms), rec["n_chunks"], coverage, elapsed,
                 (" ERR " + err) if err else ""), flush=True)

    n = max(1, len(rows))
    summary = {
        "topics": len(rows),
        "done_rate": round(sum(1 for r in rows if r["status"] == "done") / n, 3),
        "avg_search_calls": round(sum(r["search_calls"] for r in rows) / n, 2),
        "avg_fetch_attempts": round(sum(r["fetch_attempts"] for r in rows) / n, 2),
        "avg_fetch_ok": round(sum(r["fetch_ok"] for r in rows) / n, 2),
        "topics_with_2plus_domains": sum(
            1 for r in rows if len(r["selected_domains"]) >= 2),
        "avg_sources": round(sum(r["n_sources"] for r in rows) / n, 2),
        "avg_chunks": round(sum(r["n_chunks"] for r in rows) / n, 2),
        "avg_topic_term_coverage_in_chunks": round(
            sum(r["topic_term_coverage_in_chunks"] for r in rows) / n, 3),
        "avg_elapsed_s": round(sum(r["elapsed_s"] for r in rows) / n, 2),
        "errors": sum(1 for r in rows if r["error"]),
    }
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))
    out = {"summary": summary, "rows": rows}
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
