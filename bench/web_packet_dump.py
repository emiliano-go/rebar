#!/usr/bin/env python3
"""Dump per-row web packets (result + full trace + candidate snapshots) as JSONL.

Replayable offline: a future composer API can consume saved payloads without
re-fetching pages.  No gold labels are written into the dump.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tool_system"), str(ROOT / "bench")]

import bfcl_v4_official as V4  # noqa: E402
from organ import web_ircot, web_reasoning  # noqa: E402
from organ.web_cache import WebCache  # noqa: E402
from web_oracle_ablation import RecordingQA, _setup  # noqa: E402


def _jobj(obj):
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _jobj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jobj(v) for v in obj]
    if hasattr(obj, "text") and hasattr(obj, "url"):
        return {
            "text": str(getattr(obj, "text", "") or ""),
            "title": str(getattr(obj, "title", "") or ""),
            "url": str(getattr(obj, "url", "") or ""),
            "kind": str(getattr(obj, "kind", "") or ""),
            "hop": int(getattr(obj, "hop", 0) or 0),
            "rank": int(getattr(obj, "rank", 0) or 0),
        }
    return str(obj)


def _snapshot_candidates(qa):
    out = []
    for c in list(getattr(qa, "last_candidates", []) or []):
        p = c.get("passage") if isinstance(c, dict) else None
        out.append({
            "answer": str(c.get("answer") or "") if isinstance(c, dict) else "",
            "score": c.get("score") if isinstance(c, dict) else None,
            "url": str(getattr(p, "url", "") or "") if p is not None else "",
            "title": str(getattr(p, "title", "") or "") if p is not None else "",
            "passage": str(getattr(p, "text", "") or "") if p is not None else "",
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="no_snippet",
                    choices=("no_snippet", "base"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--ids", default="",
                    help="comma-separated BFCL row ids; overrides start/end")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-value", action="store_true")
    args = ap.parse_args()

    _setup()
    cache = WebCache(os.environ.get(
        "REBAR_WEB_CACHE_DIR", str(ROOT / "bench" / "web_cache")))
    timeout_s = float(os.environ.get("BFCL_WEB_TIMEOUT", "8"))
    max_pages = int(os.environ.get("BFCL_WEB_MAX_PAGES", "4"))
    max_hops = int(os.environ.get("BFCL_WEB_MAX_HOPS", "3"))
    category = ("web_search_base" if args.category == "base"
                else "web_search_no_snippet")
    entries = V4.load_instances(V4.dataset_path(category, V4.data_dir()))
    want = {x.strip() for x in args.ids.split(",") if x.strip()}
    if want:
        entries = [e for e in entries if e.get("id") in want]
    else:
        end = args.end or len(entries)
        entries = entries[args.start:end]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qa = RecordingQA()
    t_all = time.time()
    with out_path.open("w", encoding="utf-8") as fh:
        for entry in entries:
            question = V4.V3.user_text(entry)

            def search(q: str, t: float):
                return cache.search(
                    q, False, t,
                    lambda: V4.local_web_search(q, timeout_s=t, snippets=False))

            def fetch(url: str, t: float) -> str:
                return cache.fetch(
                    url, t,
                    lambda: web_reasoning._fetch_page_html(url, t))

            events = []

            def trace(ev):
                rec = _jobj(ev)
                rec["candidates"] = _snapshot_candidates(qa)
                events.append(rec)

            t0 = time.time()
            error = ""
            try:
                result = web_ircot.run_web_reasoning_ircot(
                    question, search_fn=search, fetch_fn=fetch,
                    max_pages=max_pages, timeout_s=timeout_s,
                    max_hops=max_hops, qa=qa, trace=trace)
            except Exception as exc:  # keep harness alive on a bad row
                error = "%s: %s" % (type(exc).__name__, exc)
                result = {}
            result = _jobj(result)
            if not args.keep_value:
                result.pop("value", None)
            rec = {
                "id": entry.get("id"),
                "category": category,
                "question": question,
                "result": result,
                "events": events,
                "error": error,
                "elapsed_s": round(time.time() - t0, 3),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print("%s %s %.2fs ans=%r" % (
                category, entry.get("id"), time.time() - t0,
                str(result.get("answer") or "")[:50]), flush=True)
    print("dumped %d rows to %s in %.1fs" % (
        len(entries), out_path, time.time() - t_all))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
