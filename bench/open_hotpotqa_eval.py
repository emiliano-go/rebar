"""Evaluate the IRCoT web reader on an open HotpotQA slice.

This is the out-of-BFCL regression guard: same local search/fetch stack and
reader, but open questions only.  No BFCL data is read or written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, "tool_system")

from organ import web_ircot, web_research  # noqa: E402
from organ.web_cache import WebCache  # noqa: E402
import bfcl_v4_official as V4  # noqa: E402


def norm(text: str) -> str:
    return " ".join(str(text or "").strip().lower().split()).strip(".,;:?!")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/open_hotpotqa/val_20.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--max-pages", type=int, default=4)
    ap.add_argument("--max-hops", type=int, default=3)
    args = ap.parse_args()

    rows = json.load(open(args.data, encoding="utf-8"))
    rows = rows[args.start:args.end]
    cache = WebCache.from_env()
    max_pages = args.max_pages
    timeout_s = float(os.environ.get("BFCL_WEB_TIMEOUT", "8"))

    def search_fn(query, timeout):
        call = lambda: V4.local_web_search(
            query, timeout_s=timeout, snippets=False)
        return (cache.search(query, False, timeout, call)
                if cache is not None else call())

    def fetch_fn(url, timeout):
        call = lambda: web_research._fetch_page_html(url, timeout)
        return (cache.fetch(url, timeout, call)
                if cache is not None else call())

    out_rows = []
    correct = 0
    empty = 0
    for idx, row in enumerate(rows):
        started = time.time()
        result = web_ircot.run_web_reasoning_ircot(
            row["question"], search_fn, fetch_fn=fetch_fn,
            max_pages=max_pages, timeout_s=timeout_s,
            max_hops=args.max_hops)
        answer = result.get("answer") or result.get("value") or ""
        gold = row.get("answer") or ""
        ok = norm(answer) == norm(gold)
        if ok:
            correct += 1
        if not answer.strip():
            empty += 1
        out_rows.append({
            "id": row.get("id"),
            "question": row.get("question"),
            "gold": gold,
            "answer": answer,
            "correct": ok,
            "latency_s": round(time.time() - started, 2),
            "hops": result.get("hops") or [],
        })
    summary = {
        "n": len(out_rows),
        "primary": round(100.0 * correct / max(1, len(out_rows)), 2),
        "empty": round(100.0 * empty / max(1, len(out_rows)), 2),
        "model": os.environ.get("REBAR_WEB_QA_MODEL", "default"),
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": out_rows}, fh, indent=2)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
