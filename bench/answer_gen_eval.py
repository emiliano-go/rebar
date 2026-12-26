#!/usr/bin/env python3
"""Evaluate the LM-half verbose answer generator on guard+dev rows.

Runs the deterministic pipeline with REBAR_WEB_ANSWER_GENERATOR=1 (answer
unchanged, verbose `value` generated) and reports the agreement gate:
projected short answer from the generated text vs the pipeline's short
answer, verbosity, faithfulness and the primary/official validity.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tool_system"), os.path.join(ROOT, "bench")]

os.environ.setdefault("REBAR_WEB_CACHE_DIR", "bench/web_cache_norm_full")
os.environ["REBAR_WEB_ROI"] = "0"
os.environ["REBAR_WEB_BHC_TEXT"] = "0"
os.environ["REBAR_WEB_ANSWER_GENERATOR"] = "1"

import bfcl_v4_official as V4  # noqa: E402
from organ import web_ircot, web_reasoning  # noqa: E402
try:
    from organ.web_research import _fetch_page_html  # noqa: E402
except ImportError:  # older layout kept the helper in web_reasoning
    from organ.web_reasoning import _fetch_page_html  # noqa: E402
from organ.web_cache import WebCache  # noqa: E402
from organ.web_answer_generator import project_short  # noqa: E402
from web_oracle_ablation import RecordingQA, _setup  # noqa: E402


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip(" .\"'")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=40)
    ap.add_argument("--out", default="bench/web_rerun/answer_gen_eval.json")
    args = ap.parse_args()

    _setup()
    rows = V4.load_instances(V4.dataset_path("web_search_no_snippet",
                                             V4.data_dir()))
    possible = V4.load_possible_list("web_search_no_snippet", V4.data_dir())
    checker = V4._official_agentic_checker()
    cache = WebCache(os.environ["REBAR_WEB_CACHE_DIR"])
    qa = RecordingQA()

    def search(q, t):
        return cache.search(
            q, False, t,
            lambda: V4.local_web_search(q, timeout_s=t, snippets=False))

    def fetch(u, t):
        return cache.fetch(
            u, t, lambda: _fetch_page_html(u, t))

    out_rows = []
    for idx in range(args.start, args.end):
        entry = rows[idx]
        question = V4.V3.user_text(entry)
        gold = possible[idx] if idx < len(possible) else []
        res = web_ircot.run_web_reasoning_ircot(
            question, search_fn=search, fetch_fn=fetch,
            max_pages=4, timeout_s=8.0, max_hops=3, qa=qa)
        answer = str(res.get("answer") or "")
        value = str(res.get("value") or "")
        ev = " ".join(str(e.get("text") or "")
                      for e in (res.get("evidence") or []))
        projected = project_short(value)
        agree = norm(projected) == norm(answer)
        words = value.split()
        content = [w for w in re.findall(r"[a-z0-9]+", value.lower())
                   if len(w) > 2]
        haystack = (answer + " " + ev).lower()
        faith = (sum(1 for w in content if w in haystack)
                 / max(1, len(content)))
        primary_ok = bool(answer) and bool(
            checker(answer, list(gold)).get("valid"))
        official_ok = bool(value) and bool(
            checker(value, list(gold)).get("valid"))
        out_rows.append({
            "id": str(idx), "question": question, "gold": gold,
            "answer": answer, "value": value, "projected": projected,
            "projection_agree": agree, "value_words": len(words),
            "value_chars": len(value), "faithfulness": faith,
            "has_citation": bool(re.search(r"\[S\d+\]", value)),
            "primary_valid": primary_ok, "official_valid": official_ok,
        })
        print("%s agree=%s words=%d prim=%s off=%s ans=%r proj=%r" % (
            idx, agree, len(words), primary_ok, official_ok,
            answer[:30], projected[:30]), flush=True)

    n = len(out_rows)
    summary = {
        "n": n,
        "primary": 100.0 * sum(r["primary_valid"] for r in out_rows) / max(1, n),
        "official": 100.0 * sum(r["official_valid"] for r in out_rows) / max(1, n),
        "projection_agreement": 100.0 * sum(r["projection_agree"] for r in out_rows) / max(1, n),
        "mean_words": sum(r["value_words"] for r in out_rows) / max(1, n),
        "mean_chars": sum(r["value_chars"] for r in out_rows) / max(1, n),
        "mean_faithfulness": 100.0 * sum(r["faithfulness"] for r in out_rows) / max(1, n),
        "citation_rate": 100.0 * sum(r["has_citation"] for r in out_rows) / max(1, n),
        "empty_value": 100.0 * sum(1 for r in out_rows if not r["value"]) / max(1, n),
        "rows": out_rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(summary, open(args.out, "w"), indent=2)
    print(json.dumps({k: summary[k] for k in summary if k != "rows"},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
