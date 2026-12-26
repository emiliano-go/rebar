#!/usr/bin/env python3
"""Real BFCL web rows: looped vs legacy generator vs card on the same packets."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "tool_system"), str(BENCH)]

os.environ.setdefault("REBAR_WEB_CACHE_DIR", str(ROOT / "bench/web_cache_norm_full"))
os.environ.setdefault("REBAR_WEB_ROI", "0")
os.environ.setdefault("REBAR_WEB_BHC_TEXT", "0")
os.environ.setdefault("BFCL_OFFICIAL_DATA",
                      "/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data")

import web_oracle_ablation as OA  # noqa: E402
from organ import web_ircot  # noqa: E402
from organ.answer_head import AnswerComposer  # noqa: E402
from organ.answer_packet import from_web_result  # noqa: E402
from organ.answer_verify import generated_ok  # noqa: E402
from organ.web_cache import WebCache  # noqa: E402


def toks(text):
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def f1(pred, gold):
    p, g = toks(pred), toks(gold)
    if not p or not g:
        return 0.0
    common = {}
    for w in g:
        common[w] = common.get(w, 0) + 1
    hit = 0
    for w in p:
        if common.get(w, 0) > 0:
            hit += 1
            common[w] -= 1
    if hit == 0:
        return 0.0
    return 2 * (hit / len(p)) * (hit / len(g)) / ((hit / len(p)) + (hit / len(g)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=30)
    ap.add_argument("--out", default="bench/looped_real_rows_validation.json")
    args = ap.parse_args()
    OA._setup()
    cache = WebCache(os.environ["REBAR_WEB_CACHE_DIR"])
    timeout_s = float(os.environ.get("BFCL_WEB_TIMEOUT", "8"))
    max_pages = int(os.environ.get("BFCL_WEB_MAX_PAGES", "4"))
    max_hops = int(os.environ.get("BFCL_WEB_MAX_HOPS", "3"))
    qa = OA.RecordingQA()
    composer = AnswerComposer()
    V4 = OA.V4
    category = "web_search_no_snippet"
    entries = V4.load_instances(V4.dataset_path(category, V4.data_dir()))

    def search(q, t):
        return cache.search(q, False, t,
                            lambda: V4.local_web_search(q, timeout_s=t, snippets=False))

    def fetch(url, t):
        return cache.fetch(url, t,
                           lambda: OA.web_research._fetch_page_html(url, t))

    rows = []
    for idx, entry in enumerate(entries[args.start:args.end], args.start):
        question = V4.V3.user_text(entry)
        try:
            result = web_ircot.run_web_reasoning_ircot(
                question, search_fn=search, fetch_fn=fetch, max_pages=max_pages,
                timeout_s=timeout_s, max_hops=max_hops, qa=qa)
        except Exception as exc:
            rows.append({"id": entry.get("id"), "error": "%s: %s" % (type(exc).__name__, exc)})
            continue
        if not result or not str(result.get("answer") or ""):
            rows.append({"id": entry.get("id"), "empty": True})
            continue
        answer_before = result.get("answer")
        packet = from_web_result(result, style="explain")
        card = composer.compose(packet, backend="card")
        leg = composer.compose(packet, backend="legacy")
        loop = composer.compose(packet, backend="looped")
        answer_after = result.get("answer")
        rows.append({
            "id": entry.get("id"),
            "answer": answer_before,
            "answer_preserved": answer_before == answer_after,
            "packet_answer": packet.answer,
            "length": packet.length,
            "n_evidence": len(packet.evidence),
            "card_source": card.source,
            "legacy_source": leg.source,
            "looped_source": loop.source,
            "looped_reason": loop.fallback_reason,
            "looped_ok": loop.source == "looped",
            "legacy_text": leg.prose[:600],
            "looped_text": loop.prose[:600],
            "f1_looped_vs_legacy": round(f1(loop.prose, leg.prose), 3),
            "words_looped": len(loop.prose.split()),
            "words_legacy": len(leg.prose.split()),
        })
    n = len(rows)
    ok_rows = [r for r in rows if r.get("answer")]
    def rate(key):
        return round(sum(1 for r in ok_rows if r.get(key)) / max(1, len(ok_rows)), 3)
    summary = {
        "n": n, "nonempty": len(ok_rows),
        "answer_preserved": round(sum(1 for r in ok_rows if r.get("answer_preserved")) / max(1, len(ok_rows)), 3),
        "looped_rate": rate("looped_ok"),
        "legacy_generator_rate": rate("legacy_source") if False else round(
            sum(1 for r in ok_rows if r.get("legacy_source") == "generator") / max(1, len(ok_rows)), 3),
        "looped_fallback_to_card": round(
            sum(1 for r in ok_rows if r.get("looped_source") == "card_fallback") / max(1, len(ok_rows)), 3),
        "f1_looped_vs_legacy_mean": round(
            sum(r.get("f1_looped_vs_legacy", 0) for r in ok_rows) / max(1, len(ok_rows)), 3),
        "words_looped_mean": round(sum(r.get("words_looped", 0) for r in ok_rows) / max(1, len(ok_rows)), 1),
        "words_legacy_mean": round(sum(r.get("words_legacy", 0) for r in ok_rows) / max(1, len(ok_rows)), 1),
        "looped_fallback_reasons": sorted(set(
            r.get("looped_reason") for r in ok_rows if r.get("looped_source") == "card_fallback")),
    }
    out = {"summary": summary, "rows": rows}
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
