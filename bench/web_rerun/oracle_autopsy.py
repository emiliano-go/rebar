#!/usr/bin/env python3
"""Round-13 oracle-query counterfactual autopsy on acquisition failures.

Hand-written oracle queries use ONLY content from the user question (core
entities/relation words; never the gold answer).  Live search SERPs and page
fetches are cached; each row is labelled:
  a_query    oracle query surfaces gold in fetched/cleaned page (or passage)
  a_serp     oracle query surfaces gold in SERP title/snippet (page unfetched)
  c_fetch    gold not in SERP, but a top page fetch failed/unreadable
  b_serp     oracle query/SERP misses gold even with clean query
  d_extract  gold present in cleaned page text but not in collected passages
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path[:0] = [str(REPO), str(REPO / "tool_system")]

import bfcl_v4_official as V4  # noqa: E402
from organ import web_ircot, web_reasoning, web_research  # noqa: E402
from organ.web_cache import WebCache  # noqa: E402

# One hand-written oracle query per acquisition failure.  Content only from the
# question; no gold answer or gold entity injection.
ORACLE_QUERIES = {
    "web_search_11": "main airport birthplace most searched actor Google 2024 gates",
    "web_search_12": "president university where TIME 2024 Person of the Year undergraduate studies bachelor degree",
    "web_search_15": "jungle national park largest waterfall country highest GDP growth 2024",
    "web_search_17": "ABC drama 2014 2020 character director Netflix most-watched fictional period drama 2024 Forbes",
    "web_search_18": "mascot largest research university headquarters city S&P 500 company highest revenue growth 2024",
    "web_search_21": "CEO company largest equity stake Crystal Light lemonade brand April 2025",
    "web_search_22": "first national park birth country 2024 Formula 1 World Champion driver",
    "web_search_25": "release date album won Album of the Year 67th Grammy Awards 2024",
    "web_search_27": "release date AI model highest ARC-AGI benchmark January 2025",
    "web_search_28": "writer 2024 Most Influential People article premier country second-highest satellites launched 2024",
    "web_search_29": "party leader current mayor April 2025 capital city country hosted 2024 Summer Olympics",
    "web_search_30": "artist created artwork highest price auction 2024 country",
    "web_search_31": "president political party most votes 2024 municipal election country Forbes youngest billionaire 2024",
    "web_search_32": "current mayor city studio created game won Game of the Year 2024 Game Awards",
    "web_search_33": "founder largest museum city headquarters world's largest non-government employer 2024",
    "web_search_34": "animated movie starring Hollywood highest-paid actor 2024 first premiere",
    "web_search_37": "chief financial officer company produced best-selling electric vehicle 2024 bachelor degree",
    "web_search_39": "year company launched director highest-grossing movie 2024 first started working",
}


_MONTHS = ("January", "February", "March", "April", "May", "June", "July",
           "August", "September", "October", "November", "December")


def _date_forms(gold: str) -> list[str]:
    """Loose natural-language forms of a date gold (for diagnostics only)."""
    forms = [gold]
    m = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", gold)
    if m:
        mon, day, year = int(m.group(1)), int(m.group(2)), m.group(3)
        if 1 <= mon <= 12:
            forms += ["%s %d, %s" % (_MONTHS[mon - 1], day, year),
                      "%d %s %s" % (day, _MONTHS[mon - 1], year),
                      "%s %d %s" % (_MONTHS[mon - 1], day, year)]
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", gold)
    if m:
        year, mon, day = m.group(1), int(m.group(2)), int(m.group(3))
        if 1 <= mon <= 12:
            forms += ["%s %d, %s" % (_MONTHS[mon - 1], day, year),
                      "%d %s %s" % (day, _MONTHS[mon - 1], year)]
    return forms


def _gold_contexts(text: str, gold, width: int = 110, limit: int = 2):
    out = []
    low = (text or "").lower()
    for g in gold or []:
        forms = _date_forms(str(g))
        for form in forms:
            pos = low.find(form.lower())
            if pos >= 0:
                out.append({
                    "gold": str(g), "form": form,
                    "context": " ".join(
                        (text or "")[max(0, pos - width):pos + len(form) + width]
                        .split()),
                })
                if len(out) >= limit:
                    return out
    return out


def _loose_gold(text: str, gold) -> bool:
    low = (text or "").lower()
    for g in gold or []:
        for form in _date_forms(str(g)):
            if form.lower() in low:
                return True
    return False


# Manual verification after reading fetched pages/contexts.  Auto labels above
# are substring/checker based and give false positives for short numeric gold;
# these labels are the reviewed ground truth for this autopsy.
VERIFIED_CAUSE = {
    "web_search_11": "b_serp", "web_search_12": "b_serp",
    "web_search_15": "b_serp", "web_search_17": "b_serp",
    "web_search_18": "b_serp", "web_search_21": "b_serp",
    "web_search_22": "b_serp", "web_search_25": "b_serp",
    "web_search_27": "a_query", "web_search_28": "b_serp",
    "web_search_29": "b_serp", "web_search_30": "a_query_semantic",
    "web_search_31": "b_serp", "web_search_32": "b_serp",
    "web_search_33": "b_serp", "web_search_34": "b_serp",
    "web_search_37": "b_serp", "web_search_39": "b_serp",
}
NEEDS_WK = {
    "web_search_11": True, "web_search_12": True, "web_search_15": True,
    "web_search_17": True, "web_search_18": True, "web_search_21": True,
    "web_search_22": True, "web_search_25": True, "web_search_27": False,
    "web_search_28": True, "web_search_29": True, "web_search_30": False,
    "web_search_31": True, "web_search_32": True, "web_search_33": True,
    "web_search_34": True, "web_search_37": True, "web_search_39": True,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--max-fetch", type=int, default=8)
    ap.add_argument("--cache", default=str(REPO / "bench" / "web_cache_autopsy"))
    ap.add_argument("--out", default=str(REPO / "bench" / "web_rerun" / "oracle_autopsy.json"))
    args = ap.parse_args()

    entries = V4.load_instances(V4.dataset_path("web_search_no_snippet", V4.data_dir()))
    possible = V4.load_possible_list("web_search_no_snippet", V4.data_dir())
    by_id = {e["id"]: (e, possible[i] if i < len(possible) else [])
             for i, e in enumerate(entries)}
    checker = V4._official_agentic_checker()

    def valid(text: str, gold) -> bool:
        if not text or not gold:
            return False
        try:
            return bool(checker(str(text), gold).get("valid"))
        except Exception:
            return False

    os.environ.setdefault("REBAR_WEB_CACHE_DIR", str(REPO / "bench" / "web_cache_norm_full"))
    cache = WebCache(args.cache)
    rows = []
    for rid, query in ORACLE_QUERIES.items():
        entry, gold = by_id[rid]
        question = V4.V3.user_text(entry)
        query_clean = query.lower()
        query_uses_gold = any(
            str(g).lower() in query_clean for g in gold if str(g).strip())
        try:
            hits = list(cache.search(
                query, True, args.timeout,
                lambda q=query: V4.local_web_search(
                    q, timeout_s=args.timeout, snippets=True)) or [])
            search_error = ""
        except Exception as exc:
            hits = []
            search_error = "%s: %s" % (type(exc).__name__, exc)

        titles_snips = " | ".join(
            (str(h.get("title") or "") + ". " + str(h.get("snippet") or ""))
            for h in hits)
        serp_gold = valid(titles_snips, gold)
        serp_loose = _loose_gold(titles_snips, gold)
        fetch_rows = []
        bodies = {}
        for rank, hit in enumerate(hits[:max(1, args.max_fetch)]):
            url = str(hit.get("url") or "").strip()
            body = ""
            err = ""
            if url:
                try:
                    body = cache.fetch(
                        url, args.timeout,
                        lambda u=url: web_research._fetch_page_html(
                            u, args.timeout)) or ""
                except Exception as exc:
                    err = "%s: %s" % (type(exc).__name__, exc)
            bodies[url] = body
            clean = ""
            if body:
                try:
                    clean = (web_reasoning._clean_html(body)
                             if "<" in body else str(body))
                except Exception:
                    clean = body
            raw_gold = valid(clean, gold)
            loose_gold = _loose_gold(clean, gold)
            contexts = _gold_contexts(clean, gold) if loose_gold else []
            fetch_rows.append({
                "rank": rank,
                "url": url,
                "title": str(hit.get("title") or ""),
                "snippet": str(hit.get("snippet") or ""),
                "hit_backend": str(hit.get("backend") or ""),
                "fetch_ok": bool(body),
                "fetch_error": err,
                "gold_in_clean_page": raw_gold,
                "gold_loose_in_clean_page": loose_gold,
                "gold_contexts": contexts,
                "clean_chars": len(clean),
            })
        # Passage collection from fetched pages only (no snippets), matching the
        # no_snippet fetch path's evidence pool.
        fetch_hits = [{"title": h.get("title") or "", "url": h.get("url") or ""}
                      for h in hits[:max(1, args.max_fetch)]]
        passages = []
        if fetch_hits:
            passages = web_ircot._collect_ircot(
                fetch_hits, 1, args.max_fetch,
                lambda url, timeout: bodies.get(str(url).strip(), ""),
                args.timeout)
        passage_gold = any(valid(p.text, gold) for p in passages)
        raw_gold_any = any(r["gold_in_clean_page"] for r in fetch_rows)
        raw_loose_any = any(r.get("gold_loose_in_clean_page")
                            for r in fetch_rows)
        fetch_fail_urls = [r["url"] for r in fetch_rows if not r["fetch_ok"]]
        if passage_gold:
            cause = "a_query"
        elif raw_gold_any:
            cause = "d_extract"
        elif serp_gold:
            cause = "a_serp" if not fetch_fail_urls else "a_serp_fetch_fail"
        elif fetch_fail_urls:
            cause = "c_fetch"
        else:
            cause = "b_serp"
        if passage_gold:
            loose_cause = "a_query"
        elif raw_loose_any:
            loose_cause = "a_or_d_loose"
        elif serp_loose:
            loose_cause = "a_serp_loose"
        elif fetch_fail_urls:
            loose_cause = "c_fetch"
        else:
            loose_cause = "b_serp"
        verified_cause = VERIFIED_CAUSE.get(rid, cause)
        verified_needs_wk = bool(NEEDS_WK.get(rid, False))
        rec = {
            "id": rid,
            "auto_cause": cause,
            "verified_cause": verified_cause,
            "needs_wk": verified_needs_wk,
            "loose_cause": loose_cause,
            "question": question,
            "gold": gold,
            "oracle_query": query,
            "query_uses_gold": query_uses_gold,
            "search_error": search_error,
            "n_hits": len(hits),
            "serp_gold": serp_gold,
            "serp_loose": serp_loose,
            "raw_gold_any": raw_gold_any,
            "raw_loose_any": raw_loose_any,
            "passage_gold": passage_gold,
            "fetch_fail_urls": fetch_fail_urls,
            "cause": cause,
            "top_hits": [{
                "rank": i, "title": str(h.get("title") or ""),
                "url": str(h.get("url") or ""),
                "snippet": str(h.get("snippet") or "")[:300],
                "backend": str(h.get("backend") or ""),
            } for i, h in enumerate(hits[:6])],
            "fetch_rows": fetch_rows,
            "n_passages": len(passages),
        }
        rows.append(rec)
        print("%s cause=%s serp=%s raw=%s passage=%s fetch_fail=%d hits=%d q=%r"
              % (rid, cause, serp_gold, raw_gold_any, passage_gold,
                 len(fetch_fail_urls), len(hits), query), flush=True)

    summary = {}
    for cause in ("a_query", "a_query_semantic", "b_serp", "c_fetch",
                  "d_extract"):
        summary["verified_" + cause] = sum(
            1 for r in rows if r["verified_cause"] == cause)
    for cause in ("a_query", "a_serp", "a_serp_fetch_fail", "c_fetch",
                  "b_serp", "d_extract"):
        summary["auto_" + cause] = sum(1 for r in rows if r["auto_cause"] == cause)
    summary["n"] = len(rows)
    summary["verified_a_total"] = sum(
        1 for r in rows if r["verified_cause"].startswith("a_query"))
    summary["needs_wk"] = sum(1 for r in rows if r["needs_wk"])
    summary["serp_gold_total"] = sum(1 for r in rows if r["serp_gold"])
    summary["any_gold_signal"] = sum(
        1 for r in rows if r["serp_gold"] or r["raw_gold_any"] or
        r["passage_gold"])
    summary["query_uses_gold"] = sum(1 for r in rows if r["query_uses_gold"])
    out = {"summary": summary, "rows": rows}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("\nSUMMARY", json.dumps(summary, indent=2))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
