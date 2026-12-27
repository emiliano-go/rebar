#!/usr/bin/env python3
"""Gold-page@10 vs @4 diagnostic (Round 25).

For each of the 18 acquisition-failure rows, take the baseline final query
from the trace, search top-10 cached SERPs, fetch all top-10 pages, and test
whether the BFCL gold appears in fetched passages / cleaned page text.
Fetched-only; no SERP title leakage.  Base gate cache is read-only; new
fetches go to bench/web_cache_gold10.
"""
from __future__ import annotations

import argparse, json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tool_system"), str(ROOT / "bench")]

import bfcl_v4_official as V4
from organ import web_ircot, web_reasoning, web_research
from organ.web_cache import WebCache, _key

IDS = [
    "web_search_11","web_search_12","web_search_15","web_search_17","web_search_18",
    "web_search_21","web_search_22","web_search_25","web_search_27","web_search_28",
    "web_search_29","web_search_30","web_search_31","web_search_32","web_search_33",
    "web_search_34","web_search_37","web_search_39",
]
MONTHS = ("January","February","March","April","May","June","July","August",
          "September","October","November","December")


class LayeredCache:
    def __init__(self, base: WebCache, extra: WebCache):
        self.base = base; self.extra = extra

    def search(self, query, snippets, timeout, fn):
        key = _key("search", query, bool(snippets), round(float(timeout), 3))
        for c in (self.base, self.extra):
            v = c._read("search", key)
            if v is not None: return v
        value = list(fn() or []); self.extra._write("search", key, value); return value

    def fetch(self, url, timeout, fn):
        key = _key("fetch", url, round(float(timeout), 3))
        for c in (self.base, self.extra):
            v = c._read("fetch", key)
            if v is not None: return str(v)
        value = fn(); self.extra._write("fetch", key, value); return value


def date_forms(gold):
    forms = [str(g) for g in gold or []]
    for g in gold or []:
        s = str(g)
        m = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", s)
        if m and 1 <= int(m.group(1)) <= 12:
            forms += ["%s %d, %s" % (MONTHS[int(m.group(1))-1], int(m.group(2)), m.group(3)),
                      "%d %s %s" % (int(m.group(2)), MONTHS[int(m.group(1))-1], m.group(3))]
        m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
        if m and 1 <= int(m.group(2)) <= 12:
            forms += ["%s %d, %s" % (MONTHS[int(m.group(2))-1], int(m.group(3)), m.group(1)),
                      "%d %s %s" % (int(m.group(3)), MONTHS[int(m.group(2))-1], m.group(1))]
    return forms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "bench" / "web_rerun" / "gold10_diagnostic.json"))
    args = ap.parse_args()

    V4.V3._prepare_bfcl(); V4.install_v4_checker_shims(); V4.V3._setup_work()
    from bfcl_isolation import snapshot_mock_defaults
    snapshot_mock_defaults()
    checker = V4._official_agentic_checker()
    entries = V4.load_instances(V4.dataset_path("web_search_no_snippet", V4.data_dir()))
    poss = V4.load_possible_list("web_search_no_snippet", V4.data_dir())
    by = {e["id"]: (e, poss[i]) for i, e in enumerate(entries)}
    rows_by = {}
    for line in (ROOT / "bench" / "web_rerun" / "packets_devguard_0_40.jsonl").read_text().splitlines():
        r = json.loads(line); rows_by[r["id"]] = r

    timeout = 8.0
    base_dir = Path(os.environ.get("REBAR_WEB_CACHE_DIR", str(ROOT / "bench" / "web_cache_norm_full")))
    extra_dir = Path(os.environ.get("REBAR_WEB_GOLD10_CACHE", str(ROOT / "bench" / "web_cache_gold10")))
    cache = LayeredCache(WebCache(base_dir), WebCache(extra_dir))
    from organ.web_ircot import _collect_ircot

    def search(q):
        return list(cache.search(q, False, timeout,
            lambda: V4.local_web_search(q, timeout_s=timeout, snippets=False)) or [])

    def fetch(u, t=None):
        tt = timeout if t is None else float(t)
        return cache.fetch(u, tt, lambda: web_research._fetch_page_html(u, tt)) or ""

    def valid(text, gold):
        if not text or not gold: return False
        try: return bool(checker(str(text), gold).get("valid"))
        except Exception: return False

    def contexts(text, gold, limit=2):
        out = []
        if not text: return out
        low = text.lower()
        for g in gold or []:
            for form in date_forms([g]):
                p = low.find(form.lower())
                if p >= 0:
                    out.append({
                        "gold": str(g), "form": form,
                        "context": " ".join(text[max(0, p-90):p+len(form)+110].split())[:320],
                    })
                    if len(out) >= limit: return out
        return out

    out_rows = []
    for rid in IDS:
        entry, gold = by[rid]
        pack = rows_by[rid]
        finals = [e for e in pack.get("events", []) if e.get("role") == "final"]
        ev = finals[-1] if finals else {}
        q = str(ev.get("query") or ev.get("subquestion") or "").strip()
        hits = search(q)[:10] if q else []
        rank_rows = []
        rank_passage = {}
        rank_clean = {}
        rank_loose = {}
        fetched = 0
        for rank, h in enumerate(hits, 1):
            u = str(h.get("url") or "").strip()
            body = ""
            err = ""
            if u:
                try: body = fetch(u, timeout)
                except Exception as exc: err = "%s: %s" % (type(exc).__name__, exc)
            if body: fetched += 1
            ps = []
            if body:
                try: ps = _collect_ircot([h], 1, 1, lambda uu, tt: body, timeout)
                except Exception: ps = []
            ptext = "\n".join(str(getattr(p, "text", "") or "") for p in ps)
            clean = ""
            if body:
                try: clean = web_reasoning._clean_html(body) if "<" in body else body
                except Exception: clean = body
            gpass = valid(ptext, gold)
            gclean = valid(clean, gold)
            loose_text = " ".join([ptext, clean])
            loose = any(form.lower() in loose_text.lower() for form in date_forms(gold))
            if gpass: rank_passage[rank] = contexts(ptext, gold)
            if gclean: rank_clean[rank] = contexts(clean, gold)
            if loose and not (gpass or gclean): rank_loose[rank] = contexts(loose_text, gold)
            rank_rows.append({
                "rank": rank, "title": str(h.get("title") or ""),
                "url": u, "fetch_ok": bool(body), "error": err[:200],
                "n_passages": len(ps), "gold_in_passage": gpass,
                "gold_in_clean_page": gclean, "gold_loose": loose,
                "passage_contexts": contexts(ptext, gold) if gpass else [],
                "clean_contexts": contexts(clean, gold) if gclean else [],
            })
        minp = min(rank_passage) if rank_passage else None
        minc = min(rank_clean) if rank_clean else None
        min_any = min([x for x in (minp, minc) if x is not None], default=None)
        rec = {
            "id": rid, "gold": gold, "final_query": q,
            "n_hits": len(hits), "fetched": fetched,
            "first_gold_passage_rank": minp, "first_gold_clean_rank": minc,
            "first_gold_rank": min_any,
            "gold_top4": bool(min_any is not None and min_any <= 4),
            "gold_top10": bool(min_any is not None),
            "loose_only_ranks": sorted(rank_loose),
            "passage_hits": {str(k): v for k, v in rank_passage.items()},
            "clean_hits": {str(k): v for k, v in rank_clean.items()},
            "hits": rank_rows,
        }
        out_rows.append(rec)
        print("%s q=%r hits=%d fetched=%d gold_passage@=%s gold_clean@=%s loose_only=%s top4=%s top10=%s"
              % (rid, q[:60], len(hits), fetched,
                 minp, minc, sorted(rank_loose)[:5], rec["gold_top4"], rec["gold_top10"]), flush=True)

    summary = {
        "n": len(out_rows),
        "gold_top4": sum(1 for r in out_rows if r["gold_top4"]),
        "gold_top10": sum(1 for r in out_rows if r["gold_top10"]),
        "ids_top4": [r["id"] for r in out_rows if r["gold_top4"]],
        "ids_top10": [r["id"] for r in out_rows if r["gold_top10"]],
        "first_rank_dist": {str(r["id"]): r["first_gold_rank"] for r in out_rows},
    }
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": out_rows}, indent=2))
    print("SUMMARY", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
