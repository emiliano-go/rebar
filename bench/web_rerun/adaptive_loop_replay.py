#!/usr/bin/env python3
"""Engine-agnostic adaptive search-loop replay (Round 24).

For each trace event of the 18 acquisition failures:
  round 1: original subquestion via injected search_fn/fetch_fn (cached gate SERPs)
  gate: typed reader-candidate exists + query-term coverage in result titles/pages
  if gate fails (diagnostic always runs all 3 rounds for upper-bound recall):
  round 2: stripped keyword query
  round 3: stripped query + context entity harvested from round-1 top page
Collect reader spans + search-result title candidates; log per-round query,
gate score, candidates, and gold matches in candidates/passages.

No engine-specific endpoints, no snippets, no LLM.  Base cache is read-only;
new observations go to bench/web_cache_adaptive.
"""
from __future__ import annotations

import argparse, json, os, re, sys, urllib.parse
from pathlib import Path
from typing import Any, Dict, List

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
STOP = set((
    "who what which where when why how is are was were be been being am do does did done "
    "have has had having a an the of to in on at for from by with as that this these those "
    "it its their they them he she his her him and or but if then than so such about into over "
    "after before during under between through out up down off again more most some any each "
    "other own owns owned owneing"
).split())
GOOD_FIRST_WORDS = set()


class LayeredCache:
    def __init__(self, base: WebCache, extra: WebCache):
        self.base = base
        self.extra = extra

    def search(self, query, snippets, timeout, fn):
        key = _key("search", query, bool(snippets), round(float(timeout), 3))
        for c in (self.base, self.extra):
            v = c._read("search", key)
            if v is not None:
                return v
        value = list(fn() or [])
        self.extra._write("search", key, value)
        return value

    def fetch(self, url, timeout, fn):
        key = _key("fetch", url, round(float(timeout), 3))
        for c in (self.base, self.extra):
            v = c._read("fetch", key)
            if v is not None:
                return str(v)
        value = fn()
        self.extra._write("fetch", key, value)
        return value


def keyword_query(q: str) -> str:
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9'’&./-]*", q)
    words = [w for w in toks if w.lower() not in STOP]
    return " ".join(words)[:220] or q[:220]


def pivot_query(q: str) -> str:
    q2 = keyword_query(q)
    q2 = re.sub(r"\bwon\b", "winner", q2, flags=re.I)
    q2 = re.sub(r"\bwin\b", "winner", q2, flags=re.I)
    q2 = re.sub(r"\bcreated\b", "creator", q2, flags=re.I)
    return q2[:220]


def clean_ans(a: Any) -> str:
    a = " ".join(str(a or "").split()).strip(" \t\n.;:,")
    if not a or len(a) > 64 or len(a.split()) > 12:
        return ""
    if "?" in a or a.lower().startswith(("which ", "who ", "what ", "where ", "how ", "when ")):
        return ""
    if "[unk]" in a.lower() or "wikipedia" in a.lower():
        return ""
    return a


def clean_title_candidate(t: str) -> str:
    t = " ".join(str(t or "").split())
    if not t:
        return ""
    # strip common site suffix from search-result titles (engine-agnostic)
    parts = re.split(r"\s+[-|—–]\s+", t)
    t2 = parts[0].strip()
    if len(t2.split()) >= 1 and len(t2) >= 2:
        return clean_ans(t2)
    return ""


def type_ok(ans: str, kind: str) -> bool:
    if not ans:
        return False
    kind = (kind or "").lower()
    if kind in ("date", "year", "number"):
        return bool(re.search(r"\d", ans))
    if kind in ("person", "name", "org", "place"):
        return bool(re.search(r"[A-Za-z]", ans))
    return bool(re.search(r"[A-Za-z0-9]", ans))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "bench" / "web_rerun" / "adaptive_loop_replay.json"))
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

    timeout = 8.0; max_pages = 4
    base_dir = Path(os.environ.get("REBAR_WEB_CACHE_DIR", str(ROOT / "bench" / "web_cache_norm_full")))
    extra_dir = Path(os.environ.get("REBAR_WEB_ADAPTIVE_CACHE", str(ROOT / "bench" / "web_cache_adaptive")))
    cache = LayeredCache(WebCache(base_dir), WebCache(extra_dir))
    from organ.web_ircot import get_qa_reader, _reader_passages, rank_passages, _collect_ircot
    qa = get_qa_reader()
    bodies: Dict[str, str] = {}

    def search(q):
        return list(cache.search(q, False, timeout,
            lambda: V4.local_web_search(q, timeout_s=timeout, snippets=False)) or [])

    def fetch(u, t=None):
        tt = timeout if t is None else float(t)
        s = cache.fetch(u, tt, lambda: web_research._fetch_page_html(u, tt)) or ""
        bodies[u] = s
        return s

    def valid(text, gold):
        if not text or not gold: return False
        try: return bool(checker(str(text), gold).get("valid"))
        except Exception: return False

    def loose(text, gold):
        low = (text or "").lower()
        return any(str(g).lower() in low for g in (gold or []))

    def harvest_context(q: str, ps, ranked) -> str:
        if not ranked:
            return ""
        u = getattr(ranked[0], "url", "") or ""
        raw = bodies.get(u, "")
        if not raw:
            return ""
        txt = web_reasoning._clean_html(raw) if "<" in raw else raw
        qlow = q.lower()
        counts: Dict[str, int] = {}
        for m in re.finditer(r"\b([A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){1,3})\b", txt):
            ph = m.group(1).strip()
            pl = ph.lower()
            if len(ph) < 5 or pl in qlow:
                continue
            if any(w in pl for w in ("wikipedia", "retrieved", "archived", "edit", "jump",
                                     "navigation", "cookie", "privacy", "terms", "search",
                                     "subscribe", "sign in", "log in", "menu")):
                continue
            if ph.split()[0].lower() in ("the", "this", "that", "these", "those", "in", "on",
                                         "at", "for", "from", "by", "with", "as", "after",
                                         "before", "during", "it", "he", "she", "they", "we",
                                         "his", "her", "their"):
                continue
            counts[ph] = counts.get(ph, 0) + 1
        if not counts:
            return ""
        best = sorted(counts.items(), key=lambda kv: (kv[1], len(kv[0].split()), -len(kv[0])), reverse=True)
        return best[0][0]

    out_rows = []
    for rid in IDS:
        entry, gold = by[rid]
        pack = rows_by[rid]
        evs = [e for e in pack.get("events", [])
               if e.get("role") in ("subject", "hop", "final_subject", "final")]
        event_logs = []
        for e in evs:
            base_q = str(e.get("subquestion") or e.get("query") or "").strip()
            if not base_q:
                continue
            kind = str(e.get("expected") or "")
            context = ""
            round_logs = []
            q1 = base_q
            q2 = keyword_query(base_q)
            if not q2 or q2.lower() == q1.lower():
                q2 = pivot_query(base_q)
            seen_queries = set()
            for rnd in (1, 2, 3):
                if rnd == 1:
                    q = q1
                elif rnd == 2:
                    q = q2
                else:
                    if context and context.lower() not in q2.lower():
                        q = (q2 + " " + context)[:240]
                    else:
                        q = pivot_query(q2) or q2
                q = q.rstrip("?").strip()[:240]
                if not q or q.lower() in seen_queries:
                    # make a distinct fallback variant so the round still logs
                    if rnd == 3:
                        q = ((q2 + " " + (context or "facts")) if q2 else base_q)[:240]
                    else:
                        continue
                seen_queries.add(q.lower())
                try:
                    hits = search(q)
                except Exception as exc:
                    hits = []; err = "%s: %s" % (type(exc).__name__, exc)
                else:
                    err = ""
                try:
                    ps = _collect_ircot(hits, 1, max_pages, fetch, timeout)
                except Exception:
                    ps = []
                ranked = rank_passages(ps, q, kind or "plain")[:8] if ps else []
                got = qa.answer(q, _reader_passages(ranked, ps)) if ranked else None
                raw_reader = []
                for c in (getattr(qa, "last_candidates", []) or []):
                    a = clean_ans(c.get("answer"))
                    if not a: continue
                    sc = float(c.get("score") or 0.0)
                    raw_reader.append({"answer": a, "score": round(sc, 4)})
                raw_reader.sort(key=lambda x: x["score"], reverse=True)
                reader_cands = []
                for c in raw_reader:
                    if c["answer"].lower() not in [x["answer"].lower() for x in reader_cands]:
                        reader_cands.append(c)
                    if len(reader_cands) >= 5: break
                title_cands = []
                for i, h in enumerate(hits):
                    t = clean_title_candidate(str(h.get("title") or ""))
                    if t and t.lower() not in [x["answer"].lower() for x in title_cands]:
                        title_cands.append({"answer": t, "rank": i})
                    if len(title_cands) >= 5: break
                # interleaved top-3: reader rank1, title rank1, reader rank2...
                merged = []
                for idx in range(5):
                    for seq in (reader_cands, title_cands):
                        if idx < len(seq):
                            a = seq[idx]["answer"]
                            if a.lower() not in [x.lower() for x in merged]:
                                merged.append(a)
                top3 = merged[:3]
                top_text = " | ".join(str(h.get("title") or "") for h in hits)
                page_text = " ".join(str(getattr(p, "text", "") or "") for p in ranked[:4])
                ktoks = [w.lower() for w in keyword_query(q).split() if len(w) > 1]
                if ktoks:
                    cov = sum(1 for w in ktoks if w in (top_text + " " + page_text).lower()) / float(len(ktoks))
                else:
                    cov = 0.0
                typed = any(type_ok(a, kind) for a in top3)
                gate_close = bool(typed and cov >= 0.4)
                gold_cands_strict = any(valid(a, gold) for a in top3)
                gold_cands_loose = any(loose(a, gold) for a in top3)
                allc = top_text + " " + " ".join(str(getattr(p, "text", "") or "") for p in ps)
                gold_pass_strict = valid(allc, gold)
                gold_pass_loose = loose(allc, gold)
                contexts = []
                if gold_cands_strict or gold_cands_loose or gold_pass_strict:
                    for g in gold:
                        m = re.search(re.escape(str(g)), allc, re.I)
                        if m:
                            contexts.append(" ".join(allc[max(0, m.start()-80):m.start()+120].split()))
                            if len(contexts) >= 2: break
                rlog = {
                    "round": rnd, "query": q, "hits": len(hits), "passages": len(ps),
                    "coverage": round(cov, 3), "typed": typed, "gate_close": gate_close,
                    "reader_candidates": reader_cands[:5], "title_candidates": title_cands[:5],
                    "top3": top3, "gold_in_candidates_strict": gold_cands_strict,
                    "gold_in_candidates_loose": gold_cands_loose,
                    "gold_in_passages_strict": gold_pass_strict,
                    "gold_in_passages_loose": gold_pass_loose, "gold_contexts": contexts,
                    "error": err,
                }
                round_logs.append(rlog)
                if rnd == 1:
                    context = harvest_context(base_q, ps, ranked)
                print("%s %s r%d q=%r reader=%s titles=%s cov=%.2f close=%s goldC=%s goldP=%s ctx=%r"
                      % (rid, e.get("role"), rnd, q[:65],
                         [x["answer"] for x in reader_cands[:3]],
                         [x["answer"] for x in title_cands[:3]], cov, gate_close,
                         gold_cands_strict or gold_cands_loose,
                         gold_pass_strict or gold_pass_loose, context), flush=True)
            event_logs.append({
                "role": e.get("role"), "expected": kind, "base_subquestion": base_q,
                "base_answer": e.get("answer") or "", "context_entity": context,
                "rounds": round_logs,
            })
        out_rows.append({"id": rid, "gold": gold, "events": event_logs})

    summary = {
        "n": len(out_rows),
        "rows_with_gold_in_candidates_strict": [r["id"] for r in out_rows if any(x["gold_in_candidates_strict"] for ev in r["events"] for x in ev["rounds"])],
        "rows_with_gold_in_candidates_loose": [r["id"] for r in out_rows if any(x["gold_in_candidates_loose"] for ev in r["events"] for x in ev["rounds"])],
        "rows_with_gold_in_passages_strict": [r["id"] for r in out_rows if any(x["gold_in_passages_strict"] for ev in r["events"] for x in ev["rounds"])],
    }
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": out_rows}, indent=2))
    print("SUMMARY", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
