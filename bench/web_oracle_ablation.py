#!/usr/bin/env python3
"""Oracle ceiling ablation for the current IRCoT web reader.

For each BFCL web row this records, per hop, the retrieved passages,
ranked passages, QA candidates, and whether the gold answer is reachable at
each stage.  The resulting report answers where the next 60% has to come
from: retrieval, reranking, candidate generation, or reader synthesis.

Search and page-fetch observations are cached on disk so reruns are
deterministic and cheap.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tool_system"))

import bfcl_v4_official as V4  # noqa: E402
from organ import web_ircot, web_research  # noqa: E402
from organ.web_cache import WebCache  # noqa: E402
from organ.web_reasoning import candidates_for  # noqa: E402


class RecordingQA(web_ircot.ExtractiveQAReader):
    """Collect all per-context QA spans, not only the selected best one."""

    def __init__(self) -> None:
        super().__init__()
        self.last_candidates: List[Dict[str, Any]] = []

    def answer(self, question: str, passages: List[Any]
               ) -> Optional[Dict[str, Any]]:
        self.last_candidates = []
        if not passages or not self._ensure():
            return None
        best: Optional[Dict[str, Any]] = None
        contexts = self._contexts(passages, question)
        try:
            spans = self._spans(question, [text for text, _ in contexts])
        except Exception:
            spans = []
        for idx, (context, passage) in enumerate(contexts):
            pair = spans[idx] if idx < len(spans) else None
            if pair is None:
                continue
            answer, score = pair
            if not answer:
                continue
            self.last_candidates.append({
                "answer": answer,
                "score": score,
                "url": passage.url,
                "title": passage.title,
                "passage": passage,
            })
            if score < self.min_margin or len(answer.split()) > 12:
                continue
            if best is None or score > best["score"]:
                best = {
                    "answer": answer,
                    "score": score,
                    "passage": passage,
                    "context": context,
                }
        return best


class OracleCollector:
    def __init__(self, qa: RecordingQA, gold: List[str],
                 checker: Any) -> None:
        self.qa = qa
        self.gold = list(gold or [])
        self.checker = checker
        self.events: List[Dict[str, Any]] = []
        self.final_event: Dict[str, Any] = {}

    def _valid(self, text: str) -> bool:
        if not text or not self.gold:
            return False
        try:
            return bool(self.checker(text, self.gold).get("valid"))
        except Exception:
            return False

    @staticmethod
    def _passage_text(p: Any) -> str:
        title = getattr(p, "title", "") or ""
        text = getattr(p, "text", "") or ""
        return (title + ". " + text).strip()

    def _candidate_values(self, ev: Dict[str, Any]) -> List[str]:
        vals: List[str] = []
        for c in getattr(self.qa, "last_candidates", []):
            a = str(c.get("answer") or "").strip()
            if a:
                vals.append(a)
        if ev.get("role") == "final":
            ranked = ev.get("ranked") or []
            kind = ev.get("expected") or ""
            try:
                for cand in candidates_for(
                        ranked, kind, question=ev.get("subquestion"),
                        target_hop=None)[:30]:
                    if getattr(cand, "value", ""):
                        vals.append(str(cand.value))
            except Exception:
                pass
            # The production final answer may expand a surname or repair a
            # place order.  Include those normalized forms in the oracle so we
            # measure the selector ceiling, not the current post-processor.
            extra = []
            for value in list(vals):
                if kind == "person":
                    try:
                        extra.append(web_ircot._expand_single_name(
                            value, ranked))
                    except Exception:
                        pass
                elif kind == "place":
                    try:
                        extra.append(web_ircot._normalize_place_answer(
                            value, ranked))
                    except Exception:
                        pass
            vals.extend(extra)
        seen = set()
        out = []
        for v in vals:
            key = " ".join(v.lower().split())
            if key and key not in seen:
                seen.add(key)
                out.append(v)
        return out

    def handle(self, ev: Dict[str, Any]) -> None:
        passages = list(ev.get("passages") or [])
        ranked = list(ev.get("ranked") or [])
        passage_hit = any(self._valid(self._passage_text(p))
                          for p in passages)
        ranked_hits = [any(self._valid(self._passage_text(p))
                           for p in ranked[:k])
                       for k in (1, 3, 8)]
        cand_values = self._candidate_values(ev)
        cand_hit = any(self._valid(v) for v in cand_values)
        rec = {
            "role": ev.get("role"),
            "hop": ev.get("hop"),
            "subquestion": ev.get("subquestion"),
            "query": ev.get("query"),
            "expected": ev.get("expected"),
            "answer": ev.get("answer") or "",
            "score": ev.get("score"),
            "n_passages": len(passages),
            "n_ranked": len(ranked),
            "n_candidates": len(cand_values),
            "passage_hit": passage_hit,
            "ranked_top1": ranked_hits[0],
            "ranked_top3": ranked_hits[1],
            "ranked_top8": ranked_hits[2],
            "candidate_hit": cand_hit,
        }
        if ev.get("hygiene"):
            rec["hygiene"] = ev.get("hygiene")
        if ev.get("template"):
            rec["template"] = ev.get("template")
        self.events.append(rec)
        if ev.get("final"):
            self.final_event = rec

    def report(self) -> Dict[str, Any]:
        final = self.final_event
        any_passage = any(e["passage_hit"] for e in self.events)
        any_candidate = any(e["candidate_hit"] for e in self.events)
        first_passage = next((e["hop"] for e in self.events
                              if e["passage_hit"]), None)
        first_candidate = next((e["hop"] for e in self.events
                                if e["candidate_hit"]), None)
        return {
            "passage_any": any_passage,
            "passage_final": bool(final.get("passage_hit")),
            "ranked_top1_final": bool(final.get("ranked_top1")),
            "ranked_top3_final": bool(final.get("ranked_top3")),
            "ranked_top8_final": bool(final.get("ranked_top8")),
            "candidate_final": bool(final.get("candidate_hit")),
            "candidate_any": any_candidate,
            "first_passage_hop": first_passage,
            "first_candidate_hop": first_candidate,
            "n_events": len(self.events),
            "events": self.events,
        }


def _setup() -> None:
    V4.V3._prepare_bfcl()
    V4.install_v4_checker_shims()
    V4.V3._setup_work()
    from bfcl_isolation import snapshot_mock_defaults
    snapshot_mock_defaults()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", choices=("base", "no_snippet", "both"),
                    default="base")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--forced-final", default="",
        help="JSON list of {category,id,final_question}; skip the planner "
             "and run only the final search/read step with the given question.")
    args = ap.parse_args()

    _setup()
    cache = WebCache(os.environ.get(
        "REBAR_WEB_CACHE_DIR", str(ROOT / "bench" / "web_cache")))
    timeout_s = float(os.environ.get("BFCL_WEB_TIMEOUT", "8"))
    max_pages = int(os.environ.get("BFCL_WEB_MAX_PAGES", "4"))
    max_hops = int(os.environ.get("BFCL_WEB_MAX_HOPS", "3"))
    qa = RecordingQA()
    checker = V4._official_agentic_checker()
    rows: List[Dict[str, Any]] = []
    cats = {
        "base": "web_search_base",
        "no_snippet": "web_search_no_snippet",
    }
    chosen = ["base", "no_snippet"] if args.category == "both" else [args.category]
    forced = None
    if args.forced_final:
        forced_rows = json.loads(
            Path(args.forced_final).read_text(encoding="utf-8"))
        forced = {(x["category"], x["id"]): x["final_question"]
                  for x in forced_rows}
    for cat_key in chosen:
        category = cats[cat_key]
        snippet_mode = category == "web_search_base"
        entries = V4.load_instances(V4.dataset_path(category, V4.data_dir()))
        possible = V4.load_possible_list(category, V4.data_dir())
        end = args.end or len(entries)
        for idx, entry in enumerate(entries[args.start:end], args.start):
            question = V4.V3.user_text(entry)
            gold = possible[idx] if idx < len(possible) else []

            def search(q: str, t: float) -> List[Dict[str, Any]]:
                return cache.search(
                    q, snippet_mode, t,
                    lambda: V4.local_web_search(
                        q, timeout_s=t, snippets=snippet_mode))

            if snippet_mode:
                fetch = None
            else:
                def fetch(url: str, t: float) -> str:
                    return cache.fetch(
                        url, t,
                        lambda: web_research._fetch_page_html(url, t))

            oracle = OracleCollector(qa, gold, checker)
            result: Dict[str, Any]
            error = ""
            if forced is not None:
                final_question = forced.get((category, entry["id"]))
                if not final_question:
                    continue
                try:
                    hits = list(search(final_question, timeout_s) or [])
                    passages = web_ircot._collect_ircot(
                        hits, 1, max_pages, fetch, timeout_s)
                    ranked = web_ircot.rank_passages(
                        passages, final_question, "name")[:8]
                    got = qa.answer(
                        final_question,
                        web_ircot._reader_passages(ranked, passages))
                    oracle.handle({
                        "role": "final", "hop": 1,
                        "subquestion": final_question,
                        "query": final_question, "expected": "name",
                        "target": "", "passages": passages,
                        "ranked": ranked, "answer": (got or {}).get("answer") or "",
                        "score": (got or {}).get("score"), "final": True,
                    })
                    result = {"answer": (got or {}).get("answer") or "",
                              "value": (got or {}).get("answer") or "",
                              "final_question": final_question,
                              "final_query": final_question}
                except Exception as exc:
                    error = "%s: %s" % (type(exc).__name__, exc)
                    result = {}
            else:
                try:
                    result = web_ircot.run_web_reasoning_ircot(
                        question, search_fn=search, fetch_fn=fetch,
                        max_pages=max_pages, timeout_s=timeout_s,
                        max_hops=max_hops, qa=qa, trace=oracle.handle)
                except Exception as exc:
                    error = "%s: %s" % (type(exc).__name__, exc)
                    result = {}
            answer = str(result.get("answer") or "")
            value = str(result.get("value") or "")
            primary_ok = bool(answer) and bool(checker(answer, gold).get("valid"))
            official_ok = bool(value) and bool(checker(value, gold).get("valid"))
            row = {
                "id": entry["id"],
                "category": category,
                "question": question,
                "gold": gold,
                "answer": answer,
                "empty": not bool(answer),
                "primary_valid": primary_ok,
                "official_valid": official_ok,
                "reason": result.get("reason") or error,
                "final_question": result.get("final_question") or "",
                "final_query": result.get("final_query") or "",
                "n_hops": next((e["hop"] for e in reversed(oracle.events)
                                if e.get("role") == "final"), None),
            }
            row.update(oracle.report())
            rows.append(row)
            print("%s %s primary=%s passage=%s cand=%s"
                  % (category, entry["id"], primary_ok,
                     row.get("passage_any"), row.get("candidate_final")),
                  flush=True)

    def pct(key: str) -> float:
        return 100.0 * sum(bool(r.get(key)) for r in rows) / max(1, len(rows))

    summary = {
        "n": len(rows),
        "primary": pct("primary_valid"),
        "official": pct("official_valid"),
        "empty": pct("empty"),
        "passage_any": pct("passage_any"),
        "passage_final": pct("passage_final"),
        "ranked_top1_final": pct("ranked_top1_final"),
        "ranked_top3_final": pct("ranked_top3_final"),
        "ranked_top8_final": pct("ranked_top8_final"),
        "candidate_final": pct("candidate_final"),
        "candidate_any": pct("candidate_any"),
    }
    payload = {
        "category": args.category,
        "start": args.start,
        "end": args.end,
        "summary": summary,
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("WROTE", out, json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
