"""The web loop: one question in, a quoted answer or the reason there is none.

    run(question, budget=None, journal=None, judge=None) -> WebResult
      WebResult.status    "answered" | "failed"
      WebResult.answer    the judge's quoted answer (dict) when answered
      WebResult.passages  the verbatim page sentences the judge was shown last
      WebResult.reason    why it failed ("" when answered)
      WebResult.steps     [dict(step, reason, outcome, ...)], one per move, also sent to journal

Code does what code can decide: search, read, split, rank lexically, and choose where to look next
from what is still missing. Whether the sentences answer the question is judged by the neural
models alone (a cross-encoder orders them; organ.grounded's reader, ranker and checker accept and
quote them). Each round adds material and asks the judge again. Nothing is written by a model.

    where to look next, in order, while the judge says no:
      a named subject is in no page yet   -> search for the names
      the passages point at another name  -> second hop: search for it with the question's words
      results still unread                -> read the next sites
      otherwise                           -> search again in other words
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from organ import web_find, web_kind

DEFAULT_BUDGET = {"searches": 8, "pages": 18, "seconds": 90.0}     # dev answers all came within 15 pages
TOP = 5             # passages the judge sees
LEADS = 12          # opening sentences of pages about the subject that are ranked whatever their words


@dataclass
class WebResult:
    status: str
    answer: Optional[dict] = None
    passages: List = field(default_factory=list)
    reason: str = ""
    steps: List[dict] = field(default_factory=list)


def _judge(question: str, passages: List) -> Optional[dict]:
    from organ.grounded import engine

    out = engine.from_spans(question, [(p.text, p.title or p.url) for p in passages])
    return out


class _Run:
    def __init__(self, question: str, budget: dict, journal: Optional[Callable]) -> None:
        self.question, self.budget, self.journal = question, budget, journal
        self.t0 = time.time()
        self.terms = web_find.content_terms(question)
        self.names = web_find.proper_terms(question) + web_find.YEAR_RE.findall(question)
        self.rows: List[dict] = []
        self.domains: set = set()
        self.passages: List = []
        self.words: set = set()
        self.steps: List[dict] = []
        self.queries: set = set()
        self.searches = self.pages = 0

    def note(self, step: str, reason: str, outcome: str, **extra) -> None:
        now = round(time.time() - self.t0, 2)
        record = {"step": step, "reason": reason, "outcome": outcome, "searches": self.searches,
                  "pages": self.pages, "seconds": now,
                  "took": round(now - (self.steps[-1]["seconds"] if self.steps else 0.0), 2), **extra}
        self.steps.append(record)
        if self.journal:
            self.journal(record)

    def spent(self) -> Optional[str]:
        if time.time() - self.t0 >= self.budget["seconds"]:
            return "seconds"
        return "pages" if self.pages >= self.budget["pages"] else None

    def missing(self) -> List[str]:
        """Names the question states that no page read so far mentions."""
        return [n for n in self.names if not all(t in self.words for t in web_find.TOKEN_RE.findall(n))]

    def search(self, queries: List[str], reason: str) -> bool:
        queries = [q for q in queries if q and q not in self.queries]
        if not queries or self.searches + len(queries) > self.budget["searches"]:
            return False
        self.queries.update(queries)
        self.searches += len(queries)
        diag: dict = {}
        timeout = float(os.environ.get("REBAR_SEARCH_TIMEOUT", "8"))
        rows = web_find.search_all(queries, timeout, diag)      # raises when no engine answers
        unread = [r for r in rows if web_find.registrable(r["url"]) not in self.domains]
        self.rows = unread + self.rows          # what was just asked for is read first
        self.note("search", reason, "ok", queries=queries, hits=len(rows), errors=diag.get("engine_errors"))
        return bool(unread)

    def read(self, reason: str, limit: int) -> bool:
        limit = min(limit, self.budget["pages"] - self.pages)
        if limit <= 0 or not any(web_find.registrable(r["url"]) not in self.domains for r in self.rows):
            return False
        diag: dict = {}
        pages = web_find.fetch_pages(self.rows, limit, self.domains, diag)
        self.pages += len(pages)
        new = [s for page in pages for s in web_find.to_sentences(page)]
        for passage in new:
            self.words.update(web_find.TOKEN_RE.findall((passage.title + " " + passage.text).lower()))
        self.passages += new
        self.note("read", reason, "ok" if new else "nothing_read", sites=len(pages), sentences=len(new))
        return bool(new)

    def top(self) -> List:
        started = time.time()
        web_find.bm25_scores(self.passages, self.terms, self.terms, self.question)
        self.passages = web_find._dedupe(self.passages)
        able = [p for p in self.passages if web_kind.can_answer(self.question, p.text, p.title)]
        # a page about the subject states the main facts first, often in other words than asked
        # ("a novel by" for "who wrote"), so word overlap alone would not bring them forward
        subject = [t for n in self.names or self.terms for t in web_find.TOKEN_RE.findall(n)]
        leads = [p for p in able if p.lead and subject
                 and set(subject) <= set(web_find.TOKEN_RE.findall(p.title.lower()))][:LEADS]
        ranked = leads + [p for p in able if p not in leads]
        web_find._ce_rerank(ranked, self.question, {}, web_find.CE_CANDIDATES + len(leads))
        # kept in the judge's order: the second hop reads the best passages from the front
        self.passages = ranked + [p for p in self.passages if p not in able]
        self.rank_seconds = round(time.time() - started, 2)     # of the judge step's time
        return ranked[:TOP]

    def next_round(self) -> bool:
        """Get more material, chosen by what is missing. False when there is nowhere left to look."""
        missing = self.missing()
        if missing and self.search([" ".join(missing + self.terms)], "a named subject is in no page"):
            return self.read("pages about it", web_find.MAX_HOP_PAGES)
        if self.read("next sites", web_find.MAX_PAGES):
            return True
        # a name taken from the passages can lead anywhere: only once the question's own results
        # are all read
        entity = web_find.hop_entity(self.passages, self.terms)
        if entity and self.search(["%s %s" % (entity, " ".join(self.terms))], "second hop: " + entity):
            return self.read("second hop pages", web_find.MAX_HOP_PAGES)
        if self.search([" ".join(self.terms), " ".join(self.names)], "other words"):
            return self.read("after other words", web_find.MAX_PAGES)
        return False


def run(question: str, budget: Optional[dict] = None, journal: Optional[Callable[[dict], None]] = None,
        judge: Optional[Callable[[str, List], Optional[dict]]] = None) -> WebResult:
    state = _Run(question, {**DEFAULT_BUDGET, **(budget or {})}, journal)
    try:
        return _look(state, judge or _judge)
    except web_find.Unreachable as exc:     # no engine answers: the run ends and says so
        state.note("search", "no engine answered", "failed", error=str(exc))
        return WebResult("failed", reason="web_unreachable", steps=state.steps)


def _look(state: _Run, judge: Callable[[str, List], Optional[dict]]) -> WebResult:
    question = state.question
    if not state.search(web_find.query_variants(question), "question"):
        return WebResult("failed", reason="no_results", steps=state.steps)
    state.read("first sites", web_find.MAX_PAGES)
    asked: Optional[tuple] = None
    while True:
        top = state.top()
        seen = tuple(p.text for p in top)
        # sentences already refused are not asked about again; a name no page mentions is not answered
        if top and seen != asked and not state.missing():
            asked = seen
            verdict = judge(question, top) or {}
            answer = verdict if verdict and verdict.get("status") != "abstain" else None
            state.note("judge", "%d passages" % len(top), "accepted" if answer else "refused",
                       rank=state.rank_seconds, why=verdict.get("why"),
                       shown=[{"text": p.text, "source": p.title or p.url, "url": p.url} for p in top])
            if answer:
                return WebResult("answered", answer, top, "", state.steps)
        spent = state.spent()
        if spent or not state.next_round():
            break
    reason = "budget_" + spent if spent else "entity_missing" if state.missing() else "no_answer_in_sources"
    return WebResult("failed", None, state.passages[:TOP], reason, state.steps)
