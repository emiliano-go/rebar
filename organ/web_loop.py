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
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional

from core_py import observe
from organ import web_find, web_kind
from organ.grounded.evidence import missing_anchors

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
        self.order: List = []               # every sentence, in the order its page states them
        self.asked: Optional[tuple] = None  # the sentences last judged

    def note(self, step: str, reason: str, outcome: str, **extra) -> None:
        now = round(time.time() - self.t0, 2)
        record = {"step": step, "reason": reason, "outcome": outcome, "searches": self.searches,
                  "pages": self.pages, "seconds": now,
                  "took": round(now - (self.steps[-1]["seconds"] if self.steps else 0.0), 2), **extra}
        self.steps.append(record)
        said = ("queries", "shown", "why", "error", "errors", "reason")     # words from outside
        observe.emit("debug", "web", part="web", text={k: record[k] for k in said if k in record},
                     **{k: v for k, v in record.items() if k not in said})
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
        self.order += new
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

    def around(self, passages: List) -> List:
        """Each passage with the sentence before and after it on its page."""
        out = []
        for p in passages:
            at = next((i for i, other in enumerate(self.order) if other is p), None)
            if at is None:
                out.append([p])
                continue
            out.append([o for o in self.order[max(0, at - 1):at + 2] if o.url == p.url])
        return out

    def judged(self, judge: Callable, top: List):
        """The inner loop: the same sentences, read another way before the try is given up.
        -> (the accepted answer or None, the sentences it was read from)."""
        def way(name, passages, read):
            verdict = judge(self.question, passages) or {}
            answer = verdict if verdict and verdict.get("status") != "abstain" else None
            self.note("judge", "%d passages" % len(passages), "accepted" if answer else "refused",
                      way=name, rank=self.rank_seconds, why=verdict.get("why"),
                      shown=[{"text": p.text, "source": p.title or p.url, "url": p.url} for p in passages])
            return answer, (verdict.get("why") or {}).get("stage"), read

        def on_subject(passages):
            return [p for p in passages
                    if not missing_anchors(self.question, (p.title or p.url) + "\n" + p.text)]

        answer, stage, read = way("alone", top, top)
        off = stage == "subject"
        if not answer and off:                  # it quoted something else: without those
            kept = on_subject(top)
            if kept and len(kept) < len(top):
                answer, stage, read = way("on subject", kept, kept)
        if not answer:
            near = self.around(top)
            wide = [replace(p, text=" ".join(o.text for o in group)) for p, group in zip(top, near)]
            keep = [i for i, p in enumerate(wide) if not off or p in on_subject(wide)]
            if keep and any(len(near[i]) > 1 for i in keep):
                # quoted sentences are matched to their page one by one, so hand those back
                lines = list({id(o): o for i in keep for o in near[i]}.values())
                answer, stage, read = way("in context", [wide[i] for i in keep], lines)
        return answer, read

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
    """Every try, one after another. The big loop makes them one at a time with `start` and `step`."""
    state = start(question, budget, journal)
    while True:
        got = step(state, judge)
        if got.status != "again":
            return got


def start(question: str, budget: Optional[dict] = None,
          journal: Optional[Callable[[dict], None]] = None) -> _Run:
    return _Run(question, {**DEFAULT_BUDGET, **(budget or {})}, journal)


def step(state: _Run, judge: Optional[Callable] = None) -> WebResult:
    """One try: gather until there is something new to judge, and judge it. "again" means the
    answer was refused and there is still budget; the next try looks further."""
    try:
        return _step(state, judge or _judge)
    except web_find.Unreachable as exc:     # no engine answers: the run ends and says so
        state.note("search", "no engine answered", "failed", error=str(exc))
        return WebResult("failed", reason="web_unreachable", steps=state.steps)


def _step(state: _Run, judge: Callable) -> WebResult:
    question = state.question
    if not state.queries:
        if not state.search(web_find.query_variants(question), "question"):
            return WebResult("failed", reason="no_results", steps=state.steps)
        state.read("first sites", web_find.MAX_PAGES)
    elif not state.next_round():
        return _end(state)
    while True:
        top = state.top()
        seen = tuple(p.text for p in top)
        # sentences already refused are not asked about again; a name no page mentions is not answered
        if top and seen != state.asked and not state.missing():
            state.asked = seen
            answer, read = state.judged(judge, top)
            if answer:
                return WebResult("answered", answer, read, "", state.steps)
            if state.spent():
                return _end(state)
            return WebResult("again", steps=state.steps)
        if state.spent() or not state.next_round():
            return _end(state)


def _end(state: _Run) -> WebResult:
    spent = state.spent()
    reason = "budget_" + spent if spent else "entity_missing" if state.missing() else "no_answer_in_sources"
    return WebResult("failed", None, state.passages[:TOP], reason, state.steps)
