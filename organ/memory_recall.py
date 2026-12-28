"""Recall over the user's archive: many candidates, code-side arithmetic, verified or silent.

A memory question ("how many ...", "how much ...", "how long ...", "which came
first ...") was answered from one passage the lexical ranker liked best. Three
failure shapes followed: the wrong passage, a count taken from a passage that
held only some of the matches, and a date comparison done by reading dates off
the wrong session. This module changes the path for those question shapes:

1. Candidates: the archive is searched with the question and, when that yields
   no verified answer, again with a reformulated query. Passages are merged and
   deduplicated on (source, text), so a second search can only add evidence.
2. Dates: every passage keeps the session date its text carries. Ordering
   questions ("first", "last", "before", "after") select by that date, not by
   the order the passages happened to be ranked in.
3. Counts and sums: every candidate is passed to the symbolic aggregation over
   the whole set (dedup inside the aggregator), not to the top few passages.
4. Verification: an answer leaves this module only when the pipeline verifier
   accepted it. Anything else returns None, so the caller's existing path (and
   its own abstention) decides, unchanged.

Advice questions ("recommend", "any tips") do not get an answer here. The
preference statements the archive holds are exposed through
``last_preferences()`` as a clean list for a generator, and the answer path is
left as it was.

Gated by the caller (``REBAR_MEMORY_RECALL=1``); this module itself has no
global effect until called.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

CAP = 40                 # candidate spans per search pass
MAX_REFORMULATIONS = 1   # extra searches after an unverified first pass

_COUNT_RE = re.compile(r"\bhow many\b|\bnumber of\b", re.I)
_SUM_RE = re.compile(r"\bhow much\b|\bin total\b|\btotal\b", re.I)
_DURATION_RE = re.compile(r"\bhow (?:long|many (?:days|weeks|months|years))\b", re.I)
_ORDER_RE = re.compile(
    r"\b(first|earliest|last|latest|most recent(?:ly)?|before|after|previous(?:ly)?)\b", re.I)
_ADVICE_RE = re.compile(
    r"\b(recommend|suggest|any tips|any advice|advice|ideas? for|should i)\b", re.I)
_DATE_RE = re.compile(r"(\d{4})[/-](\d{2})[/-](\d{2})")
_FUNCTION_WORDS = frozenset("""
a an the and or of to in on at for from by with about into over under is are was
were be been being do does did have has had i me my mine we our you your it its
how many much what which who whom whose when where why long ago that this these
those there here can could would should will shall may might must just any all
some so than then as if not no yes tell give show find list please
""".split())

_LAST_PREFS: Dict[str, List[str]] = {}


def intent(question: str) -> Optional[str]:
    """The answer shape a question asks for, from its interrogative form only.

    Returns "count", "sum", "duration", "order", "advice", or None when the
    question is an ordinary lookup that this module does not handle.
    """
    q = str(question or "")
    if _ADVICE_RE.search(q):
        return "advice"
    if _DURATION_RE.search(q):
        return "duration"
    if _COUNT_RE.search(q):
        return "count"
    if _SUM_RE.search(q):
        return "sum"
    if _ORDER_RE.search(q):
        return "order"
    return None


def session_date(text: str) -> Optional[str]:
    """The first YYYY/MM/DD (or YYYY-MM-DD) in a passage, as YYYY-MM-DD."""
    m = _DATE_RE.search(str(text or ""))
    return "%s-%s-%s" % m.groups() if m else None


def reformulate(question: str) -> str:
    """The content words of a question, in order: the second search's query."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", str(question or ""))
    kept = [w for w in words if w.lower() not in _FUNCTION_WORDS]
    return " ".join(kept)


def _merge(base: Sequence[Any], extra: Sequence[Any], cap: int) -> List[Any]:
    seen = {(s.source, s.text) for s in base}
    out = list(base)
    for sp in extra:
        key = (sp.source, sp.text)
        if key in seen:
            continue
        seen.add(key)
        out.append(sp)
    return out[:cap * 2]


def _candidates(ctl: Any, query: str) -> List[Any]:
    from organ.cq_chat_fallback import gather_candidate_spans
    return list(gather_candidate_spans(ctl, query, max_candidates=CAP) or [])


def _backend() -> Any:
    try:
        from organ.cq_core_backend import get_cq_backend
        return get_cq_backend()
    except Exception:
        return None


class _Static:
    def __init__(self, spans: Sequence[Any]):
        self._spans = list(spans)

    def retrieve(self, query: str, limit: int = 20) -> List[Any]:
        return self._spans[:limit]


def _pipeline(spans: Sequence[Any], top_k: int) -> Any:
    from organ.non_generative_pipeline import (LexicalReranker,
                                               ExtractiveSentenceSpanExtractor,
                                               CopyGroundingVerifier,
                                               NonGenerativePipeline)
    cq = _backend()
    return NonGenerativePipeline(
        retriever=_Static(spans),
        reranker=cq or LexicalReranker(),
        extractor=cq or ExtractiveSentenceSpanExtractor(),
        verifier=cq or CopyGroundingVerifier(),
        retrieve_limit=max(1, len(spans)),
        rerank_top_k=max(1, top_k),
    )


def _accepted(res: Any) -> bool:
    return bool(getattr(res, "answered", False)) and bool(
        getattr(getattr(res, "verdict", None), "accepted", False))


def _dated(spans: Sequence[Any]) -> List[Tuple[str, Any]]:
    out = []
    for sp in spans:
        d = session_date(sp.text)
        if d:
            out.append((d, sp))
    return out


def _ordered_pick(kind: str, question: str, spans: Sequence[Any]) -> Optional[Any]:
    """The one passage an ordering question asks for, selected by session date.

    The candidates are ranked first, the top ones that carry a date are kept,
    and the earliest or latest of those is returned. Words that set the
    direction are read from the question, not from a fixed list of answers.
    """
    if not spans:
        return None
    ranked = _pipeline(spans, top_k=min(12, len(spans))).reranker.rerank(
        question, spans, top_k=min(12, len(spans)))
    dated = [(session_date(r.span.text), r.span) for r in ranked]
    dated = [(d, s) for d, s in dated if d]
    if not dated:
        return None
    latest = bool(re.search(r"\b(last|latest|most recent|after)\b", question, re.I))
    pick = max(dated, key=lambda x: x[0]) if latest else min(dated, key=lambda x: x[0])
    return pick[1]


def _record_preferences(question: str, spans: Sequence[Any]) -> None:
    """Expose the user's own preference statements as a list, for a generator."""
    prefs: List[str] = []
    stmt = re.compile(r"\bI\s+(?:really\s+)?(?:like|love|prefer|enjoy|want|need|use)\b", re.I)
    for sp in spans:
        for sent in re.split(r"(?<=[.!?])\s+", sp.text):
            if stmt.search(sent) and sent.strip() not in prefs:
                prefs.append(sent.strip())
    _LAST_PREFS[question] = prefs[:CAP]


def last_preferences(question: str) -> List[str]:
    """The preference statements the last advice question gathered, or []."""
    return list(_LAST_PREFS.get(question, []))


def answer(ctl: Any, question: str, retry: bool = False) -> Optional[Dict[str, Any]]:
    """A verified answer for a memory question, or None to leave it to the caller.

    retry=True is the second search for a question the ordinary path abstained on:
    any question shape is tried, as a lookup over both search passes.
    """
    kind = intent(question)
    if kind is None:
        if not retry:
            return None
        kind = "lookup"
    spans = _candidates(ctl, question)
    if kind == "advice":
        _record_preferences(question, spans)
        if not _LAST_PREFS.get(question):
            alt = _candidates(ctl, reformulate(question))
            _record_preferences(question, _merge(spans, alt, CAP))
        return None

    out: Optional[Dict[str, Any]] = None
    passes = [question]
    if MAX_REFORMULATIONS:
        passes.append(reformulate(question))
    pool: List[Any] = []
    for i, query in enumerate(passes):
        if not query:
            continue
        pool = _merge(pool, spans if i == 0 else _candidates(ctl, query), CAP)
        if kind in ("count", "sum", "duration"):
            res = _pipeline(pool, top_k=len(pool)).run(question)
            if not _accepted(res):
                try:
                    from organ.non_generative_pipeline import (
                        aggregate_over_spans, synthesize_count_or_list)
                    res = synthesize_count_or_list(question, pool) \
                        or aggregate_over_spans(question, pool)
                except Exception:
                    res = None
            if res is not None and _accepted(res):
                out = _result(res, kind, question)
                break
        elif kind == "lookup":
            res = _pipeline(pool, top_k=len(pool)).run(question)
            if _accepted(res):
                out = _result(res, kind, question)
                break
        elif kind == "order":
            picked = _ordered_pick(kind, question, pool)
            if picked is None:
                continue
            res = _pipeline([picked], top_k=1).run(question)
            if _accepted(res):
                out = _result(res, kind, question)
                break
    return out


def _result(res: Any, kind: str, question: str) -> Dict[str, Any]:
    text = res.formatted_answer or res.answer or ""
    return {
        "status": "done", "tool": "docs", "action": "memory_recall",
        "answer": text, "recall_kind": kind,
        "records": [{"value": text}],
        "citations": [sp.source for sp in getattr(res, "citations", ())],
    }


def enabled() -> bool:
    return os.environ.get("REBAR_MEMORY_RECALL", "") == "1"
