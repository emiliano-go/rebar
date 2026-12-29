"""Answer a question explicitly supplied with its context.

Some turns hand the engine a passage and ask a question about it::

    Based on this information:
    <passage>

    Question: <question>
    Give the short final answer.

That is a copy task, not a search task.  The passage is the evidence; the
answer is the shortest span the existing extractive reader can justify, or
no answer at all.  This module owns only the prompt split and citation
cleanup; span selection stays in ``organ.consumer.consumer_span``.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import re
from typing import Optional, Tuple

_PREFIX = re.compile(
    r"^\s*(?:based on (?:this|the) (?:information|passage|text|context)|"
    r"using (?:this|the) (?:information|passage|text|context)|"
    r"given (?:this|the) (?:information|passage|text|context))\s*:?\s*",
    re.I)
_QUESTION = re.compile(r"(?:^|\n)\s*Question\s*:\s*(.+?)\s*$",
                       re.I | re.M)
_SOURCES = re.compile(r"\n\s*\*\*Sources\*\*.*\Z", re.S | re.I)
_CITATION = re.compile(r"\[(?:[A-Za-z_]+)?\d+\]|\[TEXT_\d+\]")
_META = re.compile(
    r"^\s*(?:the answer should be|give the short final answer|"
    r"answer the original question directly|return the short final answer)\b",
    re.I)
_ECHO = re.compile(
    r"^\s*(?:Question\b|Your search results for\b|"
    r"the first planning and reasoning trace\b)", re.I | re.M)


def split_context_prompt(text: str) -> Optional[Tuple[str, str]]:
    """(question, context) for a context-plus-question turn, else None."""
    raw = str(text or "").strip()
    m = _PREFIX.match(raw)
    if not m:
        return None
    rest = raw[m.end():].strip()
    qmatch = _QUESTION.search(rest)
    if not qmatch:
        return None
    question = qmatch.group(1).strip()
    context = rest[:qmatch.start()].strip()
    if not question or not context:
        return None
    return question, context


def _clean_context(context: str) -> str:
    body = _SOURCES.sub("", context)
    lines = []
    for line in body.splitlines():
        if _META.match(line.strip()):
            continue
        lines.append(_CITATION.sub("", line).rstrip())
    return "\n".join(lines).strip()


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def answer_from_context(text: str) -> Optional[dict]:
    """An extractive answer when the turn supplies its own context."""
    split = split_context_prompt(text)
    if split is None:
        return None
    question, context = split
    if _ECHO.search(context):
        return None
    qnorm, cnorm = _norm(question), _norm(context)
    if qnorm and len(qnorm) >= 24 and qnorm in cnorm:
        # The passage is a search-result wrapper that repeats the prompt,
        # not a source answering it.
        return None
    context = _clean_context(context)
    if not context:
        return None
    try:
        minimal_span = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.consumer.consumer_span', 'minimal_span')
    except Exception:
        _fell_back()
        return None
    try:
        answer = minimal_span(question, context)
    except Exception:
        _fell_back()
        answer = None
    if not answer:
        return None
    if re.fullmatch(r"\d{4}", str(answer)) and str(answer) in question:
        # A date copied from the question is a restatement, not an answer to
        # a count/quantity question.
        return None
    return {
        "status": "done",
        "tool": "context",
        "action": "answer",
        "value": answer,
        "source": "provided context",
        "note": "answered from the supplied context",
    }
