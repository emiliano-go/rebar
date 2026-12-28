"""Serving-time grounding gates for composed answers.

Only deterministic checks live here: a generated answer must keep the short
answer (projection), cite at least one source, and (default on) must not
introduce numbers or name-like tokens that are absent from the packet facts.
Offline metrics (NLI, preference, quote rate) stay in bench/ and never run in
the serving process.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import os
import re
from typing import Any, Dict, List, Tuple

_CITE_RE = re.compile(r"\[S\d+\]")
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*%?")
_CAP_RE = re.compile(r"\b[A-Z][A-Za-z0-9][A-Za-z0-9.&'-]*\b")

# Common sentence-initial or discourse words that are not entities.
_CAP_STOP = frozenset("""
The This That These Those It Its In On At For From By With As A An And But Or
However Also According Based Source Sources Evidence Answer Confidence Caveat Next
Question One Two Three Several Most Many Some Other Another There Their They We
You Your Our Here When Where What Which Who Why How After Before During While
Because Although Though If Then So Thus Therefore Overall Finally First Second
""".split())


def surface_loose(value: str) -> str:
    return " ".join(
        "".join(ch if ch.isalnum() else " " for ch in str(value or "").lower()).split()
    )


def project_short(text: str) -> str:
    """Short answer projected from a verbose grounded answer."""
    from organ.web_answer_generator import project_short as _ps
    return _ps(text)


def citations(text: str) -> List[str]:
    return sorted(set(_CITE_RE.findall(str(text or ""))))


def _corpus(packet: Any) -> str:
    parts = [packet.answer] if getattr(packet, "answer", "") else []
    for ev in getattr(packet, "evidence", []) or []:
        parts.append(str(ev.get("text") or ""))
        parts.append(str(ev.get("title") or ""))
    for src in getattr(packet, "sources", []) or []:
        parts.append(str(src.get("title") or ""))
    return " ".join(parts).lower()


def copy_quote_issue(text: str, packet: Any) -> str:
    """Return a reason when the text introduces a number/name absent from facts."""
    corpus = _corpus(packet)
    if not corpus:
        return "no evidence"
    clean = _CITE_RE.sub(" ", str(text or ""))
    for num in _NUM_RE.findall(clean):
        token = num.rstrip("%")
        if token and token not in corpus and token.replace(",", "") not in corpus:
            return "number not in evidence: %s" % num
    question_words = set(re.findall(r"[a-z0-9]+", str(getattr(packet, "question", "")).lower()))
    for cap in _CAP_RE.findall(clean):
        if cap in _CAP_STOP:
            continue
        low = cap.lower()
        if low in corpus or low in question_words:
            continue
        # allow a plural/possessive form present in the corpus
        if low.rstrip("s") in corpus or low.rstrip("s") in question_words:
            continue
        return "name not in evidence: %s" % cap
    return ""


def generated_ok(text: str, packet: Any) -> Tuple[bool, str]:
    """Projection + citation gate (the legacy web acceptance contract)."""
    if not text or not _CITE_RE.search(text):
        return False, "no citation"
    try:
        projected = project_short(text)
    except Exception:
        _fell_back()
        return False, "projection failed"
    answer = str(getattr(packet, "answer", "") or "")
    if surface_loose(projected) != surface_loose(answer):
        return False, "answer changed"
    if _copy_gate_enabled():
        issue = copy_quote_issue(text, packet)
        if issue:
            return False, issue
    return True, ""


def section_ok(text: str, packet: Any) -> Tuple[bool, str]:
    """Citation + copy gate for a long-document section (no short answer)."""
    if not text or not _CITE_RE.search(text):
        return False, "no citation"
    if _copy_gate_enabled():
        issue = copy_quote_issue(text, packet)
        if issue:
            return False, issue
    return True, ""


def _copy_gate_enabled() -> bool:
    raw = os.environ.get("REBAR_ANSWER_COPY_GATE", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


__all__ = [
    "citations",
    "copy_quote_issue",
    "generated_ok",
    "project_short",
    "section_ok",
    "surface_loose",
]
