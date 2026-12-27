"""Deterministic hygiene for intermediate hop answers and subquestions.

No trained parameters, no BFCL data: general text rules only.  Enabled by
``REBAR_WEB_HOP_HYGIENE=1`` (default 1; =0 disables).

Rules (intermediate hops only; final question/formatting untouched):
  * title wrappers ("X - Wikipedia", "X | Site") are stripped, not rejected;
  * empty / junk tokens / mid-word reader spans are rejected;
  * list-like spans are rejected for single-entity kinds;
  * nationality adjectives are rejected for entity kinds unless the question
    explicitly asks nationality/citizenship;
  * plan-echo spans (the relation noun itself) are rejected;
  * duplicate template subquestions ("Which X of the X?") fall back to one
    clean template from the last valid entity + noun, else original question.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, Optional, Tuple

_STOP = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "with",
    "by", "and", "or", "that", "this", "these", "those", "it", "its",
    "their", "his", "her", "as",
}

# Site / title suffixes stripped from a candidate before judging it.
_TITLE_SUFFIX_RE = re.compile(
    r"(?is)\s*(?:[-\u2013\u2014|:]\s*)"
    r"(?:wikipedia|wiki|baiduwiki|imdb|youtube|facebook|linkedin|twitter|"
    r"instagram|fandom|britannica|google(?:\s+maps)?|goodreads|genius|"
    r"amazon(?:\.com)?)\s*$")
_DOMAIN_SUFFIX_RE = re.compile(
    r"(?is)\s*[-\u2013\u2014|]\s*[^|]{0,60}\."
    r"(?:com|org|net|edu|gov|io|co\.uk|de|fr|jp|ru)\s*$")
_LIST_SPLIT_RE = re.compile(r"\s*(?:,|;|\band\b|\bor\b)\s*", re.I)
_NATIONALITY_Q_RE = re.compile(r"(?i)\b(?:nationality|citizenship)\b")
_PLURAL_Q_RE = re.compile(
    r"(?i)\b(?:list|name all|which (?:are|were)|what (?:are|were)|"
    r"all (?:the|of)|how many)\b")
_WS_RE = re.compile(r"\s+")


def _norm(text: Any) -> str:
    return _WS_RE.sub(" ", str(text or "").strip())


def strip_title_wrapper(text: str) -> Tuple[str, bool]:
    s = _norm(text)
    changed = False
    for rx in (_TITLE_SUFFIX_RE, _DOMAIN_SUFFIX_RE):
        m = rx.search(s)
        if m and m.start() > 0:
            head = s[:m.start()].strip(" \t-–—|,;:")
            if head:
                s = head
                changed = True
    s = s.strip(" \"'`“”‘’")
    return s, changed


def _is_midword(answer: str, context: str) -> bool:
    """True when every occurrence of answer inside context is inside a word."""
    a = answer.lower()
    c = context.lower()
    if not a or not c:
        return False
    found = False
    i = c.find(a)
    while i >= 0:
        found = True
        before = c[i - 1] if i > 0 else ""
        j = i + len(a)
        after = c[j] if j < len(c) else ""
        if not (before and before.isalnum()) and not (after and after.isalnum()):
            return False
        i = c.find(a, i + 1)
    return found


def check_hop_answer(answer: Any, *, kind: str, noun: str, subq: str,
                     question: str, context: str = "",
                     is_nationality: Callable[[str], bool],
                     junk_re: Any = None,
                     junk_tokens: Any = None) -> Tuple[str, Dict[str, Any]]:
    raw = _norm(answer)
    info: Dict[str, Any] = {"action": "accept", "reason": "", "raw": raw}
    if not raw:
        info.update(action="reject", reject=True, reason="empty")
        return "", info
    text, stripped = strip_title_wrapper(raw)
    if not text:
        info.update(action="reject", reject=True, reason="title_only")
        return "", info
    low = text.lower().strip(" .,;:")
    if not low:
        info.update(action="reject", reject=True, reason="empty_after_clean")
        return "", info
    if (junk_tokens and low in junk_tokens) or (junk_re and junk_re.search(text)):
        info.update(action="reject", reject=True, reason="junk_token")
        return "", info
    if context and _is_midword(low, context) and kind not in ("number", "date"):
        info.update(action="reject", reject=True, reason="midword_truncation")
        return "", info
    noun_low = _norm(noun).lower()
    if noun_low and len(low) >= 3 and (
            low == noun_low or low in noun_low):
        info.update(action="reject", reject=True, reason="plan_echo")
        return "", info
    if kind not in ("number", "date") and not _PLURAL_Q_RE.search(question or ""):
        items = [x for x in _LIST_SPLIT_RE.split(low) if x.strip()]
        if len(items) >= 3:
            info.update(action="reject", reject=True, reason="list_answer")
            return "", info
    if (is_nationality(low) and kind in ("place", "person", "org", "name")
            and not _NATIONALITY_Q_RE.search(
                (question or "") + " " + (subq or ""))):
        info.update(action="reject", reject=True, reason="nationality_for_kind")
        return "", info
    if stripped:
        info.update(action="stripped", reason="title_wrapper")
    return text, info


def fallback_question(kind: str, noun: str, last_entity: str,
                      question: str) -> str:
    noun = _norm(noun) or "entity"
    ent = _norm(last_entity)
    if not ent:
        return _norm(question)
    if kind == "person":
        return "Who is the %s of %s?" % (noun, ent)
    if kind == "place":
        return "Where is %s located?" % ent
    if kind == "org":
        return "Which %s is %s?" % (noun, ent)
    if kind == "number":
        return "How many %s does %s have?" % (noun, ent)
    if kind == "date":
        return "When was %s founded?" % ent
    if kind == "money":
        return "How much is %s?" % ent
    return "What is the %s of %s?" % (noun, ent)


def check_subquestion(subq: Any, *, kind: str, noun: str,
                      last_entity: str, question: str
                      ) -> Tuple[str, Dict[str, Any]]:
    """Catch degenerate template output before any search is issued."""
    s = _norm(subq)
    info: Dict[str, Any] = {"action": "accept", "reason": "", "raw": s}
    if not s:
        info.update(action="fallback", reason="empty")
        return fallback_question(kind, noun, last_entity, question), info
    toks = [w for w in re.findall(r"[a-z0-9]+", s.lower())
            if w not in _STOP]
    noun_toks = [w for w in re.findall(r"[a-z0-9]+", _norm(noun).lower())
                 if w not in _STOP]
    dup = {w for w in toks if toks.count(w) > 1}
    dup_count = sum(1 for w in toks if w in dup)
    # Degenerate template output repeats the noun and has almost nothing
    # else ("Which university of the university?").  Legitimate phrases such
    # as "Which album won Album of the Year ...?" repeat a word among many
    # others and must pass through unchanged.
    degenerate = bool(dup) and len(toks) <= 6 and dup_count >= 2
    reason = ""
    if degenerate and (dup & set(noun_toks)):
        reason = "duplicate_noun"
    elif degenerate and not last_entity:
        reason = "duplicate_content"
    if reason:
        fb = fallback_question(kind, noun, last_entity, question)
        info.update(action="fallback", reason=reason, fallback=fb)
        return fb, info
    return s, info
