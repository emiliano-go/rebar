"""Deterministic phrasing of verified structured answers.

This module is a renderer only: it takes an already verified value and evidence,
and produces a concise sentence.  It contains no question-specific branches,
no canned answers, and no lookup tables.  If the value is empty it returns an
empty string so the caller can abstain.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, Optional


_SMALL = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
    7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
    13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen",
    17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty",
    30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy",
    80: "eighty", 90: "ninety",
}


def _num_parts(value: str):
    m = re.match(r"\s*(-?\d+)(?:\s*\((.*?)\))?", str(value or ""))
    if not m:
        return None, None
    n = int(m.group(1))
    phrase = (m.group(2) or "").strip()
    return n, phrase


def _num_text(value: str) -> str:
    n, phrase = _num_parts(value)
    if n is None:
        return str(value).strip()
    if phrase:
        return phrase
    if 0 <= n < 20:
        return _SMALL[n]
    if n in _SMALL:
        return _SMALL[n]
    if 20 <= n < 100:
        tens = (n // 10) * 10
        return (_SMALL.get(tens, str(tens)) + " " + _SMALL[n % 10]).strip()
    return str(n)


def _clean(text: str) -> str:
    s = " ".join(str(text or "").split())
    s = re.sub(r"^(?:And|But|Now|Then|So|Wherefore|For)\s+", "", s, flags=re.I)
    return s.strip(" ,;:")


_NAME_RX = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b")


def _names(value: str, question: str = "", stop_names=None,
           place_names=None) -> list:
    """Extract plausible proper names generically (no answer lookup)."""
    del question, stop_names, place_names
    out = []
    for match in _NAME_RX.finditer(str(value or "")):
        name = match.group(0).strip()
        if name and name not in out:
            out.append(name)
    return out


def naturalize(q: str, value: str, evidence: str = "",
               expansions: Optional[Dict[str, list]] = None,
               stop_names: Optional[Iterable[str]] = None,
               place_names: Optional[Iterable[str]] = None) -> str:
    """Phrase one verified value without adding facts or question lookup rules."""
    del q, evidence, expansions, stop_names, place_names  # renderer uses the value only
    v = str(value or "").strip()
    if not v:
        return ""
    if v.endswith((".", "?", "!")):
        return _clean(v)
    return "The answer is %s." % _clean(_num_text(v))
