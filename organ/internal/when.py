"""Questions about when: which of two things came first, and how far apart two things are.

Finding where each thing was said is the model's job (many looks); the dates come from the
text around it and the arithmetic is code. It answers only when both things are found with
different dates, and says nothing otherwise.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime

from organ.internal.looks import Found, look

_STAMP = re.compile(r"\b(\d{4})[/-](\d{2})[/-](\d{2})\b")
_ORDER = re.compile(
    r"\bwhich\b.*?\b(?P<word>first|earlier|earliest|later|last|most recently)\b.*?[,:]\s*"
    r"(?P<a>.+?),? or (?P<b>.+?)\?*$", re.IGNORECASE)
_BETWEEN = re.compile(
    r"\bhow (?:many|much)\s+(?:time\s+)?(?P<unit>days?|weeks?|months?|years?)\b.*?\b"
    r"(?:between)\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)\?*$", re.IGNORECASE)
_AGO = re.compile(r"\bhow many (?P<unit>days?|weeks?|months?|years?) ago did (?:i|we)\s+"
                  r"(?P<a>.+?)\?*$", re.IGNORECASE)
SURE = 0.0  # a cross-encoder score below this means the thing was not found
_DAYS = {"day": 1, "week": 7, "month": 30.44, "year": 365.25}


@dataclass(frozen=True)
class When:
    text: str
    sources: tuple[tuple[str, date], ...]  # the sentences used and their dates


def dated(text: str, start: int) -> date | None:
    """The last date written before `start`."""
    best = None
    for found in _STAMP.finditer(text, 0, start):
        try:
            best = date(*(int(g) for g in found.groups()))
        except ValueError:
            continue
    return best


def _find(event: str, text: str, reader: Callable[..., list[Found]]) -> tuple[str, date] | None:
    got = reader(event, text, top=1)
    if not got or got[0].score < SURE:
        return None
    when = dated(text, got[0].start)
    return (got[0].text, when) if when else None


def _count(days: int, unit: str) -> str:
    unit = unit.lower().rstrip("s")
    amount = round(days / _DAYS[unit])
    return f"{amount} {unit}{'' if amount == 1 else 's'}"


def answer(question: str, text: str, today: date | None = None,
           reader: Callable[..., list[Found]] = look) -> When | None:
    """The computed answer, or None when the question is not this shape or a part is missing."""
    question = " ".join(question.split())
    if found := _ORDER.search(question):
        sides = [found["a"].strip(" '\""), found["b"].strip(" '\"")]
        got = [_find(s, text, reader) for s in sides]
        if None in got or got[0][1] == got[1][1]:
            return None
        latest = found["word"].lower() in ("later", "last", "most recently")
        pick = max(range(2), key=lambda i: got[i][1].toordinal() * (1 if latest else -1))
        return When(sides[pick], tuple(got))
    if found := _BETWEEN.search(question):
        got = [_find(found[k], text, reader) for k in ("a", "b")]
        if None in got or got[0][1] == got[1][1]:
            return None
        return When(_count(abs((got[1][1] - got[0][1]).days), found["unit"]), tuple(got))
    if found := _AGO.search(question):
        got = _find(found["a"], text, reader)
        if got is None:
            return None
        days = ((today or datetime.now().date()) - got[1]).days
        return When(_count(days, found["unit"]), (got,)) if days >= 0 else None
    return None
