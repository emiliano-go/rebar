"""Questions about when: which of two things came first, and how far apart two things are.

Finding where each thing was said is the model's job (many looks). The date of a thing is the
date of the text around it, moved by what the sentence itself says ("yesterday", "last
Saturday", "on 14 February"), and the arithmetic is code. It answers only when every thing is
found with a date, and says nothing otherwise.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from organ.internal.looks import Found, look

_STAMP = re.compile(r"\b(\d{4})[/-](\d{2})[/-](\d{2})\b")
_ORDER = re.compile(
    r"\b(?P<word>first|earlier|earliest|later|last|most recently)\b[^,:?]*\??[,:]\s*"
    r"(?P<a>.+?),? or (?P<b>.+?)\?*$", re.IGNORECASE)
_UNIT = r"(?P<unit>days?|weeks?|months?|years?)"
_BETWEEN = re.compile(
    r"\bhow (?:many|much)\s+(?:time\s+)?" + _UNIT + r"\b.*?\b"
    r"between\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)\?*$", re.IGNORECASE)
_WHEN_I = re.compile(
    r"\bhow (?:long|many " + _UNIT + r") (?:had|have) i (?:been )?(?P<a>.+?)\s+when i\s+"
    r"(?P<b>.+?)\?*$", re.IGNORECASE)
_BEFORE = re.compile(
    r"\bhow (?:long|many " + _UNIT + r") did (?:i|it take)\b\s*(?P<a>.+?)\s+before (?:i )?"
    r"(?P<b>.+?)\?*$", re.IGNORECASE)
_AGO = re.compile(r"\bhow many " + _UNIT + r" ago did (?:i|we|the user)\s+(?P<a>.+?)\?*$",
                  re.IGNORECASE)
_NUMBERS = {w: n for n, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve".split(), 1)}
_NUMBERS.update({"a": 1, "an": 1})
_AMOUNT = r"(?P<n>\d{1,3}|" + "|".join(_NUMBERS) + r")"
_SINCE = re.compile(r"\b" + _AMOUNT + r" " + _UNIT + r" ago\b", re.IGNORECASE)
_WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
_LAST_DAY = re.compile(r"\blast (" + "|".join(_WEEKDAYS) + r")\b", re.IGNORECASE)
_MONTHS = ("january february march april may june july august september october november "
           "december").split()
_MONTH = r"(" + "|".join(_MONTHS) + r")"
_MONTH_DAY = re.compile(r"\b" + _MONTH + r" (\d{1,2})(?:st|nd|rd|th)?\b", re.IGNORECASE)
_DAY_MONTH = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)? (?:of )?" + _MONTH + r"\b", re.IGNORECASE)
_SLASH = re.compile(r"\b(\d{1,2})/(\d{1,2})\b")
_HOLIDAYS = {"valentine's day": (2, 14), "christmas day": (12, 25), "new year's day": (1, 1),
             "halloween": (10, 31)}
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


def _past(month: int, day: int, said: date) -> date | None:
    """The last such date on or before `said`: people tell what has happened."""
    for year in (said.year, said.year - 1):
        try:
            found = date(year, month, day)
        except ValueError:
            return None
        if found <= said:
            return found
    return None


def happened(sentence: str, said: date) -> date:
    """When the thing in a sentence happened, told on `said`."""
    low = sentence.lower().replace("\u2019", "'")
    if found := _SINCE.search(low):
        n = _NUMBERS.get(found["n"]) or int(found["n"])
        return said - timedelta(days=round(n * _DAYS[found["unit"].rstrip("s")]))
    if "yesterday" in low:
        return said - timedelta(days=1)
    if found := _LAST_DAY.search(low):
        back = (said.weekday() - _WEEKDAYS.index(found[1])) % 7 or 7
        return said - timedelta(days=back)
    for name, (month, day) in _HOLIDAYS.items():
        if name in low and (got := _past(month, day, said)):
            return got
    for pattern, order in ((_MONTH_DAY, (1, 2)), (_DAY_MONTH, (2, 1))):
        if found := pattern.search(low):
            if got := _past(_MONTHS.index(found[order[0]]) + 1, int(found[order[1]]), said):
                return got
    if found := _SLASH.search(low):
        if got := _past(int(found[1]), int(found[2]), said):
            return got
    if "last week" in low:
        return said - timedelta(days=7)
    if "last month" in low:
        return said - timedelta(days=30)
    return said


def _find(event: str, text: str, reader: Callable[..., list[Found]]) -> tuple[str, date] | None:
    got = reader(event, text, top=1)
    if not got or got[0].score < SURE:
        return None
    said = dated(text, got[0].start)
    return (got[0].text, happened(got[0].text, said)) if said else None


def _count(days: int, unit: str) -> str:
    unit = unit.lower().rstrip("s")
    amount = round(days / _DAYS[unit])
    return f"{amount} {unit}{'' if amount == 1 else 's'}"


def _natural(days: int) -> str:
    """The unit a person would use for "how long"."""
    return "days" if days < 14 else "weeks" if days < 60 else "months" if days < 730 else "years"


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
    for shape in (_BETWEEN, _WHEN_I, _BEFORE):
        if found := shape.search(question):
            got = [_find(found[k], text, reader) for k in ("a", "b")]
            if None in got or got[0][1] == got[1][1]:
                return None
            days = abs((got[1][1] - got[0][1]).days)
            return When(_count(days, found["unit"] or _natural(days)), tuple(got))
    if found := _AGO.search(question):
        got = _find(found["a"], text, reader)
        if got is None:
            return None
        days = ((today or datetime.now().date()) - got[1]).days
        return When(_count(days, found["unit"]), (got,)) if days >= 0 else None
    return None
