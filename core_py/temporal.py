"""Date expressions read in one place: relative offsets, spans, anchors.

The extractor's ex_date answers "which day is this sentence about" and has
grown one shape at a time: ISO dates, day-first numerics, month names, then
"next <weekday>" and the week table. Each shape was correct alone, and the
shapes composed wrongly together: "day after tomorrow" contains "tomorrow",
so the week table answered it as tomorrow - one day early - and nothing in
the code was wrong in a way a reader could see, because the wrong answer came
from the *order* of two right answers.

This module is the ordering rule stated once: a longer, more specific
expression wins over the word inside it, and a span ("from Monday to
Wednesday") is a span rather than its first endpoint. It returns a small plain
dict, so both the engine and a suite can read it without an engine:

    {"kind": "day", "date": "2026-12-20"}
    {"kind": "range", "start": "2026-12-21", "end": "2026-12-23"}
    None when the sentence carries no day expression this module owns.

Deliberately not here: month-name dates, ISO dates and bare weekday names.
Those already have one owner in the extractor, and a second reading of them
would be a second opinion, not a generalisation. What this adds is the
composition the extractor never had - offsets from other words, spans, and an
offset anchored to a named day - and it only speaks when it recognises one.
"""
import datetime as _dt
import re

#: Number words people write in a date phrase. Small and closed on purpose:
#: a date offset is a short count, and anything past twelve is written as a
#: figure in every sentence that has ever meant one.
_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
        "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
        "twelve": 12, "a": 1, "an": 1, "couple of": 2}

_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday",
         "saturday", "sunday")

#: Longer, more specific shapes first. Each entry is (pattern, reader) and
#: the first match wins - that ordering is the whole point of the module.
_OFFSET_RE = re.compile(
    r"\b(?:in\s+(?P<n1>\d+|%s)\s+(?P<u1>days?|weeks?|months?)|"
    r"(?P<n2>\d+|%s)\s+(?P<u2>days?|weeks?|months?)\s+"
    r"(?:from\s+(?:now|today)|after\s+(?:now|today)|later)|"
    r"(?P<n3>\d+|%s)\s+(?P<u3>days?|weeks?)\s+before\s+(?:now|today))\b"
    % ("|".join(_NUM), "|".join(_NUM), "|".join(_NUM)), re.I)

_SPECIAL_DAYS = (
    (re.compile(r"\bthe\s+day\s+after\s+tomorrow\b", re.I), 2),
    (re.compile(r"\bday\s+after\s+tomorrow\b", re.I), 2),
    (re.compile(r"\bthe\s+day\s+before\s+yesterday\b", re.I), -2),
    (re.compile(r"\bday\s+before\s+yesterday\b", re.I), -2),
    (re.compile(r"\bthe\s+day\s+after\s+next\b", re.I), 3),
)

#: "a week from Monday": the named weekday plus a whole number of weeks.
_FROM_WEEKDAY_RE = re.compile(
    r"\b(?P<n>\d+|%s)\s+(?P<u>days?|weeks?)\s+from\s+"
    r"(?P<day>%s)\b" % ("|".join(_NUM), "|".join(_DAYS)), re.I)

_RANGE_RE = re.compile(
    r"\b(?:from\s+(?P<a1>.+?)\s+(?:to|until|till|through)\s+(?P<b1>.+?)"
    r"(?:\s*[?.!,]|$)|between\s+(?P<a2>.+?)\s+and\s+(?P<b2>.+?)"
    r"(?:\s*[?.!,]|$))", re.I)

_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


def _num(token):
    token = (token or "").strip().lower()
    if token.isdigit():
        return int(token)
    return _NUM.get(token)


def _shift(base, n, unit):
    unit = (unit or "").lower()
    if unit.startswith("day"):
        return base + _dt.timedelta(days=n)
    if unit.startswith("week"):
        return base + _dt.timedelta(weeks=n)
    # calendar months: the same day-of-month, clamped to a short month
    month = base.month - 1 + n
    year = base.year + month // 12
    month = month % 12 + 1
    day = min(base.day, [31, 29 if year % 4 == 0 and (year % 100 != 0
                                                    or year % 400 == 0)
                         else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
              [month - 1])
    return _dt.date(year, month, day)


def _weekday(text, base):
    """The day a weekday name names, read the way the week table reads it."""
    low = (text or "").strip().lower()
    if not low:
        return None
    m_next = re.search(r"\bnext\s+(%s)\b" % "|".join(_DAYS), low)
    if m_next:
        delta = (_DAYS.index(m_next.group(1)) - base.weekday()) % 7
        return base + _dt.timedelta(days=delta or 7)
    # An endpoint is a phrase, not a bare name: "Wednesday at 3pm" still ends
    # the span on Wednesday, and the time is the action's, not the span's.
    m_any = re.search(r"\b(%s)\b" % "|".join(_DAYS), low)
    if m_any:
        monday = base - _dt.timedelta(days=base.weekday())
        return monday + _dt.timedelta(days=_DAYS.index(m_any.group(1)))
    return None


def _endpoint(text, base):
    """One endpoint of a span: an ISO date, a weekday, or a relative day."""
    text = (text or "").strip(" .,!?")
    m = _ISO_RE.search(text)
    if m:
        try:
            return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    for pattern, delta in _SPECIAL_DAYS:
        if pattern.search(text):
            return base + _dt.timedelta(days=delta)
    low = text.lower()
    if re.search(r"\btomorrow\b", low):
        return base + _dt.timedelta(days=1)
    if re.search(r"\byesterday\b", low):
        return base - _dt.timedelta(days=1)
    if re.search(r"\btoday\b", low):
        return base
    return _weekday(low, base)


def parse(text, base=None):
    """The day or span a sentence states, or None when it states none.

    ``base`` is today for the caller (pinned in suites through
    REBAR_BASE_DATE); the module never reads the clock itself.
    """
    base = base or _dt.date.today()
    text = text or ""
    # a span first: "from Monday to Wednesday" contains two days and is one
    # expression, and reading it as Monday alone is how a range became a day.
    m = _RANGE_RE.search(text)
    if m:
        a = m.group("a1") if m.group("a1") is not None else m.group("a2")
        b = m.group("b1") if m.group("b1") is not None else m.group("b2")
        start, end = _endpoint(a, base), _endpoint(b, base)
        if start and end:
            if end < start:
                # a span that ends before it starts crossed a week boundary
                # ("Friday to Monday"), and a week is the only reading that
                # keeps both names the person said.
                end += _dt.timedelta(days=7)
            return {"kind": "range", "start": start.isoformat(),
                    "end": end.isoformat()}
    m = _FROM_WEEKDAY_RE.search(text)
    if m:
        day = _weekday(m.group("day"), base)
        n = _num(m.group("n"))
        if day and n:
            unit = m.group("u").lower()
            return {"kind": "day",
                    "date": _shift(day, n, unit).isoformat()}
    m = _OFFSET_RE.search(text)
    if m:
        if m.group("n1"):
            n, unit, sign = _num(m.group("n1")), m.group("u1"), 1
        elif m.group("n2"):
            n, unit, sign = _num(m.group("n2")), m.group("u2"), 1
        else:
            n, unit, sign = _num(m.group("n3")), m.group("u3"), -1
        if n:
            return {"kind": "day",
                    "date": _shift(base, sign * n, unit).isoformat()}
    for pattern, delta in _SPECIAL_DAYS:
        if pattern.search(text):
            return {"kind": "day",
                    "date": (base + _dt.timedelta(days=delta)).isoformat()}
    return None
