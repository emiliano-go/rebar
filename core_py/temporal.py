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
    {"kind": "datetime", "datetime": "2026-12-18T02:00:00",
     "date": "2026-12-18"}
    {"kind": "range", "start": "2026-12-21", "end": "2026-12-23"}
    None when the sentence carries no day expression this module owns.

A parsed answer is not a checked answer. ``parse`` keeps its old signature and
return shape; ``parse_with_status`` pairs the same result with an independent
verifier and says whether it was "verified" (a check for that exact shape
confirmed it), "checked" (the shape parsed but has no independent check) or
"rejected" (the check disagreed). ``verify`` exposes the check alone so a
suite can feed it a deliberately wrong claim. The rule the status encodes: a
shape with no independent check is never labelled verified.

``base`` is injected by every caller that matters and is never read from the
clock here except for the historical ``base=None`` fallback; all arithmetic
below uses the injected day.
"""
import calendar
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
_DAY_RX = "|".join(_DAYS)

#: Month names, full and abbreviated; longest first so "january" beats "jan".
_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12,
    "dec": 12,
}
_MONTH_RX = "|".join(sorted(_MONTHS, key=len, reverse=True))
_NUM_RX = "|".join(sorted(_NUM, key=len, reverse=True))

#: Fixed-date holidays only: a date skill that guessed Easter would be
#: inventing a rule, and these are the anchors people actually name.
_HOLIDAYS = {
    "christmas": (12, 25),
    "new year": (1, 1), "new years": (1, 1),
    "new year day": (1, 1), "new years day": (1, 1),
    "halloween": (10, 31),
    "valentine": (2, 14), "valentines": (2, 14),
    "valentine day": (2, 14), "valentines day": (2, 14),
}
_HOLIDAY_RX = (r"christmas|new\s+year(?:'s)?(?:\s+day)?|halloween|"
               r"valentine(?:'s)?(?:\s+day)?")

#: Longer, more specific shapes first. Each entry is (pattern, reader) and
#: the first match wins - that ordering is the whole point of the module.
_OFFSET_RE = re.compile(
    r"\b(?:in\s+(?P<n1>\d+|%s)\s+(?P<u1>days?|weeks?|months?)|"
    r"(?P<n2>\d+|%s)\s+(?P<u2>days?|weeks?|months?)\s+"
    r"(?:from\s+(?:now|today)|after\s+(?:now|today)|later)|"
    r"(?P<n3>\d+|%s)\s+(?P<u3>days?|weeks?)\s+before\s+(?:now|today))\b"
    % (_NUM_RX, _NUM_RX, _NUM_RX), re.I)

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
    r"(?P<day>%s)\b" % (_NUM_RX, _DAY_RX), re.I)

_RANGE_RE = re.compile(
    r"\b(?:from\s+(?P<a1>.+?)\s+(?:to|until|till|through)\s+(?P<b1>.+?)"
    r"(?:\s*[?.!,]|$)|between\s+(?P<a2>.+?)\s+and\s+(?P<b2>.+?)"
    r"(?:\s*[?.!,]|$))", re.I)

_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DMY_RE = re.compile(r"\b(?P<d>\d{1,2})/(?P<m>\d{1,2})/(?P<y>\d{4})\b")

#: A weekday with an explicit direction: "last friday", "next friday".
_WEEKDAY_MOD_RE = re.compile(
    r"\b(?P<which>last|next|this)\s+(?P<day>%s)\b" % _DAY_RX, re.I)

#: Quarters. The end form is matched before the start form: "end of next
#: quarter" contains "next quarter".
_QUARTER_END_RE = re.compile(
    r"\bend\s+of\s+(?:the\s+)?(?:(?P<which>next|this|last)\s+)?quarter\b",
    re.I)
_QUARTER_RE = re.compile(r"\b(?P<which>next|this|last)\s+quarter\b", re.I)

_MID_MONTH_RE = re.compile(
    r"\b(?:mid|middle)[-\s]?(?:of\s+)?(?P<month>%s)\b" % _MONTH_RX, re.I)
_MID_THIS_MONTH_RE = re.compile(
    r"\b(?:mid|middle)[-\s]?(?:of\s+)?(?:the\s+)?month\b", re.I)

_MONTH_END_RE = re.compile(
    r"\b(?:end\s+of\s+(?:the\s+)?|last\s+day\s+of\s+(?:the\s+)?)"
    r"(?:(?P<which>next|this|last)\s+)?month\b", re.I)
_MONTH_START_RE = re.compile(
    r"\b(?:start|beginning|first\s+day)\s+of\s+(?:the\s+)?month\b", re.I)

_BUSINESS_RE = re.compile(
    r"\b(?:in\s+)?(?P<n>\d+|%s)\s+business\s+days?"
    r"(?:\s+(?:from|after)\s+(?:now|today))?\b" % _NUM_RX, re.I)

_CLOCK_RE = re.compile(
    r"\bin\s+(?P<n>\d+|%s)\s+(?P<u>hours?|hrs?|minutes?|mins?)\b" % _NUM_RX,
    re.I)

_ANCHOR_RE = re.compile(
    r"\b(?P<n>\d+|%s)\s+(?P<u>days?|weeks?|months?)\s+(?:after|from)\s+"
    r"(?P<anchor>%s|\d{4}-\d{2}-\d{2})\b" % (_NUM_RX, _HOLIDAY_RX), re.I)

_ISO_OFFSET_RE = re.compile(
    r"\b(?P<iso>\d{4}-\d{2}-\d{2})\s*(?P<sign>[+-])\s*(?P<n>\d+)\s*"
    r"(?P<u>days?|weeks?)\b", re.I)

_RELATIVE_DAY_RE = re.compile(r"\b(?P<word>today|tomorrow|yesterday)\b", re.I)

#: Guards: every pattern below has a literal token it cannot match without,
#: so the token is tested with a plain substring scan before the regex runs.
#: The scans are a superset of each pattern (never a narrower one), which
#: keeps the answer identical while skipping the search on most text.
_DAY_TOKEN_RE = re.compile(r"\b(?:%s)\b" % _DAY_RX)
_WS_RE = re.compile(r"\s+")
_ISO_FULL_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NEXT_WEEKDAY_RE = re.compile(r"\bnext\s+(%s)\b" % _DAY_RX)
_ANY_WEEKDAY_RE = re.compile(r"\b(%s)\b" % _DAY_RX)
_TOMORROW_RE = re.compile(r"\btomorrow\b")
_YESTERDAY_RE = re.compile(r"\byesterday\b")
_TODAY_RE = re.compile(r"\btoday\b")

#: The verifier's patterns, written out again rather than reused from the
#: parser: the check must stay an independent route to the answer. They are
#: module constants so a call does not go through the regex cache.
_V_RANGE_FROM_RE = re.compile(
    r"\bfrom\s+(?P<a>.+?)\s+(?:to|until|till|through)\s+"
    r"(?P<b>.+?)(?:\s*[?.!,]|$)")
_V_RANGE_BETWEEN_RE = re.compile(
    r"\bbetween\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)(?:\s*[?.!,]|$)")
_V_WEEKDAY_MOD_RE = re.compile(r"\b(last|next|this)\s+(%s)\b" % _DAY_RX)
_V_QUARTER_END_RE = re.compile(
    r"\bend\s+of\s+(?:the\s+)?(?:(next|this|last)\s+)?quarter\b")
_V_QUARTER_RE = re.compile(r"\b(next|this|last)\s+quarter\b")
_V_MID_MONTH_RE = re.compile(
    r"\b(?:mid|middle)[-\s]?(?:of\s+)?(%s)\b" % _MONTH_RX)
_V_MID_THIS_MONTH_RE = re.compile(
    r"\b(?:mid|middle)[-\s]?(?:of\s+)?(?:the\s+)?month\b")
_V_MONTH_END_RE = re.compile(
    r"\b(?:end\s+of\s+(?:the\s+)?|last\s+day\s+of\s+(?:the\s+)?)"
    r"(?:(next|this|last)\s+)?month\b")
_V_BUSINESS_RE = re.compile(
    r"\b(?:in\s+)?(\d+|%s)\s+business\s+days?\b" % _NUM_RX)
_V_CLOCK_RE = re.compile(
    r"\bin\s+(\d+|%s)\s+(hours?|hrs?|minutes?|mins?)\b" % _NUM_RX)
_V_ISO_OFFSET_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2})\s*([+-])\s*(\d+)\s*(days?|weeks?)\b")
_V_ANCHOR_RE = re.compile(
    r"\b(\d+|%s)\s+(days?|weeks?|months?)\s+(?:after|from)\s+"
    r"(%s|\d{4}-\d{2}-\d{2})\b" % (_NUM_RX, _HOLIDAY_RX))
_V_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_V_DMY_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_V_FROM_WEEKDAY_RE = re.compile(
    r"\b(\d+|%s)\s+(days?|weeks?)\s+from\s+(%s)\b" % (_NUM_RX, _DAY_RX))
_V_REL_IN_RE = re.compile(
    r"\bin\s+(\d+|%s)\s+(days?|weeks?|months?)\b" % _NUM_RX)
_V_REL_FROM_RE = re.compile(
    r"\b(\d+|%s)\s+(days?|weeks?|months?)\s+(?:from|after)\s+"
    r"(?:now|today)\b" % _NUM_RX)
_V_REL_BEFORE_RE = re.compile(
    r"\b(\d+|%s)\s+(days?|weeks?)\s+before\s+(?:now|today)\b" % _NUM_RX)
_V_RELATIVE_DAY_RE = re.compile(r"\b(today|tomorrow|yesterday)\b")
_V_DAY_NAMES_RE = re.compile(r"\b(%s)\b" % _DAY_RX)
_V_COMPOSITES = (
    (re.compile(r"\bthe\s+day\s+after\s+tomorrow\b"), 2),
    (re.compile(r"\bday\s+after\s+tomorrow\b"), 2),
    (re.compile(r"\bthe\s+day\s+before\s+yesterday\b"), -2),
    (re.compile(r"\bday\s+before\s+yesterday\b"), -2),
    (re.compile(r"\bthe\s+day\s+after\s+next\b"), 3),
)

#: Length of each month in a common year; February takes one more in a leap
#: year. A tuple, so the month arithmetic does not rebuild a list per call.
_MONTH_LEN = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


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
    last = _MONTH_LEN[month - 1]
    if month == 2 and year % 4 == 0 and (year % 100 != 0 or year % 400 == 0):
        last = 29
    day = min(base.day, last)
    return _dt.date(year, month, day)


def _month_end(year, month):
    """Last day of a month, found by stepping to the next month's first day."""
    return _shift(_dt.date(year, month, 1), 1, "month") - _dt.timedelta(days=1)


def _quarter_start(base, offset):
    q = (base.month - 1) // 3 + offset
    return _dt.date(base.year + q // 4, q % 4 * 3 + 1, 1)


def _quarter_end(base, offset):
    q = (base.month - 1) // 3 + offset
    year, month = base.year + q // 4, q % 4 * 3 + 3
    return _dt.date(year, month, _month_end(year, month).day)


def _business_days(base, n):
    step = 1 if n >= 0 else -1
    day, left = base, abs(n)
    while left:
        day += _dt.timedelta(days=step)
        if day.weekday() < 5:
            left -= 1
    return day


def _base_datetime(base):
    if isinstance(base, _dt.datetime):
        return base
    return _dt.datetime.combine(base, _dt.time())


def _holiday_anchor(base, name):
    key = _WS_RE.sub(" ", name.strip().lower().replace("'s", "s"))
    month, day = _HOLIDAYS[key]
    anchor = _dt.date(base.year, month, day)
    # A holiday just passed still reads as the one meant ("10 days after
    # Christmas" asked in early January is about last Christmas); a holiday
    # half a year away reads as the next one.
    if anchor < base - _dt.timedelta(days=180):
        anchor = _dt.date(base.year + 1, month, day)
    return anchor


def _weekday(text, base, current_week=False):
    """The day a weekday name names.

    A bare weekday is the next upcoming occurrence (today included), so on a
    Sunday "Friday" is the coming Friday, not one two days in the past. Range
    endpoints marked ``current_week`` keep the old week-table reading.
    """
    low = (text or "").strip().lower()
    if not low:
        return None
    m_next = _NEXT_WEEKDAY_RE.search(low)
    if m_next:
        delta = (_DAYS.index(m_next.group(1)) - base.weekday()) % 7
        return base + _dt.timedelta(days=delta or 7)
    # An endpoint is a phrase, not a bare name: "Wednesday at 3pm" still ends
    # the span on Wednesday, and the time is the action's, not the span's.
    m_any = _ANY_WEEKDAY_RE.search(low)
    if m_any:
        if current_week:
            monday = base - _dt.timedelta(days=base.weekday())
            return monday + _dt.timedelta(days=_DAYS.index(m_any.group(1)))
        delta = (_DAYS.index(m_any.group(1)) - base.weekday()) % 7
        return base + _dt.timedelta(days=delta)
    return None


def _endpoint(text, base, current_week=False):
    """One endpoint of a span: an ISO date, a numeric date, a weekday, or a
    relative day."""
    text = (text or "").strip(" .,!?")
    m = _ISO_RE.search(text)
    if m:
        try:
            return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = _DMY_RE.search(text)
    if m:
        try:
            return _dt.date(int(m.group("y")), int(m.group("m")),
                            int(m.group("d")))
        except ValueError:
            return None
    for pattern, delta in _SPECIAL_DAYS:
        if pattern.search(text):
            return base + _dt.timedelta(days=delta)
    low = text.lower()
    if _TOMORROW_RE.search(low):
        return base + _dt.timedelta(days=1)
    if _YESTERDAY_RE.search(low):
        return base - _dt.timedelta(days=1)
    if _TODAY_RE.search(low):
        return base
    return _weekday(low, base, current_week)


def parse(text, base=None):
    """The day or span a sentence states, or None when it states none.

    ``base`` is today for the caller (pinned in suites through
    REBAR_BASE_DATE); the module never reads the clock itself for injected
    bases.
    """
    base = base or _dt.date.today()
    text = text or ""
    # One lowercased copy for the guards below; the regexes still read the
    # original text so their own case handling is unchanged.
    low = text.lower()
    # a span first: "from Monday to Wednesday" contains two days and is one
    # expression, and reading it as Monday alone is how a range became a day.
    if "from" in low or "between" in low:
        m = _RANGE_RE.search(text)
        if m:
            a = m.group("a1") if m.group("a1") is not None else m.group("a2")
            b = m.group("b1") if m.group("b1") is not None else m.group("b2")
            current_week = m.group("a1") is None
            start, end = (_endpoint(a, base, current_week),
                          _endpoint(b, base, current_week))
            if start and end:
                if end < start:
                    # a span that ends before it starts crossed a week boundary
                    # ("Friday to Monday"), and a week is the only reading that
                    # keeps both names the person said.
                    end += _dt.timedelta(days=7)
                if m.group("a1") is not None:
                    # "from X to Y" is a plan, so it is read forward from today:
                    # on a Friday, "from Monday to Wednesday" is next week, not
                    # the week that already ended. "between X and Y" keeps the
                    # current-week reading because it is a query over that week.
                    while end < base:
                        start += _dt.timedelta(days=7)
                        end += _dt.timedelta(days=7)
                return {"kind": "range", "start": start.isoformat(),
                        "end": end.isoformat()}
    # anchored offsets before a bare ISO date: "2026-12-25 + 5 days" starts
    # with a date but is about a later one.
    iso_m = _ISO_RE.search(text) if "-" in text else None
    if iso_m:
        m = _ISO_OFFSET_RE.search(text)
        if m:
            try:
                anchor = _dt.date.fromisoformat(m.group("iso"))
            except ValueError:
                anchor = None
            n = int(m.group("n"))
            if m.group("sign") == "-":
                n = -n
            unit = m.group("u").lower()
            if anchor:
                return {"kind": "day",
                        "date": _shift(anchor, n, unit).isoformat()}
    if "after" in low or "from" in low:
        m = _ANCHOR_RE.search(text)
        if m:
            n = _num(m.group("n"))
            anchor_text = m.group("anchor")
            if _ISO_FULL_RE.fullmatch(anchor_text):
                try:
                    anchor = _dt.date.fromisoformat(anchor_text)
                except ValueError:
                    anchor = None
            else:
                anchor = _holiday_anchor(base, anchor_text)
            if n and anchor:
                return {"kind": "day",
                        "date": _shift(anchor, n, m.group("u")).isoformat()}
    if iso_m:
        try:
            return {"kind": "day",
                    "date": _dt.date(int(iso_m.group(1)), int(iso_m.group(2)),
                                     int(iso_m.group(3))).isoformat()}
        except ValueError:
            pass
    if "/" in text:
        m = _DMY_RE.search(text)
        if m:
            try:
                return {"kind": "day",
                        "date": _dt.date(int(m.group("y")), int(m.group("m")),
                                         int(m.group("d"))).isoformat()}
            except ValueError:
                pass
    if "from" in low and _DAY_TOKEN_RE.search(low):
        m = _FROM_WEEKDAY_RE.search(text)
        if m:
            day = _weekday(m.group("day"), base, current_week=True)
            n = _num(m.group("n"))
            if day and n:
                unit = m.group("u").lower()
                return {"kind": "day",
                        "date": _shift(day, n, unit).isoformat()}
    if "hour" in low or "min" in low or "hr" in low:
        m = _CLOCK_RE.search(text)
        if m:
            n, unit = _num(m.group("n")), m.group("u").lower()
            if n:
                delta = (_dt.timedelta(hours=n) if unit.startswith(("hour", "hr"))
                         else _dt.timedelta(minutes=n))
                got = _base_datetime(base) + delta
                return {"kind": "datetime", "datetime": got.isoformat(),
                        "date": got.date().isoformat()}
    if "business" in low:
        m = _BUSINESS_RE.search(text)
        if m:
            n = _num(m.group("n"))
            if n is not None:
                return {"kind": "day",
                        "date": _business_days(base, n).isoformat()}
    if (("last" in low or "next" in low or "this" in low)
            and _DAY_TOKEN_RE.search(low)):
        m = _WEEKDAY_MOD_RE.search(text)
        if m:
            idx = _DAYS.index(m.group("day").lower())
            which = m.group("which").lower()
            delta = (idx - base.weekday()) % 7
            if which == "next":
                delta = delta or 7
            elif which == "last":
                delta = delta - 7
            else:  # "this" is the current week, so it may be in the past
                delta = idx - base.weekday()
            return {"kind": "day",
                    "date": (base + _dt.timedelta(days=delta)).isoformat()}
    if "quarter" in low:
        m = _QUARTER_END_RE.search(text)
        if m:
            offset = {"next": 1, "last": -1}.get(
                (m.group("which") or "this").lower(), 0)
            return {"kind": "day",
                    "date": _quarter_end(base, offset).isoformat()}
        m = _QUARTER_RE.search(text)
        if m:
            offset = {"next": 1, "last": -1}.get(m.group("which").lower(), 0)
            return {"kind": "day",
                    "date": _quarter_start(base, offset).isoformat()}
    if "mid" in low:
        m = _MID_MONTH_RE.search(text)
        if m:
            month = _MONTHS[m.group("month").lower()]
            # A named month that already passed means next year's; the current
            # month stays current even after the 15th.
            year = base.year + (1 if month < base.month else 0)
            return {"kind": "day", "date": _dt.date(year, month, 15).isoformat()}
        m = _MID_THIS_MONTH_RE.search(text)
        if m:
            return {"kind": "day", "date": base.replace(day=15).isoformat()}
    if "month" in low:
        m = _MONTH_END_RE.search(text)
        if m:
            offset = {"next": 1, "last": -1}.get(
                (m.group("which") or "this").lower(), 0)
            first = _shift(base.replace(day=1), offset, "month")
            return {"kind": "day",
                    "date": _month_end(first.year, first.month).isoformat()}
        m = _MONTH_START_RE.search(text)
        if m:
            return {"kind": "day", "date": base.replace(day=1).isoformat()}
    if "day" in low or "week" in low or "month" in low:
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
    if "day" in low:
        for pattern, delta in _SPECIAL_DAYS:
            if pattern.search(text):
                return {"kind": "day",
                        "date": (base + _dt.timedelta(days=delta)).isoformat()}
    if "today" in low or "tomorrow" in low or "yesterday" in low:
        m = _RELATIVE_DAY_RE.search(text)
        if m:
            delta = {"today": 0, "tomorrow": 1, "yesterday": -1}[
                m.group("word").lower()]
            return {"kind": "day",
                    "date": (base + _dt.timedelta(days=delta)).isoformat()}
    return None


# --------------------------------------------------------------- verifier
# The checks below recompute the answer by a different route than the parser:
# weekday direction from the claim's weekday, quarter identity from an
# absolute quarter index, month end from calendar.monthrange, business days
# from a closed-form weekday count, anchored offsets by subtracting the
# offset back off the claim, and numeric dates through strptime/fromisoformat.
# A shape the verifier does not know is "checked", never "verified".

def _verdict(status, check, detail):
    # ``accepted`` is the gate-safe reading: only an independently verified
    # claim is accepted. ``checked`` means the shape parsed but was not checked.
    return {"status": status, "check": check, "detail": detail,
            "accepted": status == "verified"}


def _reject(check, detail):
    return _verdict("rejected", check, detail)


def _checked(detail="no independent check for this shape"):
    return _verdict("checked", "none", detail)


def _ok(check, detail):
    return _verdict("verified", check, detail)


def _claim(claimed):
    """Normalise a parse result, an ISO string or a date into one dict."""
    if claimed is None:
        return None
    if isinstance(claimed, dict):
        kind = claimed.get("kind")
        try:
            if kind == "day":
                return {"kind": "day",
                        "date": _dt.date.fromisoformat(claimed["date"])}
            if kind == "datetime":
                return {"kind": "datetime",
                        "datetime": _dt.datetime.fromisoformat(
                            claimed["datetime"])}
            if kind == "range":
                return {"kind": "range",
                        "start": _dt.date.fromisoformat(claimed["start"]),
                        "end": _dt.date.fromisoformat(claimed["end"])}
        except (KeyError, TypeError, ValueError):
            return None
        return None
    if isinstance(claimed, _dt.datetime):
        return {"kind": "datetime", "datetime": claimed}
    if isinstance(claimed, _dt.date):
        return {"kind": "day", "date": claimed}
    if isinstance(claimed, str):
        try:
            if "T" in claimed:
                return {"kind": "datetime",
                        "datetime": _dt.datetime.fromisoformat(claimed)}
            return {"kind": "day", "date": _dt.date.fromisoformat(claimed)}
        except ValueError:
            return None
    return None


def _weekday_count_before(ordinal):
    """Weekdays in [0001-01-01, ordinal), closed form (ordinal 1 is Monday)."""
    o = ordinal - 1
    return (o // 7) * 5 + min(o % 7, 5)


def verify(text, base=None, claimed=None):
    """Check ``claimed`` against ``text`` without reusing the parser's route.

    Returns ``{"status", "check", "detail"}`` where status is "verified" only
    when an independent check for this exact shape confirmed the claim,
    "checked" when the shape has no independent check, and "rejected" when the
    check disagreed (or the claim has the wrong kind).
    """
    base = base or _dt.date.today()
    base_day = base.date() if isinstance(base, _dt.datetime) else base
    low = (text or "").strip().lower()
    c = _claim(claimed)
    if c is None:
        return _reject("claim", "no claim to check")
    d = c["date"] if c["kind"] == "day" else None
    _res = _verify_range(low, base_day, c, d)
    if _res is not None:
        return _res
    _res = _verify_weekday(low, base_day, c, d)
    if _res is not None:
        return _res
    _res = _verify_quarter(low, base_day, c, d)
    if _res is not None:
        return _res
    _res = _verify_mid_month(low, base_day, c, d)
    if _res is not None:
        return _res
    _res = _verify_month_end(low, base_day, c, d)
    if _res is not None:
        return _res
    _res = _verify_business_days(low, base_day, c, d)
    if _res is not None:
        return _res
    _res = _verify_clock(low, base, c)
    if _res is not None:
        return _res
    _res = _verify_iso_offset(low, c, d)
    if _res is not None:
        return _res
    _res = _verify_anchor(low, base_day, c, d)
    if _res is not None:
        return _res
    _res = _verify_plain_dates(low, c, d)
    if _res is not None:
        return _res
    _res = _verify_weekday_anchor(low, base_day, c, d)
    if _res is not None:
        return _res
    _res = _verify_relative(low, base_day, c, d)
    if _res is not None:
        return _res
    _res = _verify_composite(low, base_day, c, d)
    if _res is not None:
        return _res
    return _checked()


def _verify_range(low, base_day, c, d):
    """One verify shape family; None when the text is not this shape."""
    m = _V_RANGE_FROM_RE.search(low) if "from" in low else None
    forward = True
    if not m and "between" in low:
        m = _V_RANGE_BETWEEN_RE.search(low)
        forward = False
    if m:
        if c["kind"] != "range":
            return _reject("range", "claim is not a range")
        start, end = c["start"], c["end"]
        if end < start:
            return _reject("range-order", "end %s before start %s"
                           % (end, start))
        if (end - start).days > 7:
            return _reject("range-order", "span longer than a week: %d days"
                           % (end - start).days)
        for part, day in ((m.group("a"), start), (m.group("b"), end)):
            names = _V_DAY_NAMES_RE.findall(part)
            if names and day.weekday() != _DAYS.index(names[-1]):
                return _reject("range-weekday",
                               "%s claimed for %s" % (day, names[-1]))
        monday = base_day - _dt.timedelta(days=base_day.weekday())
        if forward:
            # the first occurrence that reaches today, not a later week
            if end < base_day or (start > base_day
                                  and (start - base_day).days >= 7):
                return _reject("range-forward",
                               "%s..%s is not the first span reaching %s"
                               % (start, end, base_day))
        elif start - _dt.timedelta(days=start.weekday()) != monday:
            # "between" is a query over the current week
            return _reject("range-week",
                           "%s is not in the week of %s" % (start, base_day))
        return _ok("range-order", "start=%s end=%s span=%d days"
                   % (start, end, (end - start).days))
    return None

def _verify_weekday(low, base_day, c, d):
    """One verify shape family; None when the text is not this shape."""
    m = (_V_WEEKDAY_MOD_RE.search(low)
         if "last" in low or "next" in low or "this" in low else None)
    if m:
        if d is None:
            return _reject("weekday", "claim is not a day")
        idx, delta = _DAYS.index(m.group(2)), (d - base_day).days
        if d.weekday() != idx:
            return _reject("weekday", "%s is a %s" % (d, _DAYS[d.weekday()]))
        if m.group(1) == "next":
            good = 1 <= delta <= 7
        elif m.group(1) == "last":
            good = -7 <= delta <= -1
        else:
            good = (d - _dt.timedelta(days=d.weekday())
                    == base_day - _dt.timedelta(days=base_day.weekday()))
        if not good:
            return _reject("weekday-direction",
                           "%s delta=%d for %s" % (d, delta, m.group(1)))
        return _ok("weekday-direction", "weekday=%s delta=%d"
                   % (_DAYS[d.weekday()], delta))
    return None

def _verify_quarter(low, base_day, c, d):
    """One verify shape family; None when the text is not this shape."""
    m = _V_QUARTER_END_RE.search(low) if "quarter" in low else None
    if m:
        if d is None:
            return _reject("quarter-end", "claim is not a day")
        delta = {"next": 1, "last": -1}.get(m.group(1) or "this", 0)
        want = base_day.year * 4 + (base_day.month - 1) // 3 + delta
        got = d.year * 4 + (d.month - 1) // 3
        last = calendar.monthrange(d.year, d.month)[1]
        if got != want or d.month not in (3, 6, 9, 12) or d.day != last:
            return _reject("quarter-end",
                           "%s quarter=%d want=%d month-end=%s"
                           % (d, got, want, d.day == last))
        return _ok("quarter-end", "quarter=%d last day=%s" % (got, d))

    m = _V_QUARTER_RE.search(low) if "quarter" in low else None
    if m:
        if d is None:
            return _reject("quarter-start", "claim is not a day")
        delta = {"next": 1, "last": -1}.get(m.group(1), 0)
        want = base_day.year * 4 + (base_day.month - 1) // 3 + delta
        got = d.year * 4 + (d.month - 1) // 3
        if got != want or d.month not in (1, 4, 7, 10) or d.day != 1:
            return _reject("quarter-start",
                           "%s quarter=%d want=%d first-day=%s"
                           % (d, got, want, d.day == 1))
        return _ok("quarter-start", "quarter=%d starts %s" % (got, d))
    return None

def _verify_mid_month(low, base_day, c, d):
    """One verify shape family; None when the text is not this shape."""
    m = _V_MID_MONTH_RE.search(low) if "mid" in low else None
    if m:
        if d is None:
            return _reject("mid-month", "claim is not a day")
        mi = _MONTHS[m.group(1)] - 1
        target = (base_day.year * 12 + base_day.month - 1
                  + (mi - (base_day.month - 1)) % 12)
        got = d.year * 12 + d.month - 1
        if d.day != 15 or got != target:
            return _reject("mid-month",
                           "%s day=%d month-index=%d want=%d"
                           % (d, d.day, got, target))
        return _ok("mid-month", "day 15 of month-index %d" % got)

    m = _V_MID_THIS_MONTH_RE.search(low) if "mid" in low else None
    if m:
        if d is None:
            return _reject("mid-month", "claim is not a day")
        if d.day != 15 or (d.year, d.month) != (base_day.year, base_day.month):
            return _reject("mid-month", "%s is not the 15th of %s"
                           % (d, base_day))
        return _ok("mid-month", "day 15 of %s" % base_day)
    return None

def _verify_month_end(low, base_day, c, d):
    """One verify shape family; None when the text is not this shape."""
    m = _V_MONTH_END_RE.search(low) if "month" in low else None
    if m:
        if d is None:
            return _reject("month-end", "claim is not a day")
        delta = {"next": 1, "last": -1}.get(m.group(1) or "this", 0)
        want = base_day.year * 12 + base_day.month - 1 + delta
        got = d.year * 12 + d.month - 1
        last = calendar.monthrange(d.year, d.month)[1]
        if got != want or d.day != last:
            return _reject("month-end",
                           "%s month-index=%d want=%d last=%d"
                           % (d, got, want, last))
        return _ok("month-end", "month-index=%d last day=%d" % (got, last))
    return None

def _verify_business_days(low, base_day, c, d):
    """One verify shape family; None when the text is not this shape."""
    m = _V_BUSINESS_RE.search(low) if "business" in low else None
    if m:
        if d is None:
            return _reject("business-days", "claim is not a day")
        n = _num(m.group(1))
        between = (_weekday_count_before(d.toordinal() + 1)
                   - _weekday_count_before(base_day.toordinal() + 1))
        if n is None or d <= base_day or d.weekday() >= 5 or between != n:
            return _reject("business-days",
                           "%s weekdays=%d want=%r workday=%s"
                           % (d, between, n, d.weekday() < 5))
        return _ok("business-days", "weekdays between=%d want=%d"
                   % (between, n))
    return None

def _verify_clock(low, base, c):
    """One verify shape family; None when the text is not this shape."""
    m = (_V_CLOCK_RE.search(low)
         if "hour" in low or "min" in low or "hr" in low else None)
    if m:
        if c["kind"] != "datetime":
            return _reject("clock-offset", "claim is not a datetime")
        n = _num(m.group(1))
        want = (_dt.timedelta(hours=n) if m.group(2).startswith(("hour", "hr"))
                else _dt.timedelta(minutes=n))
        base_dt = _base_datetime(base)
        got = c["datetime"] - base_dt
        if n is None or got != want:
            return _reject("clock-offset", "%s - base = %s want %s"
                           % (c["datetime"], got, want))
        return _ok("clock-offset", "%s - base = %s" % (c["datetime"], got))
    return None

def _verify_iso_offset(low, c, d):
    """One verify shape family; None when the text is not this shape."""
    m = _V_ISO_OFFSET_RE.search(low) if "-" in low else None
    if m:
        if d is None:
            return _reject("iso-offset", "claim is not a day")
        anchor = _dt.date.fromisoformat(m.group(1))
        n = int(m.group(3)) * (1 if m.group(2) == "+" else -1)
        want = (_dt.timedelta(days=n) if m.group(4).startswith("day")
                else _dt.timedelta(weeks=n))
        if d - anchor != want:
            return _reject("iso-offset", "%s - %s = %s want %s"
                           % (d, anchor, d - anchor, want))
        return _ok("iso-offset", "%s - %s = %s" % (d, anchor, d - anchor))
    return None

def _verify_anchor(low, base_day, c, d):
    """One verify shape family; None when the text is not this shape."""
    m = (_V_ANCHOR_RE.search(low)
         if "after" in low or "from" in low else None)
    if m:
        if d is None:
            return _reject("anchor-offset", "claim is not a day")
        n, unit = _num(m.group(1)), m.group(2)
        anchor_text = m.group(3)
        if _ISO_FULL_RE.fullmatch(anchor_text):
            anchors = [_dt.date.fromisoformat(anchor_text)]
        else:
            key = _WS_RE.sub(" ", anchor_text.replace("'s", "s"))
            month, day = _HOLIDAYS[key]
            anchors = []
            for year in (d.year, d.year - 1):
                try:
                    anchors.append(_dt.date(year, month, day))
                except ValueError:
                    pass
        if n is None:
            return _reject("anchor-offset", "no count")
        if unit.startswith("month"):
            good = any((d.year * 12 + d.month) - (a.year * 12 + a.month) == n
                       and d.day == min(a.day, calendar.monthrange(
                           d.year, d.month)[1]) for a in anchors)
        else:
            want = (_dt.timedelta(days=n) if unit.startswith("day")
                    else _dt.timedelta(weeks=n))
            good = any(d - a == want for a in anchors)
        if not good:
            return _reject("anchor-offset", "%s is not %d %s after any of %s"
                           % (d, n, unit, anchors))
        return _ok("anchor-offset", "%s is %d %s after %s"
                   % (d, n, unit, anchors[0]))
    return None

def _verify_plain_dates(low, c, d):
    """One verify shape family; None when the text is not this shape."""
    m = _V_ISO_RE.search(low) if "-" in low else None
    if m:
        if d is None:
            return _reject("iso-date", "claim is not a day")
        try:
            want = _dt.date.fromisoformat(m.group(0))
        except ValueError:
            return _reject("iso-date", "text is not a valid date")
        if d != want:
            return _reject("iso-date", "%s != %s" % (d, want))
        return _ok("iso-date", "fromisoformat(%s) = %s" % (m.group(0), want))

    m = _V_DMY_RE.search(low) if "/" in low else None
    if m:
        if d is None:
            return _reject("dmy-date", "claim is not a day")
        try:
            want = _dt.datetime.strptime(m.group(0), "%d/%m/%Y").date()
        except ValueError:
            return _reject("dmy-date", "text is not a valid date")
        if d != want:
            return _reject("dmy-date", "%s != %s" % (d, want))
        return _ok("dmy-date", "strptime(%s, %%d/%%m/%%Y) = %s"
                   % (m.group(0), want))
    return None

def _verify_weekday_anchor(low, base_day, c, d):
    """One verify shape family; None when the text is not this shape."""
    m = (_V_FROM_WEEKDAY_RE.search(low)
         if "from" in low and _DAY_TOKEN_RE.search(low) else None)
    if m:
        if d is None:
            return _reject("weekday-anchor", "claim is not a day")
        n = _num(m.group(1))
        anchor = (base_day - _dt.timedelta(days=base_day.weekday())
                  + _dt.timedelta(days=_DAYS.index(m.group(3))))
        want = (anchor + _dt.timedelta(days=n) if m.group(2).startswith("day")
                else anchor + _dt.timedelta(weeks=n))
        if n is None or d != want:
            return _reject("weekday-anchor", "%s != %s (from %s)"
                           % (d, want, anchor))
        return _ok("weekday-anchor", "%s = %s + %d %s"
                   % (d, anchor, n, m.group(2)))
    return None

def _verify_relative(low, base_day, c, d):
    """One verify shape family; None when the text is not this shape."""
    m, sign = None, 1
    if "in" in low or "from" in low or "after" in low or "before" in low:
        m = _V_REL_IN_RE.search(low)
        if not m:
            m = _V_REL_FROM_RE.search(low)
        if not m:
            m = _V_REL_BEFORE_RE.search(low)
            sign = -1
    if m:
        if d is None:
            return _reject("relative-offset", "claim is not a day")
        n, unit = _num(m.group(1)), m.group(2)
        if n is None:
            return _reject("relative-offset", "no count")
        if unit.startswith("month"):
            want = (base_day.year * 12 + base_day.month - 1 + sign * n)
            last = calendar.monthrange(d.year, d.month)[1]
            good = (d.year * 12 + d.month - 1 == want
                    and d.day == min(base_day.day, last))
        else:
            want = (sign * n * _dt.timedelta(days=1)
                    if unit.startswith("day")
                    else sign * n * _dt.timedelta(weeks=1))
            good = d - base_day == want
        if not good:
            return _reject("relative-offset", "%s is not %d %s from %s"
                           % (d, sign * n, unit, base_day))
        return _ok("relative-offset", "%s - %s = %d %s"
                   % (d, base_day, sign * n, unit))
    return None

def _verify_composite(low, base_day, c, d):
    """One verify shape family; None when the text is not this shape."""
    for pattern, delta in (_V_COMPOSITES if "day" in low else ()):
        if pattern.search(low):
            if d is None:
                return _reject("composite-day", "claim is not a day")
            got = (d - base_day).days
            if got != delta:
                return _reject("composite-day", "%s is %+d days, want %+d"
                               % (d, got, delta))
            return _ok("composite-day", "%s is %+d days" % (d, got))

    m = (_V_RELATIVE_DAY_RE.search(low)
         if "today" in low or "tomorrow" in low or "yesterday" in low else None)
    if m:
        if d is None:
            return _reject("relative-day", "claim is not a day")
        delta = {"today": 0, "tomorrow": 1, "yesterday": -1}[m.group(1)]
        got = (d - base_day).days
        if got != delta:
            return _reject("relative-day", "%s is %+d days, want %+d"
                           % (d, got, delta))
        return _ok("relative-day", "%s is %+d days" % (d, got))
    return None



def parse_with_status(text, base=None):
    """``parse`` plus how far the result was checked.

    Returns ``{"result": <parse result or None>, "status": ...,
    "check": ..., "detail": ...}``. ``status`` is "unresolved" when nothing
    parsed, otherwise the verifier's "verified", "checked" or "rejected".
    Existing callers keep using ``parse`` and its plain return shape.
    """
    result = parse(text, base)
    if result is None:
        return {"result": None, "status": "unresolved", "check": "none",
                "detail": "no date shape"}
    verdict = verify(text, base, result)
    return {"result": result, "status": verdict["status"],
            "check": verdict["check"], "detail": verdict["detail"],
            "accepted": verdict["accepted"]}
