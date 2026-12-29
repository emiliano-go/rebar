"""Calendar expressions read out of a dated archive, as dates.

The episodic answer path needs one thing everywhere: given a sentence and
the date of the session it was said in, WHAT DATE does the sentence mean?
"in mid-February", "last Saturday", "two weeks ago", "on 27/02", "the
past three months" all point at a calendar day (or an interval) that the
text itself never writes as a number. This module resolves them against
a reference date, deterministically and with no locale or clock of its
own.

Design rules
------------
* Pure stdlib, no state: every function takes the reference date it
  resolves against. A caller with the session date gets the session
  reading; the same sentence in another session resolves to another day.
* Calendar arithmetic, never seconds: day differences go through
  ``datetime.date``, so a span across a DST change is the same number of
  days as one inside a month (a wall-clock subtraction would lose an
  hour and round to the day before).
* Past-first: a month/day with no year is the most recent one at or
  before the reference (a memory archive talks about what happened),
  unless the reference is within a short horizon of it, where it is the
  same year's upcoming date ("next Friday" in the same week).
* A mention carries its precision: a month alone is a RANGE of days, and
  an ordering that is only true for some day of it is reported as
  uncertain rather than as a fact.

Nothing here knows a benchmark: the vocabulary is the English calendar's.
"""
import datetime
import os
import re

Date = tuple  # (year, month, day)


# --------------------------------------------------------------- basics

def _mk(y, m, d):
    try:
        return datetime.date(int(y), int(m), int(d))
    except (ValueError, TypeError):
        return None


def _t(d):
    return (d.year, d.month, d.day) if d else None


def parse_ref(text):
    """(y, m, d) from a date written anywhere in text, or None.

    Reads the archive's own stamp shape ("2023/03/10 (Fri) 23:15") and the
    ordinary written forms, because a reference date arrives as text.
    """
    if not text:
        return None
    if isinstance(text, datetime.date):
        return _t(text)
    text = str(text)
    m = re.search(r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b", text)
    if m:
        return _t(_mk(*m.groups()))
    m = re.search(r"\b(" + _MONTHS_RX + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", text, re.I)
    if m:
        return _t(_mk(m.group(3), _month(m.group(1)), m.group(2)))
    m = re.search(r"\b(\d{1,2})\s+(" + _MONTHS_RX + r")\s+(\d{4})", text, re.I)
    if m:
        return _t(_mk(m.group(3), _month(m.group(2)), m.group(1)))
    return None


def today():
    """The session's reference day: REBAR_BASE_DATE when pinned, else the
    machine's date.

    The pin is how a benchmark asks as of the question's date instead of
    the wall clock; reading it here keeps the organ layer free of an
    import into the engine core (layering: organ imports nothing above).
    """
    raw = os.environ.get("REBAR_BASE_DATE")
    got = parse_ref(raw) if raw else None
    if got:
        return got
    n = datetime.date.today()
    return (n.year, n.month, n.day)


def add_days(d, n):
    """Shift a date by days, or None when d is not a real date.

    A document's stamped date can be malformed (a version string read as a
    date, the 30th of February); the shift is then unknown, and returning
    None lets _emit skip the mention instead of failing the whole ingest.
    """
    if not d:
        return None
    base = _mk(*d)
    if base is None:
        return None
    return _t(base + datetime.timedelta(days=int(n)))


def add_months(d, n):
    """Shift by whole months, clamping the day to the target month's length."""
    y, m, day = d
    total = (y * 12 + (m - 1)) + int(n)
    y, m = divmod(total, 12)
    m += 1
    last = _month_len(y, m)
    return (y, m, min(day, last))


def day_diff(a, b):
    """b - a in calendar days (b later is positive)."""
    return (_mk(*b) - _mk(*a)).days


def _month_len(y, m):
    nxt = datetime.date(y + (m == 12), (m % 12) + 1, 1)
    return (nxt - datetime.timedelta(days=1)).day


def month_range(d):
    """First and last day of the month containing d."""
    return (d[0], d[1], 1), (d[0], d[1], _month_len(d[0], d[1]))


def _date_span(d, precision):
    if precision == "month":
        return month_range(d)
    if precision == "year":
        return (d[0], 1, 1), (d[0], 12, 31)
    return d, d


# ------------------------------------------------------------ vocabulary

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12,
    "dec": 12,
}
_MONTHS_RX = "|".join(sorted((re.escape(k) for k in _MONTHS),
                            key=len, reverse=True))
_MONTH_NAME = ["", "January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November",
               "December"]

_WEEKDAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2, "thursday": 3, "thu": 3, "thur": 3,
    "thurs": 3, "friday": 4, "fri": 4, "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}
_WEEKDAYS_RX = "|".join(sorted((re.escape(k) for k in _WEEKDAYS),
                              key=len, reverse=True))

_NUMWORD = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "couple": 2,
    "few": 3, "several": 4,
}
_NUM_RX = ("\\d{1,3}|" + "|".join(sorted((re.escape(k) for k in _NUMWORD),
                                        key=len, reverse=True)))


def _num(w):
    w = (w or "").lower().strip()
    if w.isdigit():
        return int(w)
    return _NUMWORD.get(w)


def _month(w):
    return _MONTHS.get((w or "").lower().rstrip("."))


# -------------------------------------------------------------- mentions
# One mention: {"start","end","date","precision","kind","lo","hi","text"}.
# lo/hi are the earliest/latest day the mention can mean (equal for a day,
# a month's span for a month name, an interval for a range).

def _emit(out, start, end, d, precision, kind, text, lo=None, hi=None):
    if d is None:
        return
    if lo is None or hi is None:
        lo, hi = _date_span(d, precision)
    out.append({"start": start, "end": end, "date": d,
                "precision": precision, "kind": kind, "text": text,
                "lo": lo, "hi": hi})


def _year_for(y, m, d, ref, prefer_past):
    """The year a year-less month/day means, read against ref.

    Past-first with a short horizon: a date up to ~45 days ahead is still
    this year ("next Friday", a planned event), anything further back is
    the previous year (a January mention in a December session).
    """
    if y:
        return int(y)
    cand = _mk(ref[0], m, d)
    if cand is None:
        return ref[0]
    if prefer_past and cand > _mk(*ref) + datetime.timedelta(days=45):
        return ref[0] - 1
    return ref[0]


def mentions(text, ref, prefer_past=True):
    """Every calendar expression in text, resolved against ref.

    Returned in text order, non-overlapping, longest match first: a
    "February 27th" is one day mention, not a month plus a bare number.
    """
    if not text or not ref:
        return []
    text = str(text)
    found = []

    # absolute numeric forms
    for m in re.finditer(r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b", text):
        d = _mk(*m.groups())
        if d:
            _emit(found, m.start(), m.end(), _t(d), "day", "abs", m.group(0))

    # short numeric forms: a conversation writes "3/1" or "2/15/22" and drops
    # the year. The month comes first, and the reference year fills a missing
    # one, past first (a December session saying "1/5" means last January).
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", text):
        mon, day, yr = int(m.group(1)), int(m.group(2)), m.group(3)
        if not (1 <= mon <= 12 and 1 <= day <= 31):
            continue
        if yr and len(yr) == 2:
            yr = str(2000 + int(yr))
        y = _year_for(yr, mon, day, ref, prefer_past)
        d = _mk(y, mon, day)
        if d:
            _emit(found, m.start(), m.end(), _t(d), "day", "abs-short",
                  m.group(0))

    for m in re.finditer(r"\b(" + _MONTHS_RX + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?"
                         r"(?:\s*,?\s*(\d{4}))?\b", text, re.I):
        mon, day, yr = _month(m.group(1)), int(m.group(2)), m.group(3)
        y = _year_for(yr, mon, day, ref, prefer_past)
        d = _mk(y, mon, day)
        if d:
            _emit(found, m.start(), m.end(), _t(d), "day", "month-day",
                  m.group(0))

    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?("
                         + _MONTHS_RX + r")\b(?:\s*,?\s*(\d{4}))?", text, re.I):
        mon, day, yr = _month(m.group(2)), int(m.group(1)), m.group(3)
        y = _year_for(yr, mon, day, ref, prefer_past)
        d = _mk(y, mon, day)
        if d:
            _emit(found, m.start(), m.end(), _t(d), "day", "day-month",
                  m.group(0))

    # mid/early/late month: a day inside the month, kept as a range
    for m in re.finditer(r"\b(mid|early|late)[- ](" + _MONTHS_RX + r")\b",
                         text, re.I):
        mon = _month(m.group(2))
        y = _year_for(None, mon, 15, ref, prefer_past)
        first, last = month_range((y, mon, 1))
        part = m.group(1).lower()
        if part == "early":
            lo, hi, day = first, (y, mon, 10), (y, mon, 5)
        elif part == "late":
            lo, hi, day = (y, mon, 20), last, (y, mon, 25)
        else:
            lo, hi, day = (y, mon, 11), (y, mon, 20), (y, mon, 15)
        _emit(found, m.start(), m.end(), day, "range", "part-month",
              m.group(0), lo=lo, hi=hi)

    # a bare month name ("in February", "March and April")
    for m in re.finditer(r"\b(" + _MONTHS_RX + r")\b(?!\s+\d)", text, re.I):
        mon = _month(m.group(1))
        y = _year_for(None, mon, 15, ref, prefer_past)
        _emit(found, m.start(), m.end(), (y, mon, 15), "month", "month",
              m.group(0))

    # relative offsets: "two weeks ago", "3 days ago", "a month ago"
    for m in re.finditer(r"\b(" + _NUM_RX + r")\s+(day|week|month|year)s?\s+ago\b",
                         text, re.I):
        n, unit = _num(m.group(1)), m.group(2).lower()
        d = _offset(ref, n, unit, sign=-1)
        _emit(found, m.start(), m.end(), d, "day", "ago", m.group(0))

    # ... and forward: "in two weeks"
    for m in re.finditer(r"\b(?:in|after)\s+(" + _NUM_RX + r")\s+"
                         r"(day|week|month|year)s?\b", text, re.I):
        n, unit = _num(m.group(1)), m.group(2).lower()
        d = _offset(ref, n, unit, sign=1)
        _emit(found, m.start(), m.end(), d, "day", "ahead", m.group(0))

    for m in re.finditer(r"\b((?:the\s+)?day\s+(?:after\s+tomorrow|before\s+yesterday)|"
                         r"yesterday|today|tonight|tomorrow)\b", text, re.I):
        w = m.group(1).lower()
        n = 2 if "after" in w else -2 if "before" in w else {
            "yesterday": -1, "today": 0, "tonight": 0, "tomorrow": 1}[w]
        _emit(found, m.start(), m.end(), add_days(ref, n), "day", "dayword",
              m.group(0))

    for m in re.finditer(r"\b(the other day)\b", text, re.I):
        _emit(found, m.start(), m.end(), add_days(ref, -3), "day", "dayword",
              m.group(0))

    # "last Saturday", "this Friday", a bare weekday
    for m in re.finditer(r"\b(last|this|next|past)\s+(" + _WEEKDAYS_RX + r")\b",
                         text, re.I):
        mod, wd = m.group(1).lower(), _WEEKDAYS[m.group(2).lower()]
        d = _weekday(ref, wd, mod)
        _emit(found, m.start(), m.end(), d, "day", "weekday", m.group(0))
    for m in re.finditer(r"\b(" + _WEEKDAYS_RX + r")\b", text, re.I):
        d = _weekday(ref, _WEEKDAYS[m.group(1).lower()], "last")
        _emit(found, m.start(), m.end(), d, "day", "weekday", m.group(0))

    for m in re.finditer(r"\b(last|this|next|past|coming)\s+"
                         r"(week|month|year)\b", text, re.I):
        mod, unit = m.group(1).lower(), m.group(2).lower()
        lo, hi = _period(ref, unit, mod)
        # ``date`` is the point an event named by the phrase happened on,
        # while ``lo``/``hi`` stay the whole calendar period for window
        # filters.  "last week" said on a Wednesday is about a week ago, not
        # the previous Monday (which is nine days back): using the period
        # start as the event day made every span to it two days short.
        if mod == "last":
            point = {"week": add_days(ref, -7), "month": add_months(ref, -1),
                     "year": (ref[0] - 1, ref[1], ref[2])}[unit]
        elif mod in ("next", "coming"):
            point = {"week": add_days(ref, 7), "month": add_months(ref, 1),
                     "year": (ref[0] + 1, ref[1], ref[2])}[unit]
        else:
            point = ref
        _emit(found, m.start(), m.end(), point, "range", "period", m.group(0),
              lo=lo, hi=hi)

    for m in re.finditer(r"\b(?:the\s+)?past\s+(" + _NUM_RX + r")\s+"
                         r"(day|week|month|year)s?\b", text, re.I):
        n, unit = _num(m.group(1)), m.group(2).lower()
        start = _offset(ref, n, unit, sign=-1)
        _emit(found, m.start(), m.end(), start, "range", "past", m.group(0),
              lo=start, hi=ref)

    # fixed-date holidays and the Easter-derived ones
    holidays = (r"valentine'?s? day|christmas(?: eve)?|"
                r"new year'?s?(?: eve| day)?|halloween|"
                r"thanksgiving|easter|ash wednesday|good friday|"
                r"mother'?s day|father'?s day|black friday|cyber monday")
    # "a week before Black Friday" names one day relative to a holiday.
    # Emitting the longer span lets the overlap rule prefer it over the bare
    # holiday mention, so the event date is the offset day, not the holiday.
    for m in re.finditer(r"\b(" + _NUM_RX + r")\s+(day|week|month|year)s?\s+"
                         r"(before|after)\s+(" + holidays + r")\b",
                         text, re.I):
        n, unit = _num(m.group(1)), m.group(2).lower()
        if n is None:
            continue
        anchor = _holiday(m.group(4), ref)
        if not anchor:
            continue
        sign = -1 if m.group(3).lower() == "before" else 1
        d = _offset(anchor, n, unit, sign=sign)
        _emit(found, m.start(), m.end(), d, "day", "relative-holiday",
              m.group(0))

    for m in re.finditer(r"\b(" + holidays + r")\b", text, re.I):
        d = _holiday(m.group(1), ref)
        if d:
            _emit(found, m.start(), m.end(), d, "day", "holiday", m.group(0))

    # longest match wins, then text order
    found.sort(key=lambda x: (-(x["end"] - x["start"]), x["start"]))
    kept = []
    for f in found:
        if any(f["start"] < k["end"] and k["start"] < f["end"] for k in kept):
            continue
        kept.append(f)
    kept.sort(key=lambda x: x["start"])
    # A weekday written beside a real date is a qualifier of it ("Monday,
    # February 27th" names one day), not a second day: drop it rather than
    # letting the weekday rule claim the Monday of the session's week.
    def _beside_date(m):
        for o in kept:
            if o is m or o["kind"] not in ("month-day", "day-month", "abs",
                                           "holiday"):
                continue
            if abs(o["start"] - m["end"]) <= 3 or abs(m["start"] - o["end"]) <= 3:
                return True
        return False
    kept = [m for m in kept if not (m["kind"] == "weekday" and _beside_date(m))]
    # A weekday without a modifier is a day of the week ("Sunday mass",
    # "Friday prayers" name an event): when the same text also writes a real
    # date, the date is what the text means and the weekday is its name.
    if any(m["precision"] == "day" and m["kind"] in
           ("month-day", "day-month", "abs", "holiday", "dayword")
           for m in kept):
        kept = [m for m in kept
                if not (m["kind"] == "weekday" and " " not in m["text"])]
    # "between March and May": an interval's second endpoint is after its
    # first, so a year-less second month that resolved earlier belongs to
    # the next year. Read ranges forward, never backward.
    for a, b in zip(kept, kept[1:]):
        gap = text[a["end"]:b["start"]]
        if not re.fullmatch(r"\s*(?:and|to|-|–|through|until)\s*", gap, re.I):
            continue
        before = text[max(0, a["start"] - 12):a["start"]].lower()
        if not re.search(r"\b(?:between|from)\s*$", before):
            continue
        if b["date"] < a["date"] and b["precision"] != "day":
            nd = b["date"]
            while nd < a["date"]:
                nd = (nd[0] + 1, nd[1], nd[2])
            lo, hi = _date_span(nd, b["precision"])
            b.update(date=nd, lo=lo, hi=hi)
    return kept


def _offset(ref, n, unit, sign):
    n = int(n or 0) * sign
    if unit == "day":
        return add_days(ref, n)
    if unit == "week":
        return add_days(ref, 7 * n)
    if unit == "month":
        return add_months(ref, n)
    return (ref[0] + n, ref[1], ref[2])


def _weekday(ref, wd, mod="last"):
    """The weekday named by a modifier, relative to ref (Monday=0)."""
    r = _mk(*ref)
    if mod == "last" or mod == "past":
        back = (r.weekday() - wd) % 7
        return _t(r - datetime.timedelta(days=back or 7))
    if mod == "next":
        ahead = (wd - r.weekday()) % 7
        return _t(r + datetime.timedelta(days=ahead or 7))
    # "this Friday": the occurrence inside ref's own Monday-based week
    monday = r - datetime.timedelta(days=r.weekday())
    return _t(monday + datetime.timedelta(days=wd))


def _period(ref, unit, mod):
    r = _mk(*ref)
    if unit == "week":
        monday = r - datetime.timedelta(days=r.weekday())
        if mod == "last":
            monday -= datetime.timedelta(days=7)
        elif mod == "next" or mod == "coming":
            monday += datetime.timedelta(days=7)
        return _t(monday), _t(monday + datetime.timedelta(days=6))
    if unit == "month":
        y, m = ref[0], ref[1]
        if mod == "last":
            y, m = (y - 1, 12) if m == 1 else (y, m - 1)
        elif mod == "next" or mod == "coming":
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        lo = (y, m, 1)
        return lo, month_range(lo)[1]
    y = ref[0] + (-1 if mod == "last" else 1 if mod in ("next", "coming") else 0)
    return (y, 1, 1), (y, 12, 31)


def _easter(y):
    """Gregorian Easter Sunday (anonymous computus), as (y, m, d)."""
    a = y % 19
    b, c = divmod(y, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return (y, month, day)


def _holiday(name, ref):
    n = name.lower().replace("'", "")
    y = ref[0]

    def near(month, day):
        """The holiday's day closest to ref, preferring the past on a tie."""
        best = None
        for yy in (y - 1, y, y + 1):
            d = _mk(yy, month, day)
            if d is None:
                continue
            key = (abs((d - _mk(*ref)).days), d > _mk(*ref))
            if best is None or key < best[0]:
                best = (key, _t(d))
        return best[1] if best else None

    if n.startswith("valentine"):
        return near(2, 14)
    if n.startswith("christmas"):
        return near(12, 24 if "eve" in n else 25)
    if n.startswith("new year"):
        return near(12, 31) if "eve" in n else near(1, 1)
    if n.startswith("halloween"):
        return near(10, 31)
    if n.startswith("thanksgiving"):
        nov = _mk(y, 11, 1)
        thursdays = [nov + datetime.timedelta(days=i)
                     for i in range(30) if (nov + datetime.timedelta(days=i)).weekday() == 3]
        return _t(thursdays[3])
    if n.startswith("black friday") or n.startswith("cyber monday"):
        nov = _mk(y, 11, 1)
        thursdays = [nov + datetime.timedelta(days=i)
                     for i in range(30)
                     if (nov + datetime.timedelta(days=i)).weekday() == 3]
        return _t(thursdays[3] + datetime.timedelta(
            days=1 if n.startswith("black") else 4))
    if n in ("easter", "good friday", "ash wednesday"):
        e = _mk(*_easter(y))
        if n == "easter":
            return _t(e)
        if n == "good friday":
            return _t(e - datetime.timedelta(days=2))
        return _t(e - datetime.timedelta(days=46))
    if n.startswith("mother"):
        may = _mk(y, 5, 1)
        sundays = [may + datetime.timedelta(days=i) for i in range(31)
                   if (may + datetime.timedelta(days=i)).weekday() == 6]
        return _t(sundays[1])
    if n.startswith("father"):
        jun = _mk(y, 6, 1)
        sundays = [jun + datetime.timedelta(days=i) for i in range(30)
                   if (jun + datetime.timedelta(days=i)).weekday() == 6]
        return _t(sundays[2])
    return None


# --------------------------------------------------------------- reading

def dates_in(text, ref, prefer_past=True):
    """Just the resolved days of mentions(), in text order."""
    return [m["date"] for m in mentions(text, ref, prefer_past)]


def first_date(text, ref, prefer_past=True):
    got = dates_in(text, ref, prefer_past)
    return got[0] if got else None


def intervals(text, ref):
    """Range mentions (a month, "last week", "the past three months")."""
    return [(m["lo"], m["hi"], m["text"])
            for m in mentions(text, ref)
            if m["precision"] in ("range", "month", "year")]


def clock_times(text):
    """(hour, minute) mentions of a time of day, 24h, in text order."""
    out = []
    for m in re.finditer(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)\b",
                         text, re.I):
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if m.group(3).lower().startswith("p") and h < 12:
            h += 12
        if m.group(3).lower().startswith("a") and h == 12:
            h = 0
        if 0 <= h < 24 and 0 <= mi < 60:
            out.append((h, mi))
    for m in re.finditer(r"\b(\d{1,2}):(\d{2})\b(?!\s*(?:am|pm))", text, re.I):
        h, mi = int(m.group(1)), int(m.group(2))
        if 0 <= h < 24 and 0 <= mi < 60:
            out.append((h, mi))
    return out


def human_days(n):
    """A day count in the archive's own units: '14 days', '5.5 weeks'."""
    n = int(n)
    if abs(n) % 7 == 0 and abs(n) >= 14:
        w = n / 7
        return "%d weeks" % w if float(w).is_integer() else "%.1f weeks" % w
    return "%d days" % n


def human_span(a, b):
    """A calendar span between two dates as a duration phrase.

    Whole years and months are read in calendar units (the way a person
    says '4 years and 9 months'), then leftover days. A span under a
    month is days, and a week-multiple keeps a week reading because the
    archive often states it that way.
    """
    if not a or not b:
        return None
    if b < a:
        a, b = b, a
    lo, hi = _mk(*a), _mk(*b)
    years = hi.year - lo.year
    probe = _add_years(lo, years)
    if probe > hi:
        years -= 1
        probe = _add_years(lo, years)
    months = (hi.year - probe.year) * 12 + hi.month - probe.month
    probe2 = _add_months_date(probe, months)
    if probe2 > hi:
        months -= 1
        probe2 = _add_months_date(probe, months)
    days = (hi - probe2).days
    parts = []
    if years:
        parts.append("%d year%s" % (years, "" if years == 1 else "s"))
    if months:
        parts.append("%d month%s" % (months, "" if months == 1 else "s"))
    if days:
        parts.append("%d day%s" % (days, "" if days == 1 else "s"))
    if not parts:
        return "0 days"
    return " and ".join(parts)


def _add_years(d, n):
    return _mk(d.year + n, d.month, min(d.day, _month_len(d.year + n, d.month)))


def _add_months_date(d, n):
    total = d.year * 12 + (d.month - 1) + n
    y, m = divmod(total, 12)
    m += 1
    return _mk(y, m, min(d.day, _month_len(y, m)))


def month_label(d):
    return "%s %d" % (_MONTH_NAME[d[1]], d[2]) if d else ""


def full_date(d):
    if not d:
        return ""
    return "%s %d, %d" % (_MONTH_NAME[d[1]], d[2], d[0])
