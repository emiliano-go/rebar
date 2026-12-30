"""Calendar arithmetic in code: the weekday of a date, the days between two dates, and the date a
number of days before or after another. Dates are read as ISO (2027-03-15) or as "March 15, 2027".
Nothing here is a model: the answer is the calendar's."""
from __future__ import annotations

import calendar
import datetime as dt
import re

from organ.internal import timex

_ISO = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december")
_WORDED = re.compile(r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
                     re.IGNORECASE)
_SPAN = re.compile(r"\b(\d{1,4}|an?|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:more\s+)?"
                   r"(day|week|month|year)s?\b", re.IGNORECASE)
_NUMBERS = {w: n for n, w in enumerate(("one", "two", "three", "four", "five", "six", "seven", "eight",
                                        "nine", "ten"), 1)} | {"a": 1, "an": 1}
#: Days with a name and a fixed place in the calendar.
_NAMED = {"christmas eve": (12, 24), "christmas": (12, 25), "xmas": (12, 25), "new year's eve": (12, 31),
          "new years eve": (12, 31), "new year": (1, 1), "valentine": (2, 14), "halloween": (10, 31)}


def _shift(day: dt.date, amount: int, unit: str) -> dt.date:
    """That many days, weeks, months or years away; the 31st becomes the month's last day."""
    if unit in ("day", "week"):
        return day + dt.timedelta(days=amount * (7 if unit == "week" else 1))
    months = day.month - 1 + amount * (12 if unit == "year" else 1)
    year, month = day.year + months // 12, months % 12 + 1
    return dt.date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def _stated(text: str, now: dt.datetime) -> list[dt.date]:
    """The dates in the text: written in full, named, or in everyday words ("4 march", "friday")."""
    found = [d for _, d in dates(text)]
    if found:
        return found
    low = text.lower().replace("\u2019", "'")
    for name, (month, day) in _NAMED.items():
        if re.search(r"\b" + name + r"\b", low):
            return [timex.next_month_day(month, day, now.date())]
    read = timex.read_when(_SPAN.sub(" ", text), now)
    return [read.day] if read.day and read.day_stated and read.problem is None else []


def dates(text: str) -> list[tuple[int, dt.date]]:
    """(position, date) for every calendar date written in the text, in order."""
    found = []
    for m in _ISO.finditer(text):
        try:
            found.append((m.start(), dt.date(int(m[1]), int(m[2]), int(m[3]))))
        except ValueError:
            continue
    for m in _WORDED.finditer(text):
        try:
            month = _MONTHS.index(m[1].lower()) + 1
            found.append((m.start(), dt.date(int(m[3]), month, int(m[2]))))
        except ValueError:
            continue
    return sorted(found)


def solve(text: str, now: dt.datetime | None = None) -> tuple[str, list[str]] | None:
    """(answer, working) for a calendar question, or None when this is not one."""
    now = now or dt.datetime.now().astimezone()
    low = text.lower()
    found = _stated(text, now)
    if not found:
        return None
    if re.search(r"\bday of the week\b|\bwhat weekday\b", low) and len(found) == 1:
        name = found[0].strftime("%A")
        return name, [f"{found[0].isoformat()} is a {name}."]
    counted = re.search(r"\bhow (?:many (day|week)s|(long))\b", low)
    if counted and (len(found) >= 2 or re.search(r"\b(?:until|till|til|since)\b", low)):
        a, b = (found[0], found[1]) if len(found) >= 2 else (now.date(), found[0])
        n = abs((b - a).days)
        working = [f"{b.isoformat()} - {a.isoformat()} = {n} days."]
        if counted[1] == "week":
            weeks, left = divmod(n, 7)
            return f"{weeks} weeks" + (f" and {left} days" if left else ""), working
        return f"{n} days", working
    span = _SPAN.search(text)
    way = re.search(r"\b(before|earlier|ago|after|from|later|past)\b", low)
    if span and way and not counted and not re.search(r"\b(i|my|we|our)\b", low):    # not about records
        amount = _NUMBERS.get(span[1].lower()) or int(span[1])
        sign = -1 if way[1] in ("before", "earlier", "ago") else 1
        out = _shift(found[0], sign * amount, span[2].lower())
        return (f"{out.strftime('%A')} {out.day} {out.strftime('%B %Y')}",
                [f"{found[0].isoformat()} {'+' if sign > 0 else '-'} {span[0]} = {out.isoformat()}."])
    return None
