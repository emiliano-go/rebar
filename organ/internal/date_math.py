"""Calendar arithmetic in code: the weekday of a date, the days between two dates, and the date a
number of days before or after another. Dates are read as ISO (2027-03-15) or as "March 15, 2027".
Nothing here is a model: the answer is the calendar's."""
from __future__ import annotations

import datetime as dt
import re

_ISO = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december")
_WORDED = re.compile(r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
                     re.IGNORECASE)
_DAYS = re.compile(r"\b(\d{1,4})\s+(?:more\s+)?days?\b", re.IGNORECASE)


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


def solve(text: str) -> tuple[str, list[str]] | None:
    """(answer, working) for a calendar question, or None when this is not one."""
    low = text.lower()
    found = dates(text)
    if not found:
        return None
    if re.search(r"\bday of the week\b|\bwhat weekday\b", low) and len(found) == 1:
        day = found[0][1]
        name = day.strftime("%A")
        return name, [f"{day.isoformat()} is a {name}."]
    if re.search(r"\bhow many days\b", low) and len(found) >= 2:
        a, b = found[0][1], found[1][1]
        n = abs((b - a).days)
        return f"{n} days", [f"{b.isoformat()} - {a.isoformat()} = {n} days."]
    offset = _DAYS.search(text)
    if offset and found and re.search(r"\bwhat (?:date|day)\b", low):
        k = int(offset[1])
        base = found[0][1]
        if re.search(r"\b(before|earlier|ago)\b", low):
            k = -k
        out = base + dt.timedelta(days=k)
        return out.isoformat(), [f"{base.isoformat()} {'+' if k >= 0 else '-'} {abs(k)} days "
                                 f"= {out.isoformat()}."]
    return None
