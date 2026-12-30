"""When something already happened: "yesterday", "last week", "two days ago", "on monday". timex.py reads
what is still to come, so there "monday" is the next one."""
from __future__ import annotations

import re
from datetime import datetime, timedelta

from organ.internal.timex import Ambiguous, read_period

_NUMBERS = {w: n for n, w in enumerate("zero one two three four five six seven eight nine ten".split())} | {"a": 1, "an": 1, "couple": 2, "few": 4, "several": 6}
_DAYS = {"hour": 1 / 24, "day": 1, "week": 7, "month": 30.5, "year": 365.25}
_COUNT = r"(?:a )?(\d+|%s)(?: of)?" % "|".join(_NUMBERS)
_AGO = re.compile(r"\b%s (hour|day|week|month|year)s? (?:ago|back)\b" % _COUNT)
_PAST = re.compile(r"\b(?:last|past) (?:(\d+|%s) )?(hour|day|week|month|year)s?\b" % "|".join(_NUMBERS))
_THIS = re.compile(r"\bthis (morning|afternoon|evening)\b|\bearlier today\b")


# the words a time is told with: they describe no file by themselves
WORDS = frozenset(_NUMBERS) | {w + s for w in _DAYS for s in ("", "s")} | frozenset(
    """yesterday today tonight earlier last past ago back this morning afternoon evening weekend monday tuesday wednesday thursday friday
    saturday sunday january february march april may june july august september october november december""".split())


def _number(word: str) -> int:
    return int(word) if word.isdigit() else _NUMBERS[word]


def read(text: str, now: datetime) -> tuple[datetime, datetime] | None:
    """(from, to) of the time named, both in the past or now. None when none is named."""
    low = " ".join(text.lower().split())
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if m := _AGO.search(low):
        days, unit = _number(m[1]) * _DAYS[m[2]], _DAYS[m[2]]
        middle = now - timedelta(days=days)
        return middle - timedelta(days=max(unit, 1)), min(middle + timedelta(days=max(unit, 1)), now)
    if m := _PAST.search(low):
        n, unit = _number(m[1]) if m[1] else 1, _DAYS[m[2]]
        # "last week" said on a Tuesday can mean the seven days gone or the week before this one
        return midnight - timedelta(days=n * unit + (min(unit, 31) if not m[1] and unit >= 1 else 0)), now
    if _THIS.search(low):
        return midnight, now
    got = read_period(low, now)
    if got is None or isinstance(got, Ambiguous):
        return None
    start, end = got.start, got.end
    if start > now.date():
        length = (end - start).days
        if re.search(r"\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b", low):
            while start > now.date():
                start -= timedelta(days=7)
        else:
            start = start.replace(year=start.year - 1)
        end = start + timedelta(days=length)
    at = lambda day: midnight.replace(year=day.year, month=day.month, day=day.day)
    return at(start), min(at(end) + timedelta(days=1), now)
