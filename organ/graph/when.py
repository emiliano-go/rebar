"""When a message means. Words of time are few and closed (days, months, units, numbers) and code
reads those; how they are put together is not, and the input head reads that:

    "in 5 days"  "5 days ago"  "every 5 days"  "for 5 days"  "over the last 5 days"

say the same amount five ways. The head picks SHAPE, SIDE and FROM; `resolve` is the calendar.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta

SHAPE = {
    "once": "is one moment or day at which it happens",
    "stretch": "is a whole stretch of days that it falls in or covers",
    "repeat": "comes round again and again",
    "length": "is only how long something takes, not when it is",
    "none": "is not there: a word that can name a day or a month means something else here",
}
SIDE = {
    "ahead": "lies after the point it is counted from: still to come, or later than it",
    "back": "lies before the point it is counted from: already past, or earlier than it",
    "here": "is the one going on right now",
}
FROM = {
    "now": "is counted from the moment of speaking",
    "stated": "is counted from another day that the message names",
    "itself": "is a day of the calendar, not counted from anything",
}
SETS = {"shape": SHAPE, "side": SIDE, "from": FROM}
UNITS = ("day", "week", "month", "year")


@dataclass(frozen=True)
class When:
    """What was said about when, before the calendar is asked."""

    shape: str
    side: str = "ahead"
    counted: str = "now"            # a key of FROM
    amount: int | None = None
    unit: str | None = None
    weekday: int | None = None      # Monday is 0
    month: int | None = None
    day: int | None = None
    year: int | None = None


@dataclass(frozen=True)
class Days:
    start: date | None = None
    end: date | None = None
    every: tuple[int, str] | None = None        # (2, "week")


def shift(day: date, amount: int, unit: str) -> date:
    """That many units away; the 31st becomes the last day of a shorter month."""
    if unit in ("day", "week"):
        return day + timedelta(days=amount * (7 if unit == "week" else 1))
    months = day.month - 1 + amount * (12 if unit == "year" else 1)
    year, month = day.year + months // 12, months % 12 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def whole(day: date, unit: str) -> tuple[date, date]:
    """The calendar week, month or year a day is in."""
    first = {"day": day, "week": day - timedelta(days=day.weekday()), "month": day.replace(day=1), "year": day.replace(month=1, day=1)}[unit]
    return first, shift(first, 1, unit) - timedelta(days=1)


def _named(said: When, today: date, side: str) -> date | None:
    """The day of the calendar the message names, on the side it is said to lie."""
    if said.weekday is not None:
        away = (said.weekday - today.weekday()) % 7
        return today + timedelta(days=away - 7 if side == "back" else away)
    if said.day is None:
        return None
    if said.month is None:      # "the 12th": of this month, or of the nearest one that has it
        step = -1 if side == "back" else 1
        for n in range(13):
            first = shift(today.replace(day=1), step * n, "month")
            if said.day <= calendar.monthrange(first.year, first.month)[1]:
                found = first.replace(day=said.day)
                if (found <= today) if side == "back" else (found >= today):
                    return found
        return None
    years = [said.year] if said.year else range(today.year - 8, today.year + 9)
    found = [date(y, said.month, said.day) for y in years if said.day <= calendar.monthrange(y, said.month)[1]]
    if said.year or not found:
        return found[0] if found else None
    return max(d for d in found if d <= today) if side == "back" else min(d for d in found if d >= today)


def resolve(said: When, today: date) -> Days:
    """The calendar's answer. An empty `Days` says the words do not name a day."""
    sign = {"ahead": 1, "back": -1, "here": 0}[said.side]
    if said.shape == "length":
        return Days()
    if said.shape == "repeat":
        named = _named(said, today, "ahead")
        unit = said.unit or ("week" if said.weekday is not None else "year" if said.month else "month")
        return Days(named or today, None, (said.amount or 1, unit))
    if said.counted == "itself":
        if said.day is None and said.weekday is None and said.month:        # "in March"
            years = [said.year] if said.year else range(today.year - 1, today.year + 2)
            months = [whole(date(y, said.month, 1), "month") for y in years]
            fits = [m for m in months if said.year or (m[0] <= today if said.side == "back" else m[1] >= today)]
            return Days(*(fits[-1] if said.side == "back" else fits[0]))
        day = _named(said, today, said.side)
        return Days(day, day) if day else Days()
    base = today if said.counted == "now" else _named(said, today, "ahead")
    if base is None or said.unit is None:
        return Days()
    if said.shape == "once":
        day = shift(base, sign * (1 if said.amount is None else said.amount), said.unit)
        return Days(day, day)
    if said.amount is None:     # "this week", "next month"
        return Days(*whole(shift(base, sign, said.unit), said.unit))
    edge = shift(base, sign * said.amount, said.unit)
    return Days(base, edge - timedelta(days=1)) if sign > 0 else Days(edge, base)


DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")
NUMBERS = {w: n for n, w in enumerate("one two three four five six seven eight nine ten eleven twelve".split(), 1)}
NEAR = {"today": 0, "tonight": 0, "tomorrow": 1, "yesterday": -1}
_WORD = re.compile(r"[a-z]+|\d+")


def _is(word: str, name: str) -> bool:
    """The name, its plural, or its usual short form."""
    return word.rstrip("s") == name.rstrip("s") or 3 <= len(word) < len(name) and word in (name[:3], name[:4], name[:5])


def closed(text: str) -> dict:
    """The words of time in the message that belong to closed sets, whatever they are doing there."""
    out: dict = {}
    words = _WORD.findall(text.lower())
    for i, word in enumerate(words):
        number = int(word) if word.isdigit() else NUMBERS.get(word)
        after, before = words[i + 1] if i + 1 < len(words) else "", words[i - 1] if i else ""
        unit = next((u for u in UNITS if word in (u, u + "s")), None)
        month = next((m for m, name in enumerate(MONTHS, 1) if _is(word, name)), None)
        weekday = next((d for d, name in enumerate(DAYS) if _is(word, name)), None)
        if word in NEAR:
            out.setdefault("near", NEAR[word])
        elif unit:
            out.setdefault("unit", unit)
        elif weekday is not None:
            out.setdefault("weekday", weekday)
        elif month:
            out.setdefault("month", month)
        elif number and after.rstrip("s") in UNITS:
            out.setdefault("amount", number)
        elif number and 1900 <= number <= 2200:
            out.setdefault("year", number)
        elif number and number <= 31 and (after in ("st", "nd", "rd", "th", "of") or any(_is(w, m) for w in (before, after) for m in MONTHS)):
            out.setdefault("day", number)
    return out


def read(choose, text: str) -> When | None:
    """What the message says about when; None when it has no word of time. `choose(set, text)` is
    the head: which description of SHAPE, SIDE or FROM fits (organ.graph.meaning.choose)."""
    said = closed(text)
    if "near" in said:
        n = said["near"]
        return When("once", "back" if n < 0 else "ahead" if n else "here", "now", abs(n), "day")
    if not said.keys() & {"unit", "weekday", "month", "day"}:
        return None
    shape = choose("shape", text)
    if shape == "none":
        return None
    return When(shape, choose("side", text), choose("from", text), **said)
