"""Exact reading of dates, times, ranges, periods and recurrence in English.

Every reading takes an injected aware `now`; its tzinfo is the user's timezone. Nothing
reads the clock. A phrase that can mean two things returns `Ambiguous` with the candidates,
it is never resolved by a guess. Dates without a year resolve to the next occurrence on or
after today, so a future date is never put in the past.
"""
from __future__ import annotations

from core_py.voice_lines import month_name, say, time_words, weekday_name

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Optional

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december")
_MONTH_NUMBER = {name: i + 1 for i, name in enumerate(MONTHS)}
_MONTH_NUMBER.update({name[:3]: i + 1 for i, name in enumerate(MONTHS)})
_MONTH_NUMBER["sept"] = 9
_WEEKDAY_NUMBER = {name: i for i, name in enumerate(WEEKDAYS)}
_WEEKDAY_NUMBER.update({name[:3]: i for i, name in enumerate(WEEKDAYS)})
_NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                 "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
                 "twelve": 12, "fifteen": 15, "thirty": 30, "sixty": 60}
_DAY_ALT = "|".join(sorted(_WEEKDAY_NUMBER, key=len, reverse=True))
_MONTH_ALT = "|".join(sorted(_MONTH_NUMBER, key=len, reverse=True))
_FULL_MONTH_ALT = "|".join(m for m in MONTHS if m != "may")
_NUM = "(?:" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r"|\d{1,3})"
_ORD = r"(?:st|nd|rd|th)?"


@dataclass(frozen=True)
class Ambiguous:
    """A reading that needs the user to choose.

    `candidates` are labels to show. `values[i]` is the text that replaces `token` in the
    sentence when option i is chosen; each value reads without ambiguity.
    """

    reason: str
    candidates: tuple[str, ...] = ()
    values: tuple[str, ...] = ()
    token: str = ""


@dataclass(frozen=True)
class Reading:
    """What one sentence says about when. Unset fields were not stated."""

    day: Optional[date] = None
    start: Optional[time] = None
    end: Optional[time] = None
    repeat: Optional[str] = None  # "daily" | "weekdays" | "weekly:<0-6>" | "monthly:<1-31>"
    problem: Optional[Ambiguous] = None
    rest: str = ""  # the sentence with the when-phrases blanked out
    day_stated: bool = False  # the day came from words, not from a time-only default


@dataclass(frozen=True)
class Period:
    """A closed range of days, both ends inclusive."""

    start: date
    end: date
    label: str


def _aware(now: datetime) -> datetime:
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be a timezone-aware datetime")
    return now


def _norm(text: str) -> str:
    low = text.casefold().replace("’", "'").replace("–", "-")
    return " " + re.sub(r"\s+", " ", low).strip() + " "


def _blank(work: str, match: re.Match) -> str:
    return work[:match.start()] + " " * (match.end() - match.start()) + work[match.end():]


def next_on_or_after_weekday(weekday: int, today: date) -> date:
    return today + timedelta(days=(weekday - today.weekday()) % 7)


def next_month_day(month: int, day: int, today: date) -> Optional[date]:
    """The next date on or after `today` with this month and day, or None if none exists."""
    for year in range(today.year, today.year + 9):
        try:
            found = date(year, month, day)
        except ValueError:
            continue
        if found >= today:
            return found
    return None


def next_day_of_month(day: int, today: date) -> Optional[date]:
    for offset in range(0, 13):
        year, month = today.year + (today.month - 1 + offset) // 12, \
            (today.month - 1 + offset) % 12 + 1
        try:
            found = date(year, month, day)
        except ValueError:
            continue
        if found >= today:
            return found
    return None


def days_until(target: date, today: date) -> int:
    return (target - today).days


def say_day(day: date, today: date) -> str:
    """Short words for a day: today, tomorrow, or weekday and date."""
    delta = (day - today).days
    if delta == 0:
        return say(None, "date.today")
    if delta == 1:
        return say(None, "date.tomorrow")
    return say(None, "date.short", weekday=weekday_name(day.weekday(), True),
               day=day.day, month=month_name(day.month, True), year=day.year)


def say_time(value: time) -> str:
    return time_words(value)


def _clock(hour: int, minute: int, meridiem: Optional[str], colon: bool) -> list[time]:
    """Candidate times for one clock reading. Empty when the clock is impossible."""
    if minute > 59:
        return []
    if meridiem:
        if not 1 <= hour <= 12:
            return []
        return [time(hour % 12 + (12 if meridiem == "pm" else 0), minute)]
    if hour == 0 or hour >= 13:
        return [time(hour, minute)] if hour <= 23 else []
    if hour == 12 and not colon:
        return [time(12, 0), time(0, 0)]
    if hour == 12:
        return [time(12, minute), time(0, minute)]
    return [time(hour, minute), time(hour + 12, minute)]


_TIME_CORE = (r"(\d{1,2})(?::(\d{2}))?\s*([ap]\.?\s?m\b\.?|noon|midnight)?")
_TIME_RANGE = re.compile(
    r"\b(?:(?:from|at)\s+)?" + _TIME_CORE + r"\s*(?:-|to|until|till|through|thru)\s*" + _TIME_CORE
    + r"(?![\d:])")
_TIME_ONE = re.compile(r"\b(?:(at|by|from|until|till)\s+)?" + _TIME_CORE + r"(?![\d/:]|\.\d)")
_NOON_MIDNIGHT = re.compile(r"\b(noon|midnight)\b")


def _meridiem(token: Optional[str]) -> Optional[str]:
    if not token:
        return None
    if token in ("noon",):
        return "noon"
    if token in ("midnight",):
        return "midnight"
    return "am" if token.startswith("a") else "pm"


def _one_time(hour: str, minute: str, mer: Optional[str], prefix: Optional[str]) -> list[time]:
    mer_value = _meridiem(mer)
    if mer_value in ("noon", "midnight"):
        return [time(12, 0) if mer_value == "noon" else time(0, 0)]
    return _clock(int(hour), int(minute or 0), mer_value, bool(minute))


def _time_problem(candidates: list[time], token: str) -> Ambiguous:
    labels = tuple(say_time(c) for c in candidates)
    return Ambiguous("time_of_day", labels, labels, token)


#: A part of the day ("in the morning", "this evening", "at night", "tonight"). It narrows
#: a bare clock reading ("10 in the morning") to the hours it names.
_PERIOD = re.compile(r"\b(?:in the |this |during the |at |early |late )?"
                     r"(morning|afternoon|evening|night|tonight)\b")
_PERIOD_HOURS = {
    "morning": lambda h: 5 <= h < 12,
    "afternoon": lambda h: 12 <= h < 17,
    "evening": lambda h: 17 <= h < 24,
    "night": lambda h: h >= 21 or h < 5,
    "tonight": lambda h: h >= 17 or h < 5,
}


def _period_of(work: str) -> Optional[str]:
    found = _PERIOD.search(work)
    return found.group(1) if found else None


def _in_period(candidates: list[time], period: Optional[str]) -> list[time]:
    """The candidates inside the stated part of the day, or all of them when none is."""
    if not period:
        return candidates
    fitting = [c for c in candidates if _PERIOD_HOURS[period](c.hour)]
    return fitting or candidates


def _read_times(work: str, problems: list[Ambiguous], period: Optional[str] = None
                ) -> tuple[Optional[time], Optional[time], str]:
    """Find the first time or time range in `work`. Returns (start, end, work-with-span-blanked)."""
    phrase = _PERIOD.search(work)
    if phrase:
        work = _blank(work, phrase)
    found = _TIME_RANGE.search(work)
    if found and (found.group(3) or found.group(6) or ":" in found.group(0) or found.group(0)):
        return _range(work, found, problems)
    for m in _NOON_MIDNIGHT.finditer(work):
        return time(12, 0) if m.group(1) == "noon" else time(0, 0), None, _blank(work, m)
    for m in _TIME_ONE.finditer(work):
        prefix, hour, minute, mer = m.group(1), m.group(2), m.group(3), m.group(4)
        cands = _one_time(hour, minute, mer, prefix)
        if not (prefix or minute or mer):
            # a bare hour counts only when the stated part of the day settles it
            if period is None or len(_in_period(cands, period)) != 1:
                continue
        cands = _in_period(cands, period) if len(cands) > 1 else cands
        if len(cands) == 1:
            return cands[0], None, _blank(work, m)
        if not cands:
            problems.append(Ambiguous("invalid_time", ()))
            return None, None, _blank(work, m)
        problems.append(_time_problem(cands, m.group(0).strip()))
        return None, None, _blank(work, m)
    return None, None, work


def _range(work: str, m: re.Match, problems: list[Ambiguous]):
    h1, m1, mer1, h2, m2, mer2 = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5), \
        m.group(6)
    end_cands = _one_time(h2, m2, mer2, None)
    if len(end_cands) != 1:
        problems.append(Ambiguous("time_range", ()) if end_cands else Ambiguous("invalid_time", ()))
        return None, None, _blank(work, m)
    end = end_cands[0]
    if mer1:
        start_cands = _one_time(h1, m1, mer1, None)
    else:
        start_cands = _clock(int(h1), int(m1 or 0), None, bool(m1))
        if mer2 and start_cands:
            # "4-5pm": the start takes the end's half of the day when that keeps it before end
            half = [c for c in start_cands if (c.hour >= 12) == (end.hour >= 12)]
            start_cands = half or start_cands
    before = [c for c in start_cands if c < end]
    if len(before) == 1:
        return before[0], end, _blank(work, m)
    if len(start_cands) == 2 and len(before) == 2:
        labels = tuple(f"{say_time(c)} to {say_time(end)}" for c in start_cands)
        values = tuple(f"{say_time(c)}-{say_time(end)}" for c in start_cands)
        problems.append(Ambiguous("time_of_day", labels, values, m.group(0).strip()))
    else:
        problems.append(Ambiguous("time_range", ()))
    return None, None, _blank(work, m)


_IN_AMOUNT = re.compile(
    rf"\bin ({_NUM}) (minutes?|mins?|hours?|hrs?|days?|weeks?)\b")
_AFTER = re.compile(
    rf"\b(day after tomorrow|tomorrow|today|tonight|yesterday)\b")
_EVERY_WEEKDAY = re.compile(rf"\bevery ({_DAY_ALT})s?\b")
_ON_WEEKDAYS = re.compile(rf"\b(?:on )?({'|'.join(WEEKDAYS)})s\b")     # "on tuesdays" repeats
_NEXT_WEEKDAY = re.compile(rf"\bnext ({_DAY_ALT})\b")
_LAST_WEEKDAY = re.compile(rf"\blast ({_DAY_ALT})\b")
_THIS_WEEKDAY = re.compile(rf"\b(?:this |on )?({_DAY_ALT})\b")
_EVERY_MONTHLY = re.compile(rf"\bevery month on the (\d{{1,2}}){_ORD}\b")
_EVERY_WORD = re.compile(r"\bevery (day|weekday|week|month|year|\d+)\b")
_DAILY = re.compile(r"\b(daily|every day|each day)\b")
_WEEKDAYS_WORD = re.compile(r"\b(weekdays|every weekday|each weekday)\b")
_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_SLASH = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}|\d{2}))?\b")
_MONTH_FIRST = re.compile(rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}}){_ORD}(?:,?\s+(\d{{4}}))?\b")
_DAY_FIRST = re.compile(
    rf"\b(?:the\s+)?(\d{{1,2}}){_ORD}\s+(?:of\s+)?({_MONTH_ALT})\.?(?:,?\s+(\d{{4}}))?\b")
_ORDINAL_DAY = re.compile(
    r"\b(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)\b|\bthe (\d{1,2})\b(?!\s*(?:am|pm|:|/))")


def _unit_delta(amount: str, unit: str) -> timedelta:
    n = _NUMBER_WORDS[amount] if amount in _NUMBER_WORDS else int(amount)
    if unit.startswith("min"):
        return timedelta(minutes=n)
    if unit.startswith("h"):
        return timedelta(hours=n)
    if unit.startswith("day"):
        return timedelta(days=n)
    return timedelta(weeks=n)


def read_when(text: str, now: datetime) -> Reading:
    """Read the date, time, range or recurrence stated in one sentence."""
    now = _aware(now)
    tz = now.tzinfo
    today = now.date()
    work = _norm(text)
    period = _period_of(work)  # read before "tonight" is taken as a day below
    problems: list[Ambiguous] = []
    day: Optional[date] = None
    repeat: Optional[str] = None
    start: Optional[time] = None

    m = _IN_AMOUNT.search(work)
    if m:
        delta = _unit_delta(m.group(1), m.group(2))
        work = _blank(work, m)
        if m.group(2).startswith(("min", "h")):
            moment = (now.astimezone(timezone.utc) + delta).astimezone(tz)
            day, start = moment.date(), moment.time().replace(second=0, microsecond=0)
        else:
            day = today + delta

    m = _EVERY_MONTHLY.search(work)
    if m and repeat is None:
        n = int(m.group(1))
        repeat, day = f"monthly:{n}", next_day_of_month(n, today)
        work = _blank(work, m)
    m = _EVERY_WEEKDAY.search(work) or _ON_WEEKDAYS.search(work)
    if m and repeat is None:
        n = _WEEKDAY_NUMBER[m.group(1)]
        repeat, day = f"weekly:{n}", next_on_or_after_weekday(n, today)
        work = _blank(work, m)
    m = _WEEKDAYS_WORD.search(work)
    if m and repeat is None:
        repeat = "weekdays"
        work = _blank(work, m)
    m = _DAILY.search(work)
    if m and repeat is None:
        repeat = "daily"
        work = _blank(work, m)
    m = _EVERY_WORD.search(work)
    if m and repeat is None:
        problems.append(Ambiguous("unsupported_recurrence", ()))
        work = _blank(work, m)

    if day is None:
        m = _AFTER.search(work)
        if m:
            word = m.group(1)
            day = {"tomorrow": today + timedelta(days=1), "today": today,
                   "tonight": today, "yesterday": today - timedelta(days=1),
                   "day after tomorrow": today + timedelta(days=2)}[word]
            work = _blank(work, m)

    if day is None and repeat is None:
        m = _LAST_WEEKDAY.search(work)
        if m:
            back = (today.weekday() - _WEEKDAY_NUMBER[m.group(1)]) % 7 or 7
            day = today - timedelta(days=back)
            work = _blank(work, m)
    if day is None and repeat is None:
        m = _NEXT_WEEKDAY.search(work)
        if m:
            n = _WEEKDAY_NUMBER[m.group(1)]
            if n == today.weekday():
                later = today + timedelta(days=7)
                labels = (say_day(today, today), say_day(later, today))
                problems.append(Ambiguous("same_weekday", labels,
                                          (today.isoformat(), later.isoformat()), m.group(0)))
            else:
                day = next_on_or_after_weekday(n, today + timedelta(days=1))
            work = _blank(work, m)
    if day is None and repeat is None:
        m = _THIS_WEEKDAY.search(work)
        if m:
            day = next_on_or_after_weekday(_WEEKDAY_NUMBER[m.group(1)], today)
            work = _blank(work, m)

    if day is None:
        found = _ISO.search(work)
        if found:
            day = _exact(int(found.group(1)), int(found.group(2)), int(found.group(3)), problems)
            work = _blank(work, found)
    if day is None:
        found = _SLASH.search(work)
        if found:
            day = _numeric_slash(found, today, problems)
            work = _blank(work, found)
    if day is None:
        found = _MONTH_FIRST.search(work)
        if found:
            day = _named(_MONTH_NUMBER[found.group(1)], int(found.group(2)), found.group(3),
                         today, problems)
            work = _blank(work, found)
    if day is None:
        found = _DAY_FIRST.search(work)
        if found:
            day = _named(_MONTH_NUMBER[found.group(2)], int(found.group(1)), found.group(3),
                         today, problems)
            work = _blank(work, found)
    if day is None and repeat is None:
        found = _ORDINAL_DAY.search(work)
        if found:
            number = int(found.group(1) or found.group(2))
            day = next_day_of_month(number, today) if 1 <= number <= 31 else None
            if day is None:
                problems.append(Ambiguous("invalid_date", ()))
            work = _blank(work, found)

    stated = day is not None
    time_start, time_end, work = _read_times(work, problems, period)
    if time_start is not None:
        start = time_start
    if start is not None and day is None and repeat is None:
        # a clock time with no day means its next occurrence
        moment = datetime.combine(today, start, tzinfo=tz)
        day = today if moment > now else today + timedelta(days=1)
    if repeat is not None and day is None:
        day = today
    problem = problems[0] if problems else None
    return Reading(day=day, start=start, end=time_end, repeat=repeat, problem=problem,
                   rest=" ".join(work.split()), day_stated=stated or repeat is not None)


def _exact(year: int, month: int, day: int, problems: list[Ambiguous]) -> Optional[date]:
    try:
        return date(year, month, day)
    except ValueError:
        problems.append(Ambiguous("invalid_date", ()))
        return None


def _numeric_slash(found: re.Match, today: date, problems: list[Ambiguous]) -> Optional[date]:
    a, b = int(found.group(1)), int(found.group(2))
    year = found.group(3)
    if year is not None and len(year) == 2:
        year = "20" + year
    if a > 12 and b <= 12:
        return _named(b, a, year, today, problems)  # day first
    if b > 12 and a <= 12:
        return _named(a, b, year, today, problems)  # month first
    if a > 12 or b > 12:
        problems.append(Ambiguous("invalid_date", ()))
        return None
    options = [d for d in (_named(b, a, year, today, []), _named(a, b, year, today, []))
               if d is not None]
    if len(options) == 2 and options[0] != options[1]:
        labels = tuple(say_day(d, today) for d in options)
        values = tuple(d.isoformat() for d in options)
        problems.append(Ambiguous("day_or_month_first", labels, values, found.group(0)))
    else:
        problems.append(Ambiguous("invalid_date", ()))
    return None


def _named(month: int, day: int, year: Optional[str], today: date,
           problems: list[Ambiguous]) -> Optional[date]:
    if year is not None:
        return _exact(int(year), month, day, problems)
    found = next_month_day(month, day, today)
    if found is None:
        problems.append(Ambiguous("invalid_date", ()))
    return found


def read_period(text: str, now: datetime) -> Optional[Period | Ambiguous]:
    """A range of days named in a question: today, next week, in March, the next 5 days.

    Returns None when the sentence names no period at all.
    """
    now = _aware(now)
    today = now.date()
    low = _norm(text)
    monday = today - timedelta(days=today.weekday())
    if re.search(r"\b(today|tonight)\b", low):
        return Period(today, today, "today")
    if re.search(r"\btomorrow\b", low):
        return Period(today + timedelta(days=1), today + timedelta(days=1), "tomorrow")
    if re.search(r"\bthis week\b", low):
        return Period(monday, monday + timedelta(days=6), "this week")
    if re.search(r"\bnext week\b", low):
        return Period(monday + timedelta(days=7), monday + timedelta(days=13), "next week")
    if re.search(r"\b(this|the) weekend\b", low):
        sat = monday + timedelta(days=5)
        return Period(sat, sat + timedelta(days=1), "this weekend")
    if re.search(r"\bnext weekend\b", low):
        sat = monday + timedelta(days=12)
        return Period(sat, sat + timedelta(days=1), "next weekend")
    if re.search(r"\bupcoming\b|\bcoming up\b", low):
        return Period(today, today + timedelta(days=6), "the next 7 days")
    m = re.search(rf"\b(?:the )?next ({_NUM}) days\b", low)
    if m:
        n = _NUMBER_WORDS.get(m.group(1)) or int(m.group(1))
        return Period(today, today + timedelta(days=n - 1), f"the next {n} days")
    if re.search(r"\bthis month\b", low):
        return _month_period(today.year, today.month, today, "this month")
    if re.search(r"\bnext month\b", low):
        year, month = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
        return _month_period(year, month, today, "next month")
    m = re.search(rf"\b({_MONTH_ALT}) (\d{{4}})\b", low)
    if m:
        month = _MONTH_NUMBER[m.group(1)]
        return _month_period(int(m.group(2)), month, today,
                             f"{MONTHS[month - 1].capitalize()} {m.group(2)}")
    m = re.search(rf"\b(?:in|during|for|of) ({_MONTH_ALT})\b|\b({_FULL_MONTH_ALT})\b", low)
    if m:
        month = _MONTH_NUMBER[m.group(1) or m.group(2)]
        name = MONTHS[month - 1].capitalize()
        if month == today.month:
            return Ambiguous("month_this_or_next_year",
                             (f"this {name} ({today.year})", f"{name} {today.year + 1}"),
                             (f"{name} {today.year}", f"{name} {today.year + 1}"), m.group(0))
        year = today.year if month > today.month else today.year + 1
        return _month_period(year, month, today, name)
    reading = read_when(text, now)
    if reading.problem is not None:
        return reading.problem
    if reading.day is not None:
        return Period(reading.day, reading.day, say_day(reading.day, today))
    return None


def _month_period(year: int, month: int, today: date, label: str) -> Period:
    first = date(year, month, 1)
    after = date(year + (month // 12), month % 12 + 1, 1)
    return Period(first, after - timedelta(days=1), label)


def answer_json(text: str) -> Optional[str]:
    """The first selected label of a question card's answer, if `text` is one."""
    import json
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    answers = data.get("answers") if isinstance(data, dict) else None
    if not isinstance(answers, list) or not answers:
        return None
    first = answers[0]
    selected = first.get("selected") if isinstance(first, dict) else None
    if isinstance(selected, list) and selected and isinstance(selected[0], str):
        return selected[0]
    return None
