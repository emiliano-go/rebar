"""Meetings and reminders: add, query by period with recurrence, and days until a date.

The store is injected. Its two archives are the ones rebar's record and jobs tools already
keep: `meetings` (one row per meeting) and `jobs` (standing jobs; a reminder is a job with
kind "remind" and a schedule). Rows here use the same field names, so the existing tools
read what this module writes. Nothing here runs a reminder: a reminder only becomes a job
after the user confirms it, and that confirmation is the caller's job.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, tzinfo
from typing import Any, Iterable, Optional, Protocol

from organ.internal.timex import days_until

MEETINGS = "meetings"
JOBS = "jobs"
#: Recurrence the jobs runner can run by itself. Weekly and monthly reminders are not among
#: them, so they are refused here instead of being stored as a schedule nothing runs.
REMINDER_REPEATS = (None, "daily", "weekdays")


class ScheduleError(Exception):
    """A typed refusal: `reason` is a stable word the caller can act on."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class Store(Protocol):
    """The two archives. `create` stores one new row through the owner's own write path and
    returns the row as stored (with its id). It raises ScheduleError when that path refuses."""

    def load(self, archive: str) -> list[dict[str, Any]]: ...

    def create(self, archive: str, record: dict[str, Any]) -> dict[str, Any]: ...

    def remove(self, archive: str, row: dict[str, Any]) -> None:
        """Delete one stored row through the owner's own delete. It raises ScheduleError when
        that path refuses."""
        ...


@dataclass(frozen=True)
class Entry:
    """One occurrence on one day: a meeting or a reminder."""

    kind: str  # "meeting" | "reminder"
    ref: str
    title: str
    day: date
    start: Optional[time]
    who: str = ""
    location: str = ""


def _hhmm(value: Optional[time]) -> str:
    return "" if value is None else f"{value.hour:02d}:{value.minute:02d}"


def add_meeting(store: Store, *, title: str, day: date, start: Optional[time], who: str = "",
                location: str = "") -> dict[str, Any]:
    """One meeting. The meetings record has no end time or repeat field, so neither is stored
    here; a caller that has them must say so instead of storing a partial meeting."""
    if start is None:
        raise ScheduleError("missing_time")
    fields: dict[str, Any] = {"title": title, "date": day.isoformat(), "time": _hhmm(start)}
    if who:
        fields["who"] = who
    if location:
        fields["location"] = location
    return store.create(MEETINGS, fields)


def reminder_schedule(day: date, start: Optional[time], repeat: Optional[str],
                      tz: tzinfo) -> dict[str, Any]:
    if repeat not in REMINDER_REPEATS:
        raise ScheduleError("unsupported_recurrence")
    if start is None:
        raise ScheduleError("missing_time")
    if repeat is None:
        return {"kind": "once",
                "ts": datetime.combine(day, start, tzinfo=tz).timestamp()}
    return {"kind": repeat, "hh": start.hour, "mm": start.minute}


def add_reminder(store: Store, *, note: str, schedule: dict[str, Any]) -> dict[str, Any]:
    """A standing reminder job. The caller must have the user's yes first."""
    return store.create(JOBS, {"kind": "remind", "note": note, "schedule": schedule,
                               "enabled": True})


def _from_schedule(schedule: dict[str, Any], tz: tzinfo) -> tuple[Optional[date], Optional[time],
                                                                str]:
    """(one date or None for a recurring one, clock time, repeat word) of a stored schedule."""
    kind = schedule.get("kind")
    if kind == "once":
        moment = datetime.fromtimestamp(float(schedule["ts"]), tz)
        return moment.date(), moment.time().replace(second=0, microsecond=0), "once"
    if kind in ("daily", "weekdays"):
        return None, time(int(schedule["hh"]), int(schedule["mm"])), kind
    return None, None, str(kind)


def _occurs(repeat: str, first: Optional[date], day: date) -> bool:
    """Whether a recurring row falls on `day`. `first` is the row's own date, if it has one."""
    if first is not None and day < first:
        return False
    if repeat == "daily":
        return True
    if repeat == "weekdays":
        return day.weekday() < 5
    if repeat.startswith("weekly:"):
        return day.weekday() == int(repeat.split(":", 1)[1])
    if repeat.startswith("monthly:"):
        return day.day == int(repeat.split(":", 1)[1])
    return False


def _days(start: date, end: date) -> Iterable[date]:
    for offset in range((end - start).days + 1):
        yield start + timedelta(days=offset)


def _meeting_entries(rows: list[dict[str, Any]], start: date, end: date) -> list[Entry]:
    out: list[Entry] = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("date"):
            continue
        first = date.fromisoformat(str(row["date"]))
        clock = str(row.get("time") or "")
        at = time.fromisoformat(clock) if clock else None
        repeat = str(row.get("repeat") or "")
        for day in _days(start, end):
            if (repeat and _occurs(repeat, first, day)) or (not repeat and day == first):
                out.append(Entry("meeting", str(row.get("id", "")), str(row.get("title", "")),
                                 day, at, str(row.get("who", "")), str(row.get("location", ""))))
    return out


def _reminder_entries(rows: list[dict[str, Any]], start: date, end: date, tz: tzinfo,
                      floor: Optional[date]) -> list[Entry]:
    out: list[Entry] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("kind") != "remind":
            continue
        schedule = row.get("schedule")
        if not isinstance(schedule, dict):
            continue
        once_day, clock, repeat = _from_schedule(schedule, tz)
        if repeat == "once":
            if once_day is not None and start <= once_day <= end:
                out.append(Entry("reminder", str(row.get("id", "")), str(row.get("note", "")),
                                 once_day, clock))
            continue
        if repeat not in REMINDER_REPEATS[1:]:
            continue
        for day in _days(max(start, floor) if floor else start, end):
            if _occurs(repeat, None, day):
                out.append(Entry("reminder", str(row.get("id", "")), str(row.get("note", "")),
                                 day, clock))
    return out


def _order(entries: list[Entry]) -> list[Entry]:
    return sorted(entries, key=lambda e: (e.day, e.start or time.min, e.kind, e.ref))


def query(store: Store, start: date, end: date, tz: tzinfo,
          floor: Optional[date] = None) -> list[Entry]:
    """Meetings and reminders on each day from `start` to `end`, both inclusive, in order.

    A recurring reminder has no start date of its own, so `floor` (usually today) keeps its
    past occurrences out of the answer.
    """
    if end < start:
        raise ScheduleError("empty_period")
    meetings = _meeting_entries(store.load(MEETINGS), start, end)
    reminders = _reminder_entries(store.load(JOBS), start, end, tz, floor)
    return _order(meetings + reminders)


def find(store: Store, words: str, today: date, tz: tzinfo) -> list[Entry]:
    """Entries whose title, person or place contains every word of `words` as a whole word.

    Whole words only: "call" does not match "install" or "callback", so a cancel asking for
    one item names only the item that has that word.
    """
    wanted = [w for w in words.casefold().split() if w]
    if not wanted:
        return []
    patterns = [re.compile(r"\b" + re.escape(w) + r"\b") for w in wanted]
    seen: dict[tuple[str, str], Entry] = {}
    for entry in query(store, today - timedelta(days=366), today + timedelta(days=366), tz):
        label = f"{entry.title} {entry.who} {entry.location}".casefold()
        if all(p.search(label) for p in patterns):
            seen.setdefault((entry.kind, entry.ref), entry)
    return list(seen.values())


def days_until_entry(entry: Entry, today: date) -> int:
    return days_until(entry.day, today)
