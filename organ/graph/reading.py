"""What a message states, read once per part inside the loop, and what a result left unused.

Only what code reads reliably: figures, a day and a time. Which thing is asked about needs a
better reading than a word rule.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, time

from organ.internal.timex import read_when

_FIGURE = re.compile(r"\d+(?:\.\d+)?")
_GROUPED = re.compile(r"(?<=\d),(?=\d{3}\b)")
_STAMP = re.compile(r"\b\d{4}-\d\d(?:-\d\d)?(?:t[\d:.]+)?\b|\b\d{1,2}:\d\d(?::\d\d)?\b", re.I)
_WORD = re.compile(r"[a-z0-9]+")
_BOOKKEEPING = frozenset({"id", "created", "created_at", "updated", "updated_at", "ts"})     # not said by anyone


def _said(value):
    """A write without its ids and stamps: a figure found there was not kept."""
    if isinstance(value, dict):
        return {k: _said(v) for k, v in value.items() if k not in _BOOKKEEPING}
    if isinstance(value, (list, tuple)):
        return [_said(v) for v in value]
    return value


def _clock(at: time) -> tuple[str, ...]:
    hour, half = at.hour % 12 or 12, "am" if at.hour < 12 else "pm"
    forms = (f"{at.hour:02d}:{at.minute:02d}", f"{hour}:{at.minute:02d} {half}", f"{hour}:{at.minute:02d}{half}")
    return forms if at.minute else (*forms, f"{hour}{half}", f"{hour} {half}")


def figures(text: str) -> set[float]:
    return {float(x) for x in _FIGURE.findall(_GROUPED.sub("", text))}


@dataclass(frozen=True)
class Reading:
    figures: frozenset[float] = frozenset()     # outside the words that say when
    day: date | None = None
    every: frozenset[float] = frozenset()       # all of them, for a date kept word for word
    when: frozenset[str] = frozenset()          # the words that said when
    at: time | None = None


def read(text: str, now: datetime | None = None) -> Reading:
    said = read_when(text, now or datetime.now().astimezone())
    stated = said.problem is None and said.repeat is None
    # words taken as "when" count as that only if a day, a time or a repeat came out of them
    timed = said.day or said.start or said.repeat
    rest = said.rest if timed else text.lower()
    # a day the reader supplied for a bare time was not said
    return Reading(frozenset(figures(rest)), said.day if stated and said.day_stated else None,
                   frozenset(figures(text)),
                   frozenset(_WORD.findall(text.lower())) - frozenset(_WORD.findall(rest.lower())),
                   said.start if stated else None)


def unused(reading: Reading, said: str, changes: list, counts: tuple[int, ...] = ()) -> list[str]:
    """The stated figures, day and time that neither the reply nor the writes carry. `counts`: how many
    rows the result lists, which is how "the last 3" is kept."""
    proof = (said + " " + json.dumps(_said(changes), default=str)).lower()
    # the 12 of 2026-12-28 or of 12:00 is not the 12 that was paid
    have = figures(_STAMP.sub(" ", proof)) | {float(n) for n in counts}
    missed = [format(x, "g") for x in sorted(reading.figures - have)]
    day = reading.day
    if day is not None:
        shown = (day.isoformat(), f"{day:%b} {day.day}", f"{day.day} {day:%B}")
        kept = (reading.every and reading.every <= figures(proof)) or reading.when & set(_WORD.findall(proof))
        if not kept and not any(x.lower() in proof for x in shown):
            missed.append(day.isoformat())
    if reading.at is not None and not any(x in proof for x in _clock(reading.at)):
        missed.append(f"{reading.at:%H:%M}")
    return missed
