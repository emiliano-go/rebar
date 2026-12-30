"""What a message states, read once per part inside the loop, and what a result left unused.

Only what code reads reliably: figures and a day. Which thing is asked about needs the trained
reading (measured: a subject word rule would refuse 16 correct replies to catch 22 wrong ones).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime

from organ.internal.timex import read_when

_FIGURE = re.compile(r"\d+(?:\.\d+)?")
_GROUPED = re.compile(r"(?<=\d),(?=\d{3}\b)")
_WORD = re.compile(r"[a-z0-9]+")


def _figures(text: str) -> set[float]:
    return {float(x) for x in _FIGURE.findall(_GROUPED.sub("", text))}


@dataclass(frozen=True)
class Reading:
    figures: frozenset[float] = frozenset()     # outside the words that say when
    day: date | None = None
    every: frozenset[float] = frozenset()       # all of them, for a date kept word for word
    when: frozenset[str] = frozenset()          # the words that said when


def read(text: str, now: datetime | None = None) -> Reading:
    said = read_when(text, now or datetime.now().astimezone())
    stated = said.problem is None and said.repeat is None
    # words taken as "when" count as that only if a day, a time or a repeat came out of them
    timed = said.day or said.start or said.repeat or said.problem
    rest = said.rest if timed else text.lower()
    return Reading(frozenset(_figures(rest)), said.day if stated else None,
                   frozenset(_figures(text)),
                   frozenset(_WORD.findall(text.lower())) - frozenset(_WORD.findall(rest.lower())))


def unused(reading: Reading, said: str, changes: list) -> list[str]:
    """The stated figures and day that neither the reply nor the writes carry."""
    proof = (said + " " + json.dumps(changes, default=str)).lower()
    have = _figures(proof)
    missed = [format(x, "g") for x in sorted(reading.figures - have)]
    day = reading.day
    if day is not None:
        shown = (day.isoformat(), f"{day:%b} {day.day}", f"{day.day} {day:%B}")
        kept = (reading.every and reading.every <= have) or reading.when & set(_WORD.findall(proof))
        if not kept and not any(x.lower() in proof for x in shown):
            missed.append(day.isoformat())
    return missed
