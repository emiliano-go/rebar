"""Span interface for the date, time, number and unit family.

Text in, typed spans out. A tagger only says WHERE a date, time, number or unit is written
and WHAT KIND it is. It never resolves a value: calendar and unit arithmetic stay in code
(organ/internal/timex.py, date_math.py, units.py, core_py/temporal.py). The neural head and
the regex code both satisfy `SpanTagger`, so a swap can be checked by running one exam
against both (see tests/test_date_span_characterization.py).

Labels follow the nn-dates spec (training/nn_dates/spec.py on feat/nn-dates):
DATE, TIME, NUM, UNIT. Offsets are character offsets into the input text.

Nothing in this module is wired into a live path. The regex adapter below only reads
existing module-level patterns; it deletes nothing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

LABELS = ("DATE", "TIME", "NUM", "UNIT")
# A label outranks a shorter one it overlaps with: "March 12, 2015" is one DATE, not a DATE
# plus NUM "12" and NUM "2015". Ties on length go to the higher-ranked label.
_RANK = {"DATE": 4, "TIME": 3, "UNIT": 2, "NUM": 1}
ASKED_UNITS = ("none", "second", "minute", "hour", "day", "week", "month", "year", "other")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str  # one of LABELS

    def surface(self, text: str) -> str:
        return text[self.start:self.end]


@dataclass(frozen=True)
class Tagging:
    """What one text says about dates, times, numbers and units.

    `asked_unit` is what unit the sentence asks for ("none" when no unit is asked). The regex
    adapter does not decide it and returns None; a head fills it in.
    """

    spans: tuple[Span, ...]
    asked_unit: Optional[str] = None


class SpanTagger(Protocol):
    def tag(self, text: str) -> Tagging:  # pragma: no cover - interface only
        ...


def resolve_overlaps(spans: Sequence[Span]) -> tuple[Span, ...]:
    """Keep the longest, then the highest-ranked label, of any overlapping pair."""
    ordered = sorted(spans, key=lambda s: (-(s.end - s.start), -_RANK[s.label], s.start))
    kept: list[Span] = []
    for sp in ordered:
        if not any(sp.start < k.end and k.start < sp.end for k in kept):
            kept.append(sp)
    return tuple(sorted(kept, key=lambda s: (s.start, s.end)))


# ---------------------------------------------------------------------------------------------
# Regex adapter: the current code's patterns, read from where they already live.
# ---------------------------------------------------------------------------------------------

def _regex_spans(text: str) -> list[Span]:
    # imported here so importing this module does not pull the organ graph in
    from organ.internal import date_math, timex, units
    from core_py import temporal

    out: list[Span] = []
    low = text.lower()  # same length as text for ASCII; timex patterns are lowercase
    for pat in (date_math._ISO, date_math._WORDED):
        for m in pat.finditer(text):
            out.append(Span(m.start(), m.end(), "DATE"))
    for pat in (timex._MONTH_FIRST, timex._DAY_FIRST, timex._SLASH, timex._NEXT_WEEKDAY,
                temporal._RELATIVE_DAY_RE):
        for m in pat.finditer(low):
            out.append(Span(m.start(), m.end(), "DATE"))
    for m in timex._THIS_WEEKDAY.finditer(low):
        # "on Friday" / "this Friday": the weekday is the date, the preposition is not
        out.append(Span(m.start(1), m.end(1), "DATE"))
    for m in timex._TIME_ONE.finditer(low):
        # groups: 1 optional prefix ("at", "by", ...), 2 hour, 3 minute, 4 meridiem.
        # A bare number is a time only when the sentence framed it (a prefix, a colon,
        # or a meridiem): "5 days" and "3 bottles" are not times.
        if not (m.group(1) or m.group(3) or m.group(4)):
            continue
        end = m.end(4) if m.group(4) else m.end(3) if m.group(3) else m.end(2)
        while end > m.start(2) and text[end - 1] == "." and not text[m.start(2):end].endswith(
                (".m.", "a.m", "p.m")):
            end -= 1
        out.append(Span(m.start(2), end, "TIME"))
    for m in timex._NOON_MIDNIGHT.finditer(low):
        out.append(Span(m.start(1), m.end(1), "TIME"))
    for m in units._MENTION.finditer(text):
        out.append(Span(m.start(1), m.end(1), "UNIT"))
    for m in units._NUMBER.finditer(text):
        out.append(Span(m.start(), m.end(), "NUM"))
    return out


class RegexTagger:
    """`SpanTagger` over the current regex code. asked_unit is not decided here (None)."""

    def tag(self, text: str) -> Tagging:
        return Tagging(spans=resolve_overlaps(_regex_spans(text or "")), asked_unit=None)
