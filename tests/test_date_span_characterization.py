"""Characterization of the current date, time, number and unit code, and an exam any span tagger must pass.

Part 1 pins what the current code returns for hand-written English sentences, hard negatives
included ("march forward", "market", "may"). A neural head is swapped in only if the same
sentences give the same answers, or a change is deliberately re-pinned with a reason.

Part 2 is a hand-labelled exam of spans (text in, typed spans out) run against every
`SpanTagger` in TAGGERS. The regex adapter is the only one today; a head adds itself there.
Known misses are strict xfails, so fixing one makes the test say so.

Neither part wires anything. Run: pytest tests/test_date_span_characterization.py
"""
from __future__ import annotations

import datetime as dt
import os

import pytest

from organ.date_spans import RegexTagger, Span, resolve_overlaps

NOW = dt.datetime(2026, 12, 29, 10, 0, tzinfo=dt.timezone.utc)
BASE = "2026-12-29"


@pytest.fixture(autouse=True)
def _pin_base_date(monkeypatch):
    # base_date() reads REBAR_BASE_DATE per call; relative words ("tomorrow") depend on it
    monkeypatch.setenv("REBAR_BASE_DATE", BASE)


def _levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class _Mixin:
    """DatesMixin needs the engine's edit-distance helper; this is the same test."""

    def _edit_le(self, a, b, n):
        return _levenshtein(a, b) <= n


def _dates():
    from core_py.extraction_parts.dates import DatesMixin

    class D(_Mixin, DatesMixin):
        pass

    return D()


# ---------------------------------------------------------------------------------------------
# Part 1: characterization (pinned current outputs)
# ---------------------------------------------------------------------------------------------

READ_WHEN = {
    # text: (day, start, end, repeat, has_problem)
    "We signed the lease on March 12, 2015.": ("2015-03-12", None, None, None, False),
    "Invoice dated 19 May 2021 was paid.": ("2021-05-19", None, None, None, False),
    "Call me tomorrow at 3pm.": ("2026-12-30", "15:00:00", None, None, False),
    "Lunch next Friday at noon.": ("2027-01-01", "12:00:00", None, None, False),
    "We leave at 10:30 am.": ("2026-12-29", "10:30:00", None, None, False),
    "Ship it in 2 weeks.": ("2027-01-12", None, None, None, False),
    "It may rain tomorrow.": ("2026-12-30", None, None, None, False),
    "The trip lasts 5 days.": (None, None, None, None, False),
    "Convert 10 miles to km.": (None, None, None, None, False),
    "The march forward was slow.": (None, None, None, None, False),
    "The market opened higher.": (None, None, None, None, False),
    "Mary and Jane walked to the market.": (None, None, None, None, False),
    "Put 3 bottles of milk on the list.": (None, None, None, None, False),
    "She is 5 feet tall.": (None, None, None, None, False),
    # ambiguous day/month order is flagged, not guessed
    "See you on 12/03/2024.": (None, None, None, None, True),
}


@pytest.mark.parametrize("text", list(READ_WHEN))
def test_read_when_pinned(text):
    from organ.internal import timex

    r = timex.read_when(text, NOW)
    got = (
        r.day.isoformat() if r.day else None,
        r.start.isoformat() if r.start else None,
        r.end.isoformat() if r.end else None,
        r.repeat,
        r.problem is not None,
    )
    assert got == READ_WHEN[text]


def test_read_period_march_forward_is_a_false_positive_today():
    # PINNED BUG: a bare month name in "march forward" reads as the whole of March 2027.
    # A head must not copy this; the hard-negative exam below is where it should fail.
    from organ.internal import timex

    p = timex.read_period("The march forward was slow.", NOW)
    assert isinstance(p, timex.Period)
    assert (p.start, p.end, p.label) == (dt.date(2027, 3, 1), dt.date(2027, 3, 31), "March")


def test_read_period_market_and_may_modal_read_nothing():
    from organ.internal import timex

    assert timex.read_period("The market opened higher.", NOW) is None
    assert timex.read_period("It may rain tomorrow.", NOW).label == "tomorrow"


def test_read_period_bare_month_with_year():
    from organ.internal import timex

    p = timex.read_period("Invoice dated 19 May 2021 was paid.", NOW)
    assert (p.start, p.end, p.label) == (dt.date(2021, 5, 1), dt.date(2021, 5, 31), "May 2021")


def test_date_math_pins():
    from organ.internal import date_math

    assert [(p, d.isoformat()) for p, d in date_math.dates("We signed the lease on March 12, 2015.")] \
        == [(23, "2015-03-12")]
    assert date_math.dates("Invoice dated 19 May 2021 was paid.") == []
    assert date_math.solve("How many days between 2024-01-01 and 2024-03-01?") \
        == ("60 days", ["2024-03-01 - 2024-01-01 = 60 days."])
    assert date_math.solve("The trip lasts 5 days.") is None


def test_units_convert_pins():
    from organ.internal import units

    assert units.convert("Convert 10 miles to km.") \
        == ("done", "10 mi is 16.0934 km.", ["10 * 201168/125 / 1000 = 16.0934"])
    assert units.convert("She is 5 feet tall.") is None
    assert units.convert("The market opened higher.") is None


def test_temporal_parse_pins():
    from core_py import temporal

    base = dt.date.fromisoformat(BASE)
    assert temporal.parse("Call me tomorrow at 3pm.", base=base) == {"kind": "day", "date": "2026-12-30"}
    assert temporal.parse("Lunch next Friday at noon.", base=base) == {"kind": "day", "date": "2027-01-01"}
    assert temporal.parse("Ship it in 2 weeks.", base=base) == {"kind": "day", "date": "2027-01-12"}
    assert temporal.parse("See you on 12/03/2024.", base=base) == {"kind": "day", "date": "2024-03-12"}
    assert temporal.parse(
        "How many days between 2024-01-01 and 2024-03-01?", base=base
    ) == {"kind": "range", "start": "2024-01-01", "end": "2024-03-01"}
    assert temporal.parse("The march forward was slow.", base=base) is None
    assert temporal.parse("The market opened higher.", base=base) is None


@pytest.mark.parametrize("text, expect", [
    ("We signed the lease on March 12, 2015.", "2015-03-12"),
    ("Invoice dated 19 May 2021 was paid.", "2021-05-19"),
    ("Call me tomorrow at 3pm.", "2026-12-30"),
    ("Lunch next Friday at noon.", "2027-01-01"),
    ("See you on 12/03/2024.", "2024-03-12"),
    ("How many days between 2024-01-01 and 2024-03-01?", "2024-01-01"),
    ("We leave at 10:30 am.", None),
    ("The trip lasts 5 days.", None),
    ("The march forward was slow.", None),
    ("The market opened higher.", None),
    ("Mary and Jane walked to the market.", None),
])
def test_ex_date_pinned(text, expect):
    assert _dates().ex_date(text) == expect


def test_ex_dates_all_pinned():
    d = _dates()
    assert d.ex_dates_all("How many days between 2024-01-01 and 2024-03-01?") == ["2024-01-01", "2024-03-01"]
    assert d.ex_dates_all("Call me tomorrow at 3pm.") == ["2026-12-30"]
    assert d.ex_dates_all("The march forward was slow.") == []
    assert d.ex_dates_all("It may rain tomorrow.") == ["2026-12-30"]


@pytest.mark.parametrize("text, expect", [
    ("We leave at 10:30 am.", ["10:30"]),
    ("Call me tomorrow at 3pm.", ["15:00"]),
    ("Lunch next Friday at noon.", ["12:00"]),
    ("Put 3 bottles of milk on the list.", []),
    ("The trip lasts 5 days.", []),
    ("The march forward was slow.", []),
])
def test_ex_times_all_pinned(text, expect):
    assert _dates().ex_times_all(text) == expect


def test_day_part_pinned():
    d = _dates()
    assert d.day_part("Call me tomorrow at 3pm.") is None
    assert d.day_part("The market opened higher.") is None


# ---------------------------------------------------------------------------------------------
# Part 2: exam of spans, run against every tagger
# ---------------------------------------------------------------------------------------------

# (text, [(surface, label), ...]). Labels are hand-written from the English, not generated.
EXAM = [
    ("We signed the lease on March 12, 2015.", [("March 12, 2015", "DATE")]),
    ("Invoice dated 19 May 2021 was paid.", [("19 May 2021", "DATE")]),
    ("Call me tomorrow at 3pm.", [("tomorrow", "DATE"), ("3pm", "TIME")]),
    ("Lunch next Friday at noon.", [("next Friday", "DATE"), ("noon", "TIME")]),
    ("We leave at 10:30 am.", [("10:30 am", "TIME")]),
    ("The trip lasts 5 days.", [("5", "NUM"), ("days", "UNIT")]),
    ("Convert 10 miles to km.", [("10", "NUM"), ("miles", "UNIT"), ("km", "UNIT")]),
    ("Ship it in 2 weeks.", [("2", "NUM"), ("weeks", "UNIT")]),
    ("See you on 12/03/2024.", [("12/03/2024", "DATE")]),
    ("Remind me in 3 days.", [("3", "NUM"), ("days", "UNIT")]),
    ("She is 5 feet tall.", [("5", "NUM"), ("feet", "UNIT")]),
    ("Put 3 bottles of milk on the list.", [("3", "NUM")]),
    ("Between 2024-01-01 and 2024-03-01 there is a gap.",
     [("2024-01-01", "DATE"), ("2024-03-01", "DATE")]),
    # hard negatives: no span at all
    ("Mary and Jane walked to the market.", []),
    ("The march forward was slow.", []),
    ("The market opened higher.", []),
    # "may" as a modal is not a month; the weekday is the date
    ("I may go to the market on Friday.", [("Friday", "DATE")]),
    ("It may rain tomorrow.", [("tomorrow", "DATE")]),
]

# Known misses of the regex adapter, strict so a fix is noticed. Each names the reason.
KNOWN_MISSES = {
    "The meeting is in May.": ("bare month name is not a DATE span in the adapter (timex month "
                               "patterns need a day or year)", [("May", "DATE")]),
}

TAGGERS = [RegexTagger()]


def _surfaces(tagging, text):
    return sorted((sp.surface(text), sp.label) for sp in tagging.spans)


@pytest.mark.parametrize("tagger", TAGGERS, ids=lambda t: type(t).__name__)
@pytest.mark.parametrize("text, expect", EXAM, ids=[t for t, _ in EXAM])
def test_exam_spans(tagger, text, expect):
    assert _surfaces(tagger.tag(text), text) == sorted(expect)


@pytest.mark.parametrize("tagger", TAGGERS, ids=lambda t: type(t).__name__)
@pytest.mark.parametrize("text", list(KNOWN_MISSES))
@pytest.mark.xfail(strict=True, reason="known miss, see KNOWN_MISSES")
def test_exam_known_misses(tagger, text):
    assert _surfaces(tagger.tag(text), text) == sorted(KNOWN_MISSES[text][1])


def test_spans_never_overlap_and_offsets_fit():
    for text, _ in EXAM:
        spans = RegexTagger().tag(text).spans
        for sp in spans:
            assert 0 <= sp.start < sp.end <= len(text)
        for a, b in zip(spans, spans[1:]):
            assert a.end <= b.start


def test_resolve_overlaps_keeps_longest_then_rank():
    s = resolve_overlaps([Span(0, 13, "DATE"), Span(8, 12, "NUM"), Span(19, 23, "NUM")])
    assert [(x.start, x.end, x.label) for x in s] == [(0, 13, "DATE"), (19, 23, "NUM")]
    tie = resolve_overlaps([Span(0, 3, "NUM"), Span(0, 3, "TIME")])
    assert [x.label for x in tie] == ["TIME"]


def test_env_is_pinned_by_fixture():
    assert os.environ["REBAR_BASE_DATE"] == BASE
