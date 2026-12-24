"""Unit gates for the two new organs: ``organ/ocr_quality.py`` and
``organ/time_schedule.py``.

Every case here is pure and deterministic: synthetic OCR candidates and OCR
lines, no Tesseract, no Pillow, no wall clock (relative dates always receive
an explicit ``now``). The gates pin region candidate selection, confidence
fusion, the quality report, date/time/range parsing, relative dates, schedule
event-time binding and ambiguous/no-match abstention.
"""
from __future__ import annotations

import sys
from datetime import date, datetime, time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "organ")):
    if p not in sys.path:
        sys.path.insert(0, p)

from organ.visual_core import ImagePayload, OcrLine, OcrResult  # noqa: E402

from organ.ocr_quality import (  # noqa: E402
    RegionCandidate,
    extract_region_candidates,
    merge_ocr_candidates,
    ocr_quality_report,
    select_region_candidate,
)

from organ.time_schedule import (  # noqa: E402
    Interval,
    TimeExpr,
    answer_time_question,
    bind_schedule,
    interval_contains,
    intervals_overlap,
    merge_overlapping,
    normalize_time_interval,
    parse_time_expression,
)

IMG = ImagePayload(data=b"", fmt="png", width=1000, height=1000, byte_size=0,
                   sha256="", source_kind="file", source_label="page.png")


def _ocr(*lines, conf=95.0):
    rows = [OcrLine(i + 1, text, conf, (0, 20 * i, 200, 18), len(text.split()))
            for i, text in enumerate(lines)]
    return OcrResult(True, "tesseract", "eng", "\n".join(lines), lines=rows,
                     word_count=sum(r.word_count for r in rows),
                     mean_confidence=conf)


def _now():
    return datetime(2026, 12, 24, 14, 39, 58)


# ---------------------------------------------------------------------------
# Region candidate selection
# ---------------------------------------------------------------------------


def test_region_candidates_assign_lines_to_regions():
    lines = [
        OcrLine(1, "INVOICE HEADER", 95.0, (0, 0, 400, 20), 2),       # header
        OcrLine(2, "Date: 2024-06-05", 90.0, (600, 20, 200, 18), 2),  # date
        OcrLine(3, "Total: $12.50", 88.0, (600, 700, 200, 18), 2),    # amount
        OcrLine(4, "Thank you", 80.0, (0, 900, 150, 18), 2),          # footer
    ]
    res = OcrResult(True, "tesseract", "eng", "full page", lines=lines,
                    word_count=8, mean_confidence=88.0)
    cands = extract_region_candidates(IMG, res)
    regions = {c.region for c in cands}
    assert "header" in regions and "date" in regions
    assert "amount" in regions and "footer" in regions
    # The full page is always present as a candidate.
    assert "page" in regions


def test_select_region_candidate_prefers_named_region():
    cands = [
        RegionCandidate("date", "2024-06-05", 70.0),
        RegionCandidate("date", "2024-06-06", 90.0),
        RegionCandidate("amount", "$12.50", 99.0),
    ]
    sel = select_region_candidate(cands, region="date")
    assert sel is not None and sel.region == "date" and sel.text == "2024-06-06"
    best = select_region_candidate(cands)
    assert best is not None and best.region == "date"  # date ranks above amount


def test_select_region_candidate_abstains_on_missing_region():
    cands = [RegionCandidate("date", "2024-06-05", 90.0)]
    assert select_region_candidate(cands, region="amount") is None


# ---------------------------------------------------------------------------
# Confidence fusion
# ---------------------------------------------------------------------------


def test_merge_ocr_candidates_agreement_beats_lone_confidence():
    cands = [
        RegionCandidate("date", "2024-06-05", 98.0, source="page"),
        RegionCandidate("date", "2024-06-05", 60.0, source="crop"),
        RegionCandidate("amount", "$12.50", 99.0, source="page"),
    ]
    winner = merge_ocr_candidates(cands)
    # Two votes for the date outrank the lone $12.50 despite lower max conf.
    assert winner.text == "2024-06-05"
    assert winner.source == "fusion"
    assert winner.extra["votes"] == 2
    # Max source confidence 98 + one agreement bonus (8) capped at 100.
    assert winner.confidence == 100.0


def test_merge_ocr_candidates_respects_confidence_floor():
    cands = [
        RegionCandidate("date", "2024-06-05", 30.0),
        RegionCandidate("amount", "$12.50", 40.0),
    ]
    winner = merge_ocr_candidates(cands, min_confidence=45.0)
    assert winner.text == "" and winner.confidence == 0.0


def test_merge_ocr_candidates_empty_input():
    winner = merge_ocr_candidates([])
    assert winner.text == "" and winner.confidence == 0.0


# ---------------------------------------------------------------------------
# Quality report
# ---------------------------------------------------------------------------


def test_ocr_quality_report_summary_and_region_answer():
    lines = [
        OcrLine(1, "Header text", 95.0, (0, 0, 200, 18), 2),
        OcrLine(2, "garbled noise", 20.0, (0, 40, 150, 18), 2),
    ]
    res = OcrResult(True, "tesseract", "eng", "Header text\ngarbled noise",
                    lines=lines, word_count=4, mean_confidence=57.5)
    cands = [RegionCandidate("date", "2024-06-05", 90.0),
             RegionCandidate("header", "Header text", 95.0)]
    rep = ocr_quality_report(res, candidates=cands, question="What is the date?")
    assert rep["available"] is True
    assert rep["line_count"] == 2 and rep["word_count"] == 4
    assert rep["low_confidence_lines"] == 1
    assert rep["low_confidence_warning"] is True
    assert "date" in rep["region_coverage"]
    assert rep["answer"]["region"] == "date"
    assert rep["answer"]["text"] == "2024-06-05"


def test_ocr_quality_report_without_candidates():
    res = _ocr("one line")
    rep = ocr_quality_report(res)
    assert rep["available"] is True
    assert "regions" not in rep and "best_candidate" not in rep


# ---------------------------------------------------------------------------
# Date / time / range parsing
# ---------------------------------------------------------------------------


def test_parse_clock_forms():
    e = parse_time_expression("11:14")
    assert e is not None and e.kind == "time" and e.value == time(11, 14)
    e = parse_time_expression("11:14 a.m.")
    assert e.value == time(11, 14)
    e = parse_time_expression("3 pm")
    assert e.value == time(15, 0)
    e = parse_time_expression("12:00 a.m.")
    assert e.value == time(0, 0)


def test_parse_date_forms():
    e = parse_time_expression("2024-06-05")
    assert e is not None and e.kind == "date" and e.value == date(2024, 6, 5)
    e = parse_time_expression("5 Jun 2024")
    assert e.value == date(2024, 6, 5)
    e = parse_time_expression("Jun 5, 2024")
    assert e.value == date(2024, 6, 5)


def test_parse_time_range():
    e = parse_time_expression("11:14 to 11:39 a.m.")
    assert e is not None and e.kind == "range"
    assert e.start == time(11, 14) and e.end == time(11, 39)


def test_parse_time_expression_no_match():
    assert parse_time_expression("the quarterly report") is None
    assert parse_time_expression("") is None


# ---------------------------------------------------------------------------
# Relative dates
# ---------------------------------------------------------------------------


def test_parse_relative_dates():
    e = parse_time_expression("tomorrow", now=_now())
    assert e is not None and e.kind == "relative"
    assert e.value == date(2026, 12, 25)
    e = parse_time_expression("yesterday", now=_now())
    assert e.value == date(2026, 12, 23)
    e = parse_time_expression("today", now=_now())
    assert e.value == date(2026, 12, 24)


def test_parse_weekday_is_unresolved_without_anchor():
    e = parse_time_expression("next monday")
    assert e is not None and e.kind == "weekday"
    assert e.unresolved is True


def test_answer_time_question_relative():
    ans = answer_time_question("What day is tomorrow?", now=_now())
    assert ans is not None
    assert ans["answer"] == date(2026, 12, 25).isoformat()
    assert ans["kind"] == "relative_date"


# ---------------------------------------------------------------------------
# Interval normalization and algebra
# ---------------------------------------------------------------------------


def test_normalize_interval_orders_endpoints():
    iv = normalize_time_interval(time(11, 39), time(11, 14))
    assert iv.start == time(11, 14) and iv.end == time(11, 39)
    assert iv.duration is not None
    assert iv.duration.total_seconds() == 25 * 60


def test_interval_overlap_and_contains():
    a = Interval(time(10, 0), time(12, 0))
    b = Interval(time(11, 0), time(13, 0))
    c = Interval(time(14, 0), time(15, 0))
    assert intervals_overlap(a, b) is True
    assert intervals_overlap(a, c) is False
    assert interval_contains(a, time(11, 30)) is True
    assert interval_contains(a, time(12, 30)) is False


def test_merge_overlapping_intervals():
    ivs = [
        Interval(time(10, 0), time(11, 0)),
        Interval(time(10, 30), time(12, 0)),
        Interval(time(14, 0), time(15, 0)),
    ]
    merged = merge_overlapping(ivs)
    assert len(merged) == 2
    assert merged[0].start == time(10, 0) and merged[0].end == time(12, 0)


# ---------------------------------------------------------------------------
# Schedule event-time binding
# ---------------------------------------------------------------------------


def test_bind_schedule_time_for_event():
    rows = _ocr(
        "Conference Schedule",
        "Keynote address",
        "11:14",
        "11:39 a.m.",
        "Lunch break",
    ).lines
    bound = bind_schedule(rows, "What time is the keynote?")
    assert bound is not None
    assert bound["kind"] == "ocr_schedule_time"
    assert "11:14" in bound["answer"]
    assert bound["cites"]


def test_bind_schedule_event_at_time():
    rows = _ocr(
        "Conference Schedule",
        "2:00 to 5:00",
        "Board meeting",
    ).lines
    bound = bind_schedule(rows, "What session is at 2.00 to 5.00?")
    assert bound is not None
    assert bound["kind"] == "ocr_schedule_event"
    assert "Board meeting" in bound["answer"]


# ---------------------------------------------------------------------------
# Ambiguous / no-match abstention
# ---------------------------------------------------------------------------


def test_bind_schedule_abstains_when_no_time_or_event():
    rows = _ocr(
        "Company Annual Report",
        "Registered office: Mumbai",
    ).lines
    assert bind_schedule(rows, "What time is the keynote?") is None
    assert bind_schedule(rows, "What is the address?") is None


def test_bind_schedule_abstains_on_empty_rows():
    assert bind_schedule([], "What time is the keynote?") is None
    assert bind_schedule(None, "What time is the keynote?") is None


def test_answer_time_question_abstains_when_ambiguous():
    # No expression and no OCR grounding -> abstain.
    assert answer_time_question("When is the meeting?") is None
