"""Unit gates for the OCR evidence reader in `organ/visual_organ.py`.

The reader is pure: OCR lines in, a grounded span or an abstention out. These
cases pin the three properties the DocVQA path depends on - IDF-weighted row
ranking, a minimal span of the asked type, and abstaining only when no content
word of the question occurs in the OCR at all - without needing an image,
tesseract or a vision encoder.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "organ")):
    if p not in sys.path:
        sys.path.insert(0, p)

from organ.visual_organ import (  # noqa: E402
    ClassificationResult, ImagePayload, OcrLine, OcrResult,
    _answer_from_ocr_units, _answer_type, _ocr_evidence_units,
    _rank_ocr_units,
)

IMG = ImagePayload(data=b"", fmt="png", width=800, height=600, byte_size=0,
                   sha256="", source_kind="file", source_label="page.png")
CLS = ClassificationResult("document_text", 0.5,
                           [{"label": "document_text", "score": 0.5}],
                           "structural")


def _ocr(*lines):
    rows = [OcrLine(i + 1, text, 95.0, (0, 20 * i, 200, 18), len(text.split()))
            for i, text in enumerate(lines)]
    return OcrResult(True, "tesseract", "eng", "\n".join(lines), lines=rows,
                     word_count=sum(r.word_count for r in rows),
                     mean_confidence=95.0)


def test_idf_prefers_the_row_with_the_rare_question_word():
    rows = _ocr(
        "Company Annual Report",
        "Registered office: Mumbai",
        "Company Secretary: A. Person",
    ).lines
    units = _ocr_evidence_units(rows)
    ranked = _rank_ocr_units(units, ["company", "secretary"], "name")
    assert ranked
    assert "Secretary" in ranked[0]["text"]
    # "company" occurs on three rows, "secretary" on one: the row that holds
    # both - and the rare one - must outrank a row that only repeats the
    # common word.
    by_text = {u["text"]: u["score"] for u in ranked}
    assert (by_text["Company Secretary: A. Person"]
            > by_text["Company Annual Report"])


def test_count_span_is_the_number_not_the_year():
    answer, abstained, reason, _cites = _answer_from_ocr_units(
        _ocr("During the year ended 31st March, 2013, 2",
             "meetings of the committee were held"),
        "How many meetings of the committee were held?")
    assert not abstained, reason
    assert answer == "2", answer


def test_place_span_prefers_the_city_after_the_comma():
    answer, abstained, reason, _cites = _answer_from_ocr_units(
        _ocr("UNIVERSITY OF CALIFORNIA, SAN DIEGO"),
        "Where is the university located?")
    assert not abstained, reason
    assert answer.upper() == "SAN DIEGO", answer


def test_time_span_joins_a_range_split_across_columns():
    answer, abstained, reason, _cites = _answer_from_ocr_units(
        _ocr("Coffee Break", "11:14 to", "11:39 a.m. Coffee will be served"),
        "What time is the coffee break?")
    assert not abstained, reason
    assert "11:14" in answer and "11:39" in answer, answer


def test_label_and_value_on_separate_rows_bind_together():
    answer, abstained, reason, _cites = _answer_from_ocr_units(
        _ocr("Contract review with Pablo", "Thu 3:00 PM - Room 4B"),
        "When is Contract review with Pablo?")
    assert not abstained, reason
    assert "Thu 3:00 PM" in answer, answer


def test_abstains_only_when_no_content_word_matches():
    ocr = _ocr("Quarterly revenue table", "North region 120")
    answer, abstained, reason, _cites = _answer_from_ocr_units(
        ocr, "What is the revenue for the North region?")
    assert not abstained, reason
    assert "120" in answer, answer
    # One shared content word is enough to read the page; the old threshold
    # would have abstained here.
    _answer2, abstained2, reason2, _c = _answer_from_ocr_units(
        ocr, "Which region is mentioned?")
    assert not abstained2, reason2
    # No content word at all: abstain rather than guess.
    _answer3, abstained3, reason3, _c = _answer_from_ocr_units(
        ocr, "What is the phone number?")
    assert abstained3 and reason3 == "no_content_match", (abstained3, reason3)


def test_answer_type_reads_the_question():
    assert _answer_type("How many items were sold?") == "count"
    assert _answer_type("Who is the director?") == "name"
    assert _answer_type("Where is the office?") == "place"
    assert _answer_type("What time does it open?") == "time"
    assert _answer_type("What is the total amount?") == "amount"
    assert _answer_type("Summarize the page") == "generic"
