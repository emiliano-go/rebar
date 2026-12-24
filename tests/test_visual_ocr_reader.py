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


def test_count_span_reads_a_cardinal_word():
    # A count stated as a word answers "how many" questions: "Ten male rats
    # were fed the control diet" -> "ten".
    answer, abstained, reason, _cites = _answer_from_ocr_units(
        _ocr("Ten male rats were fed the control diet",
             "for four weeks and divided into two groups."),
        "How many rats were fed the control diet?")
    assert not abstained, reason
    assert answer.lower() == "ten", answer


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


def test_page_number_from_a_garbled_footer():
    answer, abstained, reason, _c = _answer_from_ocr_units(
        _ocr("TACO BELL", "956 9EEIS 31"),
        "What is the page no mentioned in this document?")
    assert not abstained, reason
    assert answer == "31", answer


def test_misspelled_org_suffix_still_names_the_org():
    answer, abstained, reason, _c = _answer_from_ocr_units(
        _ocr("THE ROBERT A, WELCH FOQUNDATION",
             "2010 Bank of the Southwest Building"),
        "What is the name of foundation?")
    assert not abstained, reason
    assert "WELCH" in answer.upper(), answer


def test_dealer_name_comes_from_the_row_under_its_header():
    answer, abstained, reason, _c = _answer_from_ocr_units(
        _ocr("GRADE - CGl 1989 Chinese Flue Cured",
             "Dealer Lbs. Strips Packed % Packed",
             "A. C. Monk 597,472 100.0"),
        "What is the name of the Dealer?")
    assert not abstained, reason
    assert answer == "A. C. Monk", answer


def test_total_label_is_not_returned_as_a_cost():
    # A budget form names a total with a label line ("TOTAL AMOUNT of proposed
    # budget (Item 5 ...)") and states the value elsewhere. The label is not
    # the amount, so the KV reader must not return it as the cost.
    from organ.visual_reader import _looks_like_label_phrase
    assert _looks_like_label_phrase("TOTOTAL AMOUNT of proposed budget (Item 5 plug H86 8")
    assert _looks_like_label_phrase("of proposed budget (Item 5 plug H86 8")
    # A real amount is not a label.
    assert not _looks_like_label_phrase("$200")
    assert not _looks_like_label_phrase("975.00")
    answer, abstained, reason, _c = _answer_from_ocr_units(
        _ocr("Liquid Nitrogen", "$200"),
        "What is the cost of liquid nitrogen?")
    assert not abstained, reason
    assert "200" in answer.replace("$", ""), answer


def test_alt_pass_rescues_only_when_the_primary_cannot_answer():
    from organ.visual_core import OcrLine

    primary = _ocr("Quarterly revenue table")
    primary.alt_lines = [OcrLine(10, "North region 120", 90.0, (0, 200, 200, 18), 3)]
    answer, abstained, reason, _c = _answer_from_ocr_units(
        primary, "What is the revenue for the North region?")
    assert not abstained, reason
    assert "120" in answer, answer

    grounded = _ocr("North region 120")
    grounded.alt_lines = [OcrLine(10, "South region 999", 90.0, (0, 200, 200, 18), 3)]
    answer2, _a, _r, _c = _answer_from_ocr_units(
        grounded, "What is the revenue for the North region?")
    assert "120" in answer2 and "999" not in answer2, answer2


def test_ocr_cache_reads_a_page_once(tmp_path, monkeypatch):
    import organ.visual_ocr as vo

    calls = {"n": 0}

    def fake(image, lang="eng", user="default", apply_personal=True):
        calls["n"] += 1
        line = OcrLine(1, "hello", 90.0, (0, 0, 50, 18), 1)
        return OcrResult(True, "tesseract", "eng", "hello", lines=[line],
                         words=[vo.OcrWord("hello", 90.0, (0, 0, 50, 18), 1)],
                         word_count=1, mean_confidence=90.0)

    monkeypatch.setenv("REBAR_OCR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("REBAR_OCR_CACHE", raising=False)
    monkeypatch.setattr(vo, "_extract_ocr_uncached", fake)
    img = ImagePayload(data=b"abc", fmt="png", width=10, height=10, byte_size=3,
                       sha256="deadbeef", source_kind="file", source_label="x.png")
    first = vo.extract_ocr(img)
    second = vo.extract_ocr(img)
    assert calls["n"] == 1, calls
    assert first.full_text == second.full_text == "hello"
    assert second.latency_ms == 0.0
    assert len(second.words) == 1
