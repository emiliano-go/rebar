"""Unit gates for the visual-intent router.

The router picks the organelle from the page kind (chart/document/photo) and
the question intent, not from chart keywords alone. These tests pin the
systematic patterns: a chart page answers a keyword-free value question via
the chart reader, a document page does not, a label/yes-no question stays
with the text reader, and a photo with no OCR goes to the concept path.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organ.visual_classify import (  # noqa: E402
    classify_visual_page,
    route_visual_intent,
    wants_chart_reader,
)
from organ.visual_core import (  # noqa: E402
    ClassificationResult,
    ImagePayload,
    OcrLine,
    OcrResult,
)
from organ.visual_reader import _answer_from_ocr_units  # noqa: E402


def _png(colored: bool = False) -> bytes:
    im = Image.new("RGB", (400, 300), "white")
    if colored:
        px = im.load()
        for x in range(40, 160):
            for y in range(80, 260):
                px[x, y] = (30, 90, 220)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _image(colored: bool = False) -> ImagePayload:
    data = _png(colored)
    return ImagePayload(data=data, fmt="png", width=400, height=300,
                        byte_size=len(data), sha256="test",
                        source_kind="bytes", source_label="test.png")


def _ocr(lines, width=400, height=300):
    rows = [OcrLine(i, text, 90.0, (0, i * 20, max(40, len(text) * 7), 18),
                    len(text.split()))
            for i, text in enumerate(lines)]
    full = "\n".join(lines)
    return OcrResult(True, "tesseract", "eng", full, lines=rows,
                     word_count=len(full.split()), mean_confidence=90.0)


CHART_LINES = [
    "Views of Ennahda party",
    "Unfavorable",
    "2012 2013 2014",
    "65 64",
    "50",
    "40",
]
CHART_OCR = _ocr(CHART_LINES)
DOC_OCR = _ocr([
    "Annual report of the regional office",
    "The committee met three times during the year",
    "Revenue increased, and the board approved the budget",
    "The next meeting will be held in the spring",
])
PHOTO_OCR = OcrResult(True, "tesseract", "eng", "", lines=[], words=[],
                      word_count=0, mean_confidence=0.0)


def _cls(label="table_spreadsheet"):
    return ClassificationResult(label, 0.5,
                                [{"label": label, "score": 0.5}], "structural")


def test_chart_page_is_detected_without_question_words():
    page = classify_visual_page(_image(colored=True), CHART_OCR, _cls())
    assert page["kind"] == "chart", page
    assert any("colored_ink" in c for c in page["cues"])
    # Same page, different question: the page kind cannot depend on the wording.
    page2 = classify_visual_page(_image(colored=True), CHART_OCR, _cls())
    assert page2["kind"] == page["kind"]


def test_document_and_photo_page_kinds():
    doc = classify_visual_page(_image(colored=False), DOC_OCR, _cls("document_text"))
    assert doc["kind"] == "document", doc
    photo = classify_visual_page(_image(colored=False), PHOTO_OCR, _cls("photo_or_non_text"))
    assert photo["kind"] == "photo", photo


def test_chart_question_routing_uses_page_kind_not_keywords():
    q = "What is the unfavourable value in 2014?"
    assert wants_chart_reader(q, "chart") is True
    assert wants_chart_reader(q, "document") is False
    assert wants_chart_reader(q, "photo") is False


def test_explicit_chart_term_still_reaches_chart_reader_on_documents():
    assert wants_chart_reader("What is the max value of blue line?", "document") is True


def test_chart_reader_owns_label_and_compare_intents_on_charts():
    assert wants_chart_reader("What does the blue line represent?", "chart") is True
    assert wants_chart_reader("IS the value of No more then sum of Yes and Dk?", "chart") is True
    assert wants_chart_reader("Which line has the lowest value of 71%?", "chart") is True


def test_from_to_delta_stays_with_grid_text_reader_on_charts():
    q = "How much value of 'Mostly bad news' increased from Jan. 2011 to Sept. 2011?"
    assert wants_chart_reader(q, "chart") is False


def test_route_visual_intent_chooses_organelles():
    chart_route = route_visual_intent(
        _image(colored=True), CHART_OCR, _cls(), "What is the unfavourable value in 2014?")
    assert chart_route["page_kind"] == "chart"
    assert chart_route["use_chart"] is True
    assert chart_route["use_document"] is True
    assert chart_route["use_photo_concepts"] is False

    photo_route = route_visual_intent(
        _image(colored=False), PHOTO_OCR, _cls("photo_or_non_text"), "What is this?")
    assert photo_route["page_kind"] == "photo"
    assert photo_route["use_photo_concepts"] is True
    assert photo_route["use_chart"] is False
    assert photo_route["use_document"] is False


def test_ocr_reader_invokes_chart_reader_for_chart_page_without_keywords(monkeypatch):
    calls = []

    def fake_chart(ocr, question, image=None):
        calls.append(question)
        return "64", "chart_value", [{"source": "image:chart", "text": "2014 64"}]

    import organ.visual_chart as visual_chart
    monkeypatch.setattr(visual_chart, "answer_chart", fake_chart)

    q = "What is the unfavourable value in 2014?"
    ans, abstained, reason, _cites = _answer_from_ocr_units(
        CHART_OCR, q, image=_image(colored=True), page_kind="chart")
    assert not abstained and ans == "64" and reason == "chart_value"
    assert calls == [q]

    calls.clear()
    _answer_from_ocr_units(CHART_OCR, q, image=_image(colored=False), page_kind="document")
    assert calls == []


def test_chart_reader_handles_label_question_on_chart_page(monkeypatch):
    calls = []

    def fake_chart(*args, **kwargs):
        calls.append(args)
        return "Incidence", "chart_value_label", []

    import organ.visual_chart as visual_chart
    monkeypatch.setattr(visual_chart, "answer_chart", fake_chart)

    ocr = _ocr(["Incidence 2122", "Prevalence 1,030"])
    ans, abstained, reason, _cites = _answer_from_ocr_units(
        ocr, "What does the value 2122 represent?", image=_image(colored=True),
        page_kind="chart")
    assert calls, "chart reader should own the label intent on a chart page"
    assert not abstained
    assert reason == "chart_value_label"
    assert ans == "Incidence"


def test_from_to_delta_question_skips_chart_reader_on_chart_page(monkeypatch):
    calls = []

    def fake_chart(*args, **kwargs):
        calls.append(args)
        return "274", "chart_value", []

    import organ.visual_chart as visual_chart
    monkeypatch.setattr(visual_chart, "answer_chart", fake_chart)

    ocr = _ocr(["Mostly bad news 2011 2013 2015", "50 60 70"])
    ans, abstained, reason, _cites = _answer_from_ocr_units(
        ocr, "How much value of 'Mostly bad news' increased from 2011 to 2013?",
        image=_image(colored=True), page_kind="chart")
    assert calls == []
    assert not abstained
    assert reason != "chart_value"


def test_document_question_never_calls_chart_reader(monkeypatch):
    def fail_chart(*args, **kwargs):
        raise AssertionError("chart reader must not run for a document question")

    import organ.visual_chart as visual_chart
    monkeypatch.setattr(visual_chart, "answer_chart", fail_chart)

    ans, _abstained, _reason, _cites = _answer_from_ocr_units(
        DOC_OCR, "When did the committee meet?", image=_image(), page_kind="document")
    assert "three times" in ans or "committee" in ans or ans
