"""Unit gates for scene-text VQA and KIE answer selection."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organ.visual_answer import _answer_metadata_question, _answer_scene_text_fallback  # noqa: E402
from organ.visual_core import (  # noqa: E402
    ClassificationResult, ImagePayload, OcrLine, OcrResult, _DATE_RE,
)
from organ.visual_reader import _answer_from_ocr_units  # noqa: E402

IMG = ImagePayload(b"x", "jpeg", 930, 128, 100, "abc", "bytes", "formula.jpg")
CLS = ClassificationResult("document_text", 0.5,
                           [{"label": "document_text", "score": 0.5}],
                           "structural")


def _ocr(*rows):
    lines = [OcrLine(i + 1, text, 80.0, bbox, len(text.split()))
             for i, (text, bbox) in enumerate(rows)]
    return OcrResult(True, "tesseract", "eng", "\n".join(r.text for r in lines),
                     lines=lines, word_count=sum(r.word_count for r in lines),
                     mean_confidence=80.0)


def test_formula_question_using_latex_format_is_not_an_image_metadata_question():
    q = "please write out the expression of the formula in the image using latex format."
    assert _answer_metadata_question(IMG, q, "", []) is None
    # A real image-format question still routes to metadata.
    assert _answer_metadata_question(IMG, "what is the image format?", "", []) is not None


def test_scene_text_fallback_returns_the_prominent_line_only_on_short_pages():
    ocr = _ocr(("Microsoft", (100, 100, 240, 80)),
               ("Open", (0, 0, 40, 20)))
    hit = _answer_scene_text_fallback(ocr, "what store is this?")
    assert hit is not None
    assert hit[0] == "Microsoft" and hit[2] == "ocr_scene_text"
    # A long printed page is not treated as a scene.
    long_ocr = OcrResult(True, "tesseract", "eng", "word " * 30,
                         lines=[OcrLine(1, "word " * 30, 80.0, (0, 0, 10, 10), 30)],
                         word_count=30, mean_confidence=80.0)
    assert _answer_scene_text_fallback(long_ocr, "what store is this?") is None


def test_quoted_label_value_reads_same_row_and_row_below():
    same = _ocr(("NAME OF ACCOUNT: Walgreen Drug", (0, 0, 200, 18)))
    ans, abstained, reason, _c = _answer_from_ocr_units(
        same, "what is the value for 'NAME OF ACCOUNT'?")
    assert not abstained and reason == "ocr_quoted_label_value"
    assert ans == "Walgreen Drug", ans

    below = _ocr(("LORILLARD", (0, 0, 100, 18)),
                 ("Lorillard Tobacco Company", (0, 20, 200, 18)))
    ans2, abstained2, reason2, _c2 = _answer_from_ocr_units(
        below, "what is the value for 'LORILLARD ENTITIES:'?")
    assert not abstained2 and reason2 == "ocr_quoted_label_value"
    assert ans2 == "Lorillard Tobacco Company", ans2


def test_dashed_day_month_year_is_a_date():
    assert _DATE_RE.search("REG 26-02-2018 14:27")
    assert _DATE_RE.search("09/03/2018")
