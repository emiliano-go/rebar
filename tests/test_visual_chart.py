"""Unit gates for chart OCR numeric reasoning."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organ.visual_chart import answer_chart, extract_points  # noqa: E402
from organ.visual_core import OcrResult, OcrWord  # noqa: E402


def _ocr(rows, pitch=28, char_w=9):
    words = []
    for r, row in enumerate(rows):
        for text, x in row:
            words.append(OcrWord(text=text, confidence=90.0,
                                 bbox=(x, r * pitch, max(10, len(text) * char_w), 18),
                                 line_index=r + 1))
    return OcrResult(True, "tesseract", "eng", "", words=words,
                     word_count=len(words), mean_confidence=90.0)


def test_points_pair_numbers_with_their_row_labels():
    ocr = _ocr([[("Blue", 0), ("10", 200)],
                [("Green", 0), ("20", 200)],
                [("Red", 0), ("5", 200)]])
    pts = extract_points(ocr)
    by = {p.label: p.value for p in pts}
    assert by.get("Green") == 20 and by.get("Blue") == 10, by


def test_max_value_and_argmax():
    ocr = _ocr([[("Blue", 0), ("10", 200)],
                [("Green", 0), ("20", 200)],
                [("Red", 0), ("5", 200)]])
    ans, _why, _c = answer_chart(ocr, "What is the maximum value?")
    assert ans == "20", ans
    ans, _why, _c = answer_chart(ocr, "Which color has the highest value?")
    assert ans == "Green", ans


def test_minimum_and_difference():
    ocr = _ocr([[("Blue", 0), ("10", 200)],
                [("Green", 0), ("20", 200)],
                [("Red", 0), ("5", 200)]])
    ans, _why, _c = answer_chart(ocr, "What is the lowest value?")
    assert ans == "5", ans
    ans, _why, _c = answer_chart(ocr, "What is the difference between blue and green?")
    assert ans == "10", ans


def test_value_of_a_named_series_keeps_its_surface():
    ocr = _ocr([[("Revenue", 0), ("12.5%", 200)],
                [("Cost", 0), ("7%", 200)]])
    ans, _why, _c = answer_chart(ocr, "What is the value of revenue?")
    assert ans == "12.5%", ans


def test_axis_tick_rows_are_not_data():
    ocr = _ocr([[("0", 0), ("10", 100), ("20", 200)],
                [("Blue", 0), ("10", 200)]])
    pts = extract_points(ocr)
    assert all(p.raw != "20" or p.label.lower() != "blue" for p in pts)
