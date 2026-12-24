"""Gates for the Rust chart-geometry organ and its Python fallback.

The Rust side owns the pixels (organ-rs/src/chartgeom.rs) and is reached
through ctypes; these tests cover the boundary that Python owns: when the
reader is allowed to run, how OCR boxes are mapped into image coordinates,
what happens when the shared library is missing, and that the Rust reasoning
and the OCR-text fallback agree on the same grounded marks.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organ.visual_chart import answer_chart  # noqa: E402
from organ.visual_chart_geom import (  # noqa: E402
    _ocr_coord_scale,
    chart_geometry_enabled,
    looks_like_chart,
    rust_available,
)
from organ.visual_core import OcrResult, OcrWord  # noqa: E402
from organ.visual_image import load_image_input  # noqa: E402

pytestmark = pytest.mark.skipif(
    not rust_available(), reason="organ-rs shared library not built")


def _ocr(rows, pitch=30, char_w=8):
    words = []
    for r, row in enumerate(rows):
        for text, x in row:
            words.append(OcrWord(text=text, confidence=90.0,
                                 bbox=(x, r * pitch,
                                       max(10, len(text) * char_w), 18),
                                 line_index=r + 1))
    return OcrResult(True, "tesseract", "eng", "", words=words,
                     word_count=len(words), mean_confidence=90.0)


def _bar_chart_png(path):
    """A 420x320 bar chart: axis, three ticks, three labelled bars."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (420, 320), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.line([(60, 30), (60, 260)], fill=(0, 0, 0), width=1)
    d.line([(58, 260), (390, 260)], fill=(0, 0, 0), width=1)
    for y in (60, 160, 260):
        d.line([(52, y), (60, y)], fill=(0, 0, 0), width=1)
    for x, top, col in ((90, 160, (40, 90, 200)),
                       (160, 110, (200, 60, 50)),
                       (230, 210, (40, 160, 80))):
        d.rectangle([x, top, x + 40, 260], fill=col)
    im.save(path)


def _bar_ocr():
    # The chart is 420 px wide, so the real OCR path upscales it 2x before
    # Tesseract runs; word boxes are therefore in 2x coordinates and the
    # geometry bridge maps them back (organ.visual_chart_geom._ocr_coord_scale).
    words = [
        OcrWord("0", 90.0, (50, 504, 44, 32), 1),
        OcrWord("10", 90.0, (50, 304, 44, 32), 2),
        OcrWord("20", 90.0, (50, 104, 44, 32), 3),
        OcrWord("Alpha", 90.0, (190, 530, 80, 32), 4),
        OcrWord("Beta", 90.0, (330, 530, 68, 32), 4),
        OcrWord("Gamma", 90.0, (464, 530, 96, 32), 4),
    ]
    return OcrResult(True, "tesseract", "eng", "", words=words,
                     word_count=len(words), mean_confidence=90.0)


@pytest.fixture()
def chart_image():
    td = tempfile.mkdtemp(prefix="chartgeom_test_")
    path = os.path.join(td, "chart.png")
    _bar_chart_png(path)
    payload = load_image_input(path)
    yield payload
    try:
        os.unlink(path)
        os.rmdir(td)
    except OSError:
        pass


def test_chart_likeness_gate_keeps_documents_out():
    prose = _ocr([[("The", 0), ("committee", 60), ("met", 180), ("twice", 240)]] * 8)
    prose = OcrResult(prose.available, prose.backend, prose.lang, "",
                      words=prose.words, word_count=prose.word_count,
                      mean_confidence=90.0)
    assert not looks_like_chart("How many meetings were held?", prose)
    charty = _ocr([[("0", 0), ("20", 80), ("40", 160), ("60", 240)],
                   [("Alpha", 0), ("12", 200)],
                   [("Beta", 0), ("31", 200)]])
    assert looks_like_chart("What is the value of Beta?", charty)
    assert looks_like_chart("describe this chart", prose)


def test_ocr_boxes_are_mapped_back_from_the_upscaled_ocr_image():
    class _Img:
        width = 320
        height = 240

    assert _ocr_coord_scale(_Img()) == 2.0  # width < 500 -> OCR ran at 2x
    _Img.width = 800
    assert _ocr_coord_scale(_Img()) == 1.0


def test_geometry_flag_defaults_on(monkeypatch):
    monkeypatch.delenv("REBAR_CHART_GEOM", raising=False)
    assert chart_geometry_enabled()
    monkeypatch.setenv("REBAR_CHART_GEOM", "0")
    assert not chart_geometry_enabled()
    monkeypatch.setenv("REBAR_CHART_GEOM", "1")
    assert chart_geometry_enabled()


def test_geometry_answers_synthetic_bar_chart(chart_image, monkeypatch):
    monkeypatch.setenv("REBAR_CHART_GEOM", "1")
    ocr = _bar_ocr()
    hit = answer_chart(ocr, "What is the maximum value?", image=chart_image)
    assert hit is not None
    assert hit[0] == "15", hit
    hit = answer_chart(ocr, "Which category has the lowest value?", image=chart_image)
    assert hit is not None
    assert hit[0] == "Gamma", hit


def test_flag_off_keeps_the_ocr_text_fallback(chart_image, monkeypatch):
    monkeypatch.setenv("REBAR_CHART_GEOM", "0")
    ocr = _ocr([[("Blue", 0), ("10", 200)],
                [("Green", 0), ("20", 200)]])
    hit = answer_chart(ocr, "What is the maximum value?", image=chart_image)
    assert hit is not None and hit[0] == "20", hit


def _ocr_from_points(points):
    rows = []
    for p in points:
        label = p.get("label") or p.get("series") or ""
        raw = p.get("raw") or str(p.get("value"))
        if label:
            rows.append([(label, 0), (raw, 200)])
    return _ocr(rows)


@pytest.mark.parametrize("question", [
    "What is the maximum value?",
    "What is the lowest value?",
    "What is the total?",
    "What is the difference between Alpha and Gamma?",
])
def test_rust_reasoning_matches_python_fallback_on_same_marks(chart_image, monkeypatch, question):
    monkeypatch.setenv("REBAR_CHART_GEOM", "1")
    from organ.visual_chart_geom import analyze_chart_image

    ocr = _bar_ocr()
    result = analyze_chart_image(chart_image, ocr, question)
    assert result and result.get("points")
    rust_answer = (result.get("answer") or {}).get("text")
    py_answer = answer_chart(_ocr_from_points(result["points"]), question)
    assert rust_answer is not None and py_answer is not None
    assert str(rust_answer) == str(py_answer[0]), (rust_answer, py_answer)
