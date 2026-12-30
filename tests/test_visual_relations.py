"""Relation questions about a picture, answered from boxes (fake detector)."""
import base64
import http.client
import io
import json
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tool_system"))
os.environ["REBAR_OCR_CACHE"] = "0"

from core_py import voice_lines  # noqa: E402
from organ.visual_boxes import Box, register_detector  # noqa: E402
from organ.visual_organ import analyze_image  # noqa: E402
from organ.visual_relations import parse_question, upright  # noqa: E402

FONT = "/usr/share/fonts/TTF/DejaVuSans.ttf"
BOXES = [
    Box("cup", 0.9, 200, 100, 260, 160),
    Box("cat", 0.8, 40, 100, 120, 170),
    Box("couch", 0.9, 0, 80, 180, 200),
    Box("clock", 0.2, 300, 10, 330, 40),  # under the threshold
]


@pytest.fixture
def fake():
    calls = []

    def detect(image, names=()):
        calls.append(tuple(names))
        return BOXES

    register_detector(detect, min_score=0.5)
    yield calls
    register_detector(None)


def _png(size=(400, 240), words=()):
    im = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(im)
    for xy, text, px in words:
        if not os.path.exists(FONT):
            pytest.skip("needs DejaVu")
        draw.text(xy, text, fill="black", font=ImageFont.truetype(FONT, px))
    out = io.BytesIO()
    im.save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def ask(question, image=None):
    return analyze_image(image or _png(), question=question)


@pytest.mark.parametrize("question,expected", [
    ("What is left of the mug?", "Left of the cup: the couch and the cat."),
    ("Is the cat left of the cup?", "Yes: the cat is left of the cup."),
    ("Is the cup inside the couch?", "No: the cup is not inside the couch."),
    ("Is the cat inside the sofa?", "Yes: the cat is inside the couch."),
    ("¿Qué hay a la izquierda de la taza?", "A la izquierda de «taza»: «sofá» y «gato»."),
    ("¿Está el gato dentro del sofá?", "Sí: «gato» está dentro de «sofá»."),
])
def test_relations_from_boxes(fake, question, expected):
    res = ask(question)
    assert res["answer"] == expected
    assert res["answered"] and res["citations"]


@pytest.mark.parametrize("question,name", [
    ("Is the cat inside the box?", "box"),
    ("What is above the clock?", "clock"),  # only a low-score box
])
def test_missing_is_not_detected(fake, question, name):
    res = ask(question)
    assert res["reason"] == "spatial_not_detected" and res["abstained"]
    assert "did not detect “%s”" % name in res["answer"]


def test_no_detector_is_said():
    res = ask("What is left of the mug?")
    assert res["reason"] == "spatial_no_detector" and res["abstained"]


def test_detector_failure_is_said():
    def broken(image, names=()):
        raise RuntimeError("boom")

    register_detector(broken)
    try:
        with pytest.raises(RuntimeError, match="boom"):
            ask("What is left of the mug?")
    finally:
        register_detector(None)


@pytest.mark.parametrize("question", [
    "what is in the picture", "is the temperature below 100?",
    "how much is left of the budget", "what is on the left?", "what is below freezing?",
])
def test_other_questions_are_left_alone(fake, question):
    assert not ask(question)["reason"].startswith("spatial_")


@pytest.mark.skipif(not shutil.which("tesseract"), reason="needs tesseract")
def test_small_image_ocr_boxes_match_detector_pixels():
    # under 500 px wide, OCR reads a 2x copy; the boxes must come back to 1x
    image = _png((400, 240), [((20, 20), "Revenue", 24), ((20, 150), "Total", 24)])
    register_detector(lambda data, names=(): [Box("cup", 0.9, 300, 20, 360, 50),
                                              Box("cat", 0.9, 30, 80, 90, 120)])
    try:
        right = ask("Is the cup right of \"Revenue\"?", image)
        assert right["answer"].startswith("Yes:"), right["answer"]
        below = ask("Is the cat below \"Revenue\"?", image)
        assert below["answer"].startswith("Yes:"), below["answer"]
        listed = ask("What is above \"Total\"?", image)
        assert "Revenue" in listed["answer"], listed["answer"]
    finally:
        register_detector(None)


@pytest.mark.skipif(not shutil.which("tesseract"), reason="needs tesseract")
def test_title_without_detector():
    image = _png((640, 480), [((200, 8), "Sales by region", 24), ((60, 200), "North 12", 20)])
    res = ask("what's below the chart title", image)
    assert "Sales by region" in res["answer"] and "North 12" in res["answer"], res["answer"]
    assert "no object detector" in res["answer"]


def test_upright_boxes():
    # orientation 6: the stored picture is shown rotated 90 degrees clockwise
    assert upright((0, 0, 10, 20), 6, 100, 50) == (30, 0, 50, 10)
    assert upright((1, 2, 3, 4), 1, 100, 50) == (1, 2, 3, 4)


def test_catalog_vocabularies_match():
    en, es = (voice_lines.catalog(c)["spatial"] for c in ("en", "es"))
    for part in ("cue", "words", "labels"):
        assert set(en[part]) == set(es[part])
    assert len(en["labels"]) == 80
    assert voice_lines.check() == []
    assert parse_question("que hay a la izquierda de la taza").lang == "es"


@pytest.mark.parametrize("stream", [False, True])
def test_chat_completions(fake, stream, tmp_path, monkeypatch):
    monkeypatch.setenv("REBAR_ALLOW_ANONYMOUS", "1")
    monkeypatch.setenv("REBAR_DECODER", "0")
    monkeypatch.setenv("REBAR_TOOL_DATA", str(tmp_path))
    import rebar_api
    monkeypatch.setattr(rebar_api, "ALLOW_ANONYMOUS", True)
    server = rebar_api.ThreadingHTTPServer(("127.0.0.1", 0), rebar_api.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=60)
        body = {"model": "rebar", "stream": stream, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Is the cat left of the mug?"},
            {"type": "image_url", "image_url": {"url": _png()}}]}]}
        conn.request("POST", "/v1/chat/completions", json.dumps(body),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read().decode()
        assert response.status == 200
        if stream:
            raw = "".join(
                json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
                for line in raw.splitlines()
                if line.startswith("data: {") and '"choices"' in line)
        assert "Yes: the cat is left of the cup." in raw, raw
    finally:
        server.shutdown()
        server.server_close()


DOC = [((20, 10), "Service agreement", 24), ((20, 80), "Interest rate 4 percent", 20),
       ((20, 140), "Total 900  Budget 1000", 20), ((20, 200), "Fee first year 30", 20)]


@pytest.mark.skipif(not shutil.which("tesseract"), reason="needs tesseract")
@pytest.mark.parametrize("question", [
    "What is the interest rate under the agreement?",
    "What is the interest rate under the contract?",
    "Is the total above the budget?",
    "What is the fee within the first year?",
    "¿Cuál es el total debajo del budget?",
    "¿Está el total dentro del budget?",
])
def test_document_questions_stay_with_the_text_readers(question):
    res = ask(question, _png((640, 480), DOC))
    assert not res["reason"].startswith("spatial_"), res["answer"]


@pytest.mark.parametrize("boxes,question,reason,text", [
    ([Box("cat", 0.9, 50, 90, 150, 160), Box("couch", 0.9, 0, 100, 300, 220)],
     "Is the cat above the couch?", "spatial_relation_grounded", "overlap"),
    ([Box("person", 0.9, 0, 0, 50, 100), Box("person", 0.9, 100, 0, 150, 100)],
     "Is the man left of the woman?", "spatial_same_label", "cannot tell them apart"),
    (BOXES, "Is the cat left of the red mug?", "spatial_relation_grounded", "did not check “red”"),
    (BOXES, "¿Está el gato a la izquierda de la taza roja?", "spatial_relation_grounded",
     "No comprobé «roja»"),
    (BOXES, "What is on the left side of the mug?", "spatial_relation_grounded", "cat"),
    (BOXES, "Is the cup on top of the cat?", "spatial_relation_grounded", "No:"),
])
def test_hard_cases(boxes, question, reason, text):
    register_detector(lambda image, names=(): boxes)
    try:
        res = ask(question)
        assert res["reason"] == reason and text in res["answer"], res["answer"]
    finally:
        register_detector(None)


def test_attribute_question_is_left_alone(fake):
    assert parse_question("What color is the cup left of the plate?") is None


@pytest.mark.skipif(not shutil.which("tesseract"), reason="needs tesseract")
@pytest.mark.parametrize("y,title", [(8, "SALES BY REGION"), (48, "Sales by region")])
def test_title_positions(y, title):
    image = _png((640, 480), [((200, y), title, 24), ((60, 200), "North 12", 20)])
    res = ask("what is below the title", image)
    assert title in res["answer"] and "North 12" in res["answer"], res["answer"]


def test_missing_title_is_said():
    res = ask("what is below the title")
    assert "which line is the title" in res["answer"], res["answer"]
