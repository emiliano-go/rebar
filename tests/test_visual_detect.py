"""Detector routing, question gating and failure behaviour. No weights are loaded."""
from __future__ import annotations

import io
from types import SimpleNamespace

import pytest

from model import detect as det
from organ import visual_detect
from organ.internal.scene import scene_from_image
from organ.visual_detect import answer_from_boxes, parse_question


def _png() -> bytes:
    Image = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    Image.new("RGB", (90, 60), "white").save(buf, "PNG")
    return buf.getvalue()


def _ocr(words: int = 0):
    return SimpleNamespace(word_count=words)


PHOTO = SimpleNamespace(top_label="photo_or_non_text")


def test_labels_route_by_coco_coverage():
    assert det.coco_class("kittens") == "cat"
    assert det.coco_class("people") == "person"
    assert det.coco_class("sports balls") == "sports ball"
    assert det.coco_class("man") is None
    assert det.coco_class("black cat") is None


@pytest.mark.parametrize("question,parsed", [
    ("How many cats are there?", ("count", "cats")),
    ("how many people are in the picture", ("count", "people")),
    ("Is there a dog in this image?", ("presence", "dog")),
    ("Do you see any traffic lights?", ("presence", "traffic lights")),
    ("Where is the train?", ("where", "train")),
    ("How many cats are on the train?", None),
    ("How many cats are sleeping?", None),
    ("Is there a cat on the train?", None),
    ("Is the cat left of the train?", None),
    ("How many words are there?", None),
    ("What is the total?", None),
])
def test_parse_question(question, parsed):
    assert parse_question(question) == parsed


def test_pages_of_text_never_reach_a_detector(monkeypatch):
    monkeypatch.setattr(det, "detect", lambda *a, **k: pytest.fail("detector called"))
    page = SimpleNamespace(top_label="receipt_invoice")
    image = SimpleNamespace(data=b"")
    assert answer_from_boxes(image, _ocr(12), page, "how many bottles?") is None
    assert answer_from_boxes(image, _ocr(40), PHOTO, "how many bottles?") is None


def test_uncovered_word_is_left_alone_when_open_detector_is_off(monkeypatch):
    monkeypatch.delenv("REBAR_DETECT_OPEN", raising=False)
    monkeypatch.setattr(det, "owl_boxes", lambda *a, **k: pytest.fail("OWLv2 loaded"))
    image = SimpleNamespace(data=b"")
    assert answer_from_boxes(image, _ocr(), PHOTO, "is there a teapot?") is None
    assert det.detect(b"", ["teapot"]) == []


def test_answers_cite_boxes_and_never_say_no(monkeypatch):
    monkeypatch.setattr(det, "dfine_boxes", lambda pil, classes=None: [
        ("cat", 0.9, 0, 0, 20, 20), ("cat", 0.8, 60, 30, 90, 60)])
    image = SimpleNamespace(data=_png())
    hit = answer_from_boxes(image, _ocr(), PHOTO, "how many kittens are there?")
    assert hit["answer"] == "I count 2 kittens."
    assert [c["box"] for c in hit["citations"]] == [[0, 0, 20, 20], [60, 30, 90, 60]]
    monkeypatch.setattr(det, "dfine_boxes", lambda pil, classes=None: [])
    miss = answer_from_boxes(image, _ocr(), PHOTO, "is there a dog?")
    assert miss["abstained"] and miss["reason"] == "detector_not_found"
    assert not miss["answer"].lower().startswith("no")


def test_locator_returns_the_asked_word(monkeypatch):
    monkeypatch.setattr(det, "dfine_boxes",
                        lambda pil, classes=None: [("cat", 0.9, 1, 2, 30, 40)])
    scene = scene_from_image(_png(), ["kitten", "teapot"], det.locate, min_score=0.0)
    assert [(p.value, p.box) for p in scene.percepts] == [("kitten", (1, 2, 30, 40))]
    assert scene.missing == ("teapot",)


@pytest.mark.parametrize("orientation", range(1, 9))
def test_stored_grid_boxes_invert_the_relation_readers_rotation(orientation):
    from organ.visual_relations import upright

    stored = (10.0, 20.0, 30.0, 70.0)
    shown = upright(stored, orientation, 100, 200)
    assert det._stored(shown, orientation, 100, 200) == stored


def test_relation_reader_gets_boxes_with_usual_names(monkeypatch):
    monkeypatch.setattr(det, "dfine_boxes",
                        lambda pil, classes=None: [("aeroplane", 0.9, 1, 2, 30, 40)])
    [box] = det.spatial_detect(_png(), ("plane",))
    assert (box.label, box.xyxy) == ("airplane", (1, 2, 30, 40))


def test_missing_weights_are_an_error_not_a_fallback(monkeypatch, tmp_path):
    from organ import visual_organ

    from model.rust_encoder import ONNX_ROOT

    monkeypatch.setenv("REBAR_VISION_MODEL", str(ONNX_ROOT / "vision_tower"))
    monkeypatch.setattr("model.rust_encoder.ONNX_ROOT", tmp_path)
    monkeypatch.setattr(det, "_LOADED", {})
    with pytest.raises(det.DetectorError):
        det.detect(_png(), ["cat"])
    monkeypatch.setattr(visual_detect, "_MAX_WORDS", 10_000)
    with pytest.raises(det.DetectorError):
        visual_organ.handle_visual_chat_turn(
            [{"path": str(_write(tmp_path))}], "how many cats are there?")


def _write(tmp_path):
    path = tmp_path / "blank.png"
    path.write_bytes(_png())
    return path
