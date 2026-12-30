"""Tests for per-user handwriting shapes, marks, personal model, and reader."""
from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from organ.handwriting import personal
from organ.handwriting import (
    features_from_crop,
    mark_page,
    person,
    HandwritingError,
    add_line_mark,
    add_mark,
    handwriting_dir,
    has_model,
    last_promotion,
    list_marks,
    load_model,
    marks_path,
    page_path,
    predict_shapes,
    printed_control_examples,
    promote_personal_model,
    read,
    save_model,
    segment_page,
    train_model_from_marks,
    withdraw_mark,
)


def _font(size: int = 48):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _line_image(text: str = "abc 123") -> Image.Image:
    image = Image.new("L", (1000, 160), 255)
    ImageDraw.Draw(image).text((24, 28), text, fill=0, font=_font())
    return image


def _distinct_line_image(text: str, salt: int) -> Image.Image:
    image = _line_image(text)
    # Change one background pixel so each page has its own content id.
    image.putpixel((955, 150), 255 - (salt % 100) - 1)
    return image


def _fake_general(text: str, line, confidence: float = 0.2):
    def reader(_page):
        return {
            "lines": [
                {
                    "line_index": 1,
                    "text": text,
                    "confidence": confidence,
                    "bbox": list(line.bbox),
                }
            ]
        }

    return reader


@pytest.fixture()
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "tool_data"
    monkeypatch.setenv("REBAR_DATA_ROOT", str(root))
    return root


def _mark_page(user: str, text: str = "abc 123"):
    image = _line_image(text)
    for salt in range(5):
        image = _distinct_line_image(text, salt)
        page = segment_page(image)
        line = page.lines[0]
        marks = add_line_mark(user, image, line, text)
    # five lines are too few to judge a model (see promote_personal_model): this helper saves one by hand
    places = personal.line_places(list_marks(user, include_withdrawn=True))
    learn = [m for m in list_marks(user) if not personal.held_back(places[personal._line_key(m)])]
    save_model(user, train_model_from_marks(learn, user=user))
    return image, page, line, marks


def test_segmentation_returns_lines_shapes_and_boxes(data_root):
    image = _line_image()
    page = segment_page(image)
    assert len(page.lines) == 1
    line = page.lines[0]
    assert len(line.shapes) == len("abc123")
    xs = [shape.bbox[0] for shape in line.shapes]
    assert xs == sorted(xs)
    for shape in line.shapes:
        x, y, width, height = shape.bbox
        assert 0 <= x < image.width and 0 <= y < image.height
        assert width > 0 and height > 0
        assert len(shape.features) == 264
    assert "L1-S0" == line.shapes[0].shape_id


def test_unreadable_image_and_page_ids_are_explicit(data_root, tmp_path):
    page = segment_page(_line_image())
    line = page.lines[0]
    marks = add_line_mark("alice", _line_image(), line, "abc 123")
    page_id = marks[0]["page_id"]
    assert page_path("alice", page_id).is_file()
    assert not page_path("alice", page_id).is_relative_to(handwriting_dir("bob"))
    with pytest.raises(HandwritingError, match="unreadable image"):
        read(tmp_path / "missing.png", "alice")


def test_marks_are_append_only_and_withdrawable_per_user(data_root):
    image, page, line, marks = _mark_page("alice")
    assert len(marks) == 6
    assert len(list_marks("alice")) == 30
    assert list_marks("bob") == []

    before = marks_path("alice").read_text(encoding="utf-8")
    target = marks[0]
    withdrawn = withdraw_mark("alice", target["mark_id"])
    assert withdrawn["withdrawn"] is True
    after = marks_path("alice").read_text(encoding="utf-8")
    assert after.startswith(before)
    assert len(after.splitlines()) == len(before.splitlines()) + 1
    assert len(list_marks("alice")) == 29
    assert len(list_marks("alice", include_withdrawn=True)) == 30
    assert len(list_marks("bob")) == 0
    with pytest.raises(HandwritingError, match="already withdrawn"):
        withdraw_mark("alice", target["mark_id"])


def test_add_mark_accepts_a_shape_and_trains_only_that_user(data_root):
    image = _line_image()
    page = segment_page(image)
    shape = page.lines[0].shapes[0]
    record = add_mark("alice", image, shape, "a")
    assert record["label"] == "a"
    assert record["bbox"] == list(shape.bbox)
    assert not has_model("alice")
    for salt in range(1, 5):
        other = _distinct_line_image("abc 123", salt)
        other_page = segment_page(other)
        add_line_mark("alice", other, other_page.lines[0], "abc 123")
    assert not has_model("alice")               # five lines, none typed-and-held: nothing is judged
    save_model("alice", train_model_from_marks(list_marks("alice"), user="alice"))
    assert has_model("alice")
    assert not has_model("bob")
    with pytest.raises(HandwritingError, match="no personal handwriting model"):
        load_model("bob")


def test_read_uses_personal_word_when_general_is_wrong(data_root):
    image, page, line, _marks = _mark_page("alice")
    reader = _fake_general("abx 123", line, confidence=0.2)
    lines = read(image, "alice", general_reader=reader)
    assert len(lines) == 1
    result = lines[0]
    assert result.text == "abc 123"
    assert result.source == "mixed"
    by_text = {word.text: word for word in result.words}
    assert by_text["abc"].source == "personal"
    assert by_text["abc"].decided_by == "personal"
    assert by_text["123"].source == "general"


def test_read_keeps_general_when_reader_is_confident(data_root):
    image, page, line, _marks = _mark_page("alice")
    reader = _fake_general("abx 123", line, confidence=0.99)
    result = read(image, "alice", general_reader=reader)[0]
    assert result.text == "abx 123"
    assert all(word.source == "general" for word in result.words)


def test_read_errors_when_model_or_general_lines_missing(data_root):
    image, page, line, _marks = _mark_page("alice")
    with pytest.raises(HandwritingError, match="no personal handwriting model"):
        read(image, "bob", general_reader=_fake_general("abc 123", line))
    with pytest.raises(HandwritingError, match="no lines"):
        read(image, "alice", general_reader=lambda _page: {"lines": []})


def test_promotion_refuses_a_worse_model_and_keeps_old(data_root):
    good_images = [_distinct_line_image("abc", index) for index in range(10)]
    good_marks_by_page = []
    for image in good_images:
        page = segment_page(image)
        marks = add_line_mark("alice", image, page.lines[0], "abc", auto_promote=False)
        good_marks_by_page.append((image, page, marks))
    holdout_keys = [f"{pages[2][0]['page_id']}:{pages[2][0]['line_index']}" for pages in good_marks_by_page[8:]]
    old_model = train_model_from_marks(
        [mark for _image, _page, marks in good_marks_by_page[:8] for mark in marks],
        user="alice",
    )
    save_model("alice", old_model)
    old_id = old_model["model_id"]

    # Corrupt the first eight training lines and keep the last two held back.
    for image, page, marks in good_marks_by_page[:8]:
        for mark in marks:
            withdraw_mark("alice", mark["mark_id"], auto_promote=False)
        for shape in page.lines[0].shapes:
            add_mark("alice", image, shape, "x", auto_promote=False)

    result = promote_personal_model("alice", holdout_lines=holdout_keys)
    assert result.promoted is False
    assert "not replaced" in result.message
    assert result.reason == "candidate did not read held-back lines strictly better"
    assert load_model("alice")["model_id"] == old_id
    assert last_promotion("alice")["promoted"] is False


def test_promotion_refuses_a_candidate_that_worsens_printed_text(data_root):
    examples = list(printed_control_examples())
    printed_marks = [
        {
            "label": label,
            "features": list(features),
            "page_id": "printed",
            "line_index": index,
        }
        for index, (features, label) in enumerate(examples)
    ]
    old_model = train_model_from_marks(printed_marks, user="alice")
    save_model("alice", old_model)
    for salt in range(10):
        image = _distinct_line_image("abc 123", salt)
        page = segment_page(image)
        add_line_mark("alice", image, page.lines[0], "abc 123", auto_promote=False)

    result = promote_personal_model("alice", printed_examples=examples)
    assert result.promoted is False
    assert result.reason == "candidate made printed text worse"
    assert "not replaced" in result.message
    assert load_model("alice")["model_id"] == old_model["model_id"]


def test_withdrawing_all_marks_does_not_destroy_the_active_model(data_root):
    image, page, line, marks = _mark_page("alice")
    old_id = load_model("alice")["model_id"]
    for mark in list_marks("alice"):
        withdraw_mark("alice", mark["mark_id"])
    assert list_marks("alice") == []
    assert load_model("alice")["model_id"] == old_id


def test_too_few_lines_keeps_marks_and_reports_missing_lines(data_root):
    image = _line_image("abc 123")
    page = segment_page(image)
    marks = add_line_mark("alice", image, page.lines[0], "abc 123")
    assert len(marks) == 6
    assert not has_model("alice")
    result = promote_personal_model("alice")
    assert result.promoted is False
    assert result.lines_needed == 9              # ten lines hold back two (places 4 and 9); the stricter rule
    assert "mark 9 more line(s)" in result.message
    assert len(list_marks("alice")) == 6


def test_noise_marks_are_never_promoted(data_root):
    import random

    rng = random.Random(7)
    for salt in range(12):
        image = _distinct_line_image("abc 123", salt)
        page = segment_page(image)
        for shape in page.lines[0].shapes:
            add_mark(
                "alice",
                image,
                shape,
                rng.choice("xyz"),
                auto_promote=False,
            )
    result = promote_personal_model("alice")
    assert result.promoted is False
    assert not has_model("alice")


def test_holdout_is_fixed_and_never_trained_by_old_or_new(data_root):
    from organ.handwriting import load_holdout

    image, page, line, _marks = _mark_page("alice")
    first = load_holdout("alice")
    assert first
    model = load_model("alice")
    assert not (set(model["training_lines"]) & first)
    for salt in range(5, 10):
        other = _distinct_line_image("abc 123", salt)
        other_page = segment_page(other)
        add_line_mark("alice", other, other_page.lines[0], "abc 123")
    assert first <= load_holdout("alice")       # the held-back set only grows, it never shrinks
    assert not (set(load_model("alice")["training_lines"]) & first)


def _general(monkeypatch, wrong, sure=0.2):
    """The general reader, faked: it reads every line as `wrong`, and printed lines rightly unless told."""
    printed = {image.tobytes(): text for image, text in personal.printed_lines()}
    seen = []

    def read_line(image):
        seen.append(1)
        text = printed.get(image.tobytes())
        return {"text": wrong if text is None else text, "confidence": sure if text is None else 0.99}
    monkeypatch.setattr(personal, "general_line", read_line)
    return seen


def _mark_lines(user, count, label=None, text="abc", start=0):
    for i in range(start, start + count):
        image = _distinct_line_image(text, i)
        line = segment_page(image).lines[0]
        if label is None:
            add_line_mark(user, image, line, text, auto_promote=False)
        else:                                   # wrong letters learned, the right text typed
            for shape in line.shapes:
                add_mark(user, image, shape, label(), text=text, auto_promote=False)


def test_too_few_lines_promote_nothing_and_say_how_many_are_missing(data_root, monkeypatch):
    _general(monkeypatch, "abx")
    _mark_lines("alice", 7)
    result = promote_personal_model("alice")
    assert not result.promoted and "3 more" in result.message and not has_model("alice")


def test_a_first_model_has_to_beat_the_general_reader(data_root, monkeypatch):
    _general(monkeypatch, "abx")
    _mark_lines("alice", 10)
    result = promote_personal_model("alice")
    assert result.promoted and result.old_heldout == (2, 6) and result.new_heldout == (0, 6)
    _general(monkeypatch, "abc")
    _mark_lines("bob", 10)
    assert not promote_personal_model("bob").promoted and not has_model("bob")       # nothing left to better


def test_noise_is_never_promoted(data_root, monkeypatch):
    rng = random.Random(3)
    _general(monkeypatch, "abx")               # wrong and unsure: room for a better one
    for n in (3, 10, 15, 25):
        _mark_lines("noise%d" % n, n, label=lambda: rng.choice("qwzkvjhg"))
        assert not promote_personal_model("noise%d" % n).promoted and not has_model("noise%d" % n)


def test_a_line_that_judges_is_never_learned_from(data_root, monkeypatch):
    _general(monkeypatch, "abx")
    learned, judged = set(), set()
    real_train, real_held = personal.train_model_from_marks, personal._held_lines

    def train(marks, **kw):
        marks = list(marks)
        learned.update(personal._line_key(m) for m in marks)
        return real_train(marks, **kw)

    def held(user, marks, root):
        judged.update(personal._line_key(m) for m in marks)
        return real_held(user, marks, root)
    monkeypatch.setattr(personal, "train_model_from_marks", train)
    monkeypatch.setattr(personal, "_held_lines", held)
    for i in range(1, 16):
        _mark_lines("alice", 1, start=i)
        if i == 7:                              # withdrawn lines keep their place
            withdraw_mark("alice", list_marks("alice")[0]["mark_id"], auto_promote=False)
        promote_personal_model("alice")
    assert len(judged) == 3 and not learned & judged


def test_a_worse_model_does_not_replace_the_one_in_use(data_root, monkeypatch):
    _general(monkeypatch, "abx")
    _mark_lines("alice", 10)
    old = promote_personal_model("alice").model_id
    for mark in list_marks("alice"):
        place = personal.line_places(list_marks("alice", include_withdrawn=True))[personal._line_key(mark)]
        if not personal.held_back(place):
            withdraw_mark("alice", mark["mark_id"], auto_promote=False)
    _mark_lines("alice", 5, label=lambda: "x", start=20)
    result = promote_personal_model("alice")
    assert not result.promoted and "strictly better" in result.reason
    assert load_model("alice")["model_id"] == old and last_promotion("alice")["promoted"] is False


def test_a_model_that_worsens_printed_text_is_refused(data_root, monkeypatch):
    seen = _general(monkeypatch, "abx")
    _mark_lines("alice", 10)
    real = personal._errors
    printed = personal.printed_lines()[0][0]
    monkeypatch.setattr(personal, "_errors", lambda model, lines, said: (9, 62) if model and lines[0][0] is printed else real(model, lines, said))
    result = promote_personal_model("alice")
    assert not result.promoted and result.reason == "candidate made printed text worse"
    count = len(seen)
    promote_personal_model("alice")
    assert len(seen) == count                   # each line is read by the general reader once


def test_a_page_typed_line_by_line(data_root, monkeypatch):
    _general(monkeypatch, "abx")
    image = Image.new("L", (600, 1500), 255)
    for i in range(10):
        ImageDraw.Draw(image).text((24, 20 + 145 * i), "abc", fill=0, font=_font())
    with pytest.raises(HandwritingError, match="2 lines were typed and 10"):
        mark_page("alice", image, "abc\nabc")
    assert list_marks("alice") == []
    got = mark_page("alice", image, "\n".join(["abc"] * 10))
    assert got["lines"] == 10 and got["letters"] == 30 and got["model"]["promoted"]


def test_names_that_are_no_folder_name_never_share_one():
    assert person("alice") == "alice" and person(None) == "default"
    assert len({person("a@b"), person("a_b"), person("a b"), person("..")}) == 4


def test_the_picture_reader_uses_the_model_of_the_one_who_asks(data_root, monkeypatch):
    from organ import visual_ocr
    from organ.visual_core import OcrLine, OcrResult
    image, _page, line, _marks = _mark_page("alice")
    read_as = OcrResult(available=True, backend="tesseract", lang="eng", full_text="abx 123", lines=[OcrLine(1, "abx 123", 20.0, line.bbox, 2)],
                        word_count=2, mean_confidence=20.0, low_confidence_warning=True, latency_ms=0.0)
    got = visual_ocr._personal(image, read_as, "alice", True)
    assert got.full_text == "abc 123" and got.backend.endswith("+personal")
    assert visual_ocr._personal(image, read_as, "bob", True) is read_as
    assert visual_ocr._personal(image, read_as, "alice", False) is read_as
    sure = replace(read_as, lines=[OcrLine(1, "abx 123", 96.0, line.bbox, 2)])
    assert visual_ocr._personal(image, sure, "alice", True).full_text == "abx 123"
