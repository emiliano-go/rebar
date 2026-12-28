"""Default-on wiring for the visual/image/OCR organs."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT),):
    if p not in sys.path:
        sys.path.insert(0, p)

from organ import image_organ  # noqa: E402
from organ import visual_ocr  # noqa: E402
from organ.visual_core import ImagePayload, OcrLine, OcrResult  # noqa: E402


def _ocr() -> OcrResult:
    line = OcrLine(1, "hello", 90.0, (0, 0, 20, 10), 1)
    return OcrResult(True, "tesseract", "eng", "hello", lines=[line],
                     word_count=1, mean_confidence=90.0)


def _image() -> ImagePayload:
    return ImagePayload(b"x", "png", 10, 10, 1, "", "bytes", "test.png")


def test_image_organ_is_on_by_default(monkeypatch):
    monkeypatch.delenv("REBAR_IMAGE_ORGAN", raising=False)
    assert image_organ.enabled()
    monkeypatch.setenv("REBAR_IMAGE_ORGAN", "0")
    assert not image_organ.enabled()


def test_htr_auto_default_offers_low_confidence_lines(monkeypatch):
    monkeypatch.delenv("REBAR_OCR_HTR", raising=False)
    seen = {}

    def fake_enhance(image, base, lang="eng", force_page=False, line_mode=True, allow_page=True):
        seen["line_mode"] = line_mode
        return base

    with mock.patch("organ.htr_organ.enhance_ocr_with_htr", fake_enhance):
        assert visual_ocr._maybe_htr(_image(), _ocr(), "eng") is not None
    assert seen == {"line_mode": True}


def test_htr_explicit_on_allows_line_replacement(monkeypatch):
    monkeypatch.setenv("REBAR_OCR_HTR", "1")
    seen = {}

    def fake_enhance(image, base, lang="eng", force_page=False, line_mode=True, allow_page=True):
        seen["line_mode"] = line_mode
        return base

    with mock.patch("organ.htr_organ.enhance_ocr_with_htr", fake_enhance):
        visual_ocr._maybe_htr(_image(), _ocr(), "eng")
    assert seen == {"line_mode": True}


def test_htr_explicit_off_skips_head(monkeypatch):
    monkeypatch.setenv("REBAR_OCR_HTR", "0")
    base = _ocr()
    with mock.patch("organ.htr_organ.enhance_ocr_with_htr") as enhance:
        assert visual_ocr._maybe_htr(_image(), base, "eng") is base
    enhance.assert_not_called()


def test_vision_cq_runs_only_when_forced(monkeypatch):
    import organ.visual_encoding as ve

    calls = []

    class Tower:
        backend = "siglip2"
        meta = {"width": 8, "height": 8, "mean": [0.5] * 3, "std": [0.5] * 3, "rescale": 1 / 255}

        def image(self, pixels):
            calls.append("onnx")
            return [[1.0] + [0.0] * 767]

    def fake_cq(image, preproc):
        calls.append("cq")
        return [0.01] * 768

    monkeypatch.setitem(ve._CLIP_STATE, "img_cache", {})
    monkeypatch.setattr(ve, "_load_tower", lambda: Tower())
    monkeypatch.setattr(ve, "pixel_array", lambda image, preproc: None)
    monkeypatch.setattr("organ.vision_cq_runtime.encode_image", fake_cq)
    monkeypatch.delenv("REBAR_VISION_CQ", raising=False)
    backend, _feats, vec = ve._encode_image_features(_image())
    assert calls == ["onnx"] and backend == "siglip2" and len(vec) == 768
    ve._CLIP_STATE["img_cache"].clear()
    monkeypatch.setenv("REBAR_VISION_CQ", "force")
    ve._encode_image_features(_image())
    assert calls == ["onnx", "cq"]


def test_vqa_head_default_path(monkeypatch):
    monkeypatch.delenv("REBAR_VQA_HEAD", raising=False)
    from organ.visual_vqa_head import default_head_path

    path = default_head_path()
    assert path is None or path.endswith(os.path.join("models", "vision_head",
                                                      "vqa_head.pt"))
