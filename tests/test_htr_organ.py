"""Unit tests for the handwritten OCR head's Python edge (`organ/htr_organ.py`).

The Rust recognizer is exercised by `htr-rs`'s own cargo tests; here a tiny
fake binary stands in for it so the merge policy, the low-confidence line
selection and the page fallback are pinned without a 250 MB model.
"""
from __future__ import annotations

import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "organ")):
    if p not in sys.path:
        sys.path.insert(0, p)

from organ.htr_organ import (  # noqa: E402
    MIN_HTR_CONFIDENCE,
    _page_result_from_htr,
    enhance_ocr_with_htr,
    htr_available,
    match_htr_to_base,
    merge_htr_lines,
)
from organ.visual_core import ImagePayload, OcrLine, OcrResult  # noqa: E402

FAKE_BIN = r'''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
def val(name):
    return args[args.index(name) + 1] if name in args else None
if args[0] == "batch":
    manifest, out = val("--manifest"), val("--out")
    rows = [json.loads(l) for l in open(manifest) if l.strip()]
    with open(out, "w") as fh:
        for i, r in enumerate(rows):
            # Echo a fixed high-confidence reading for every crop.
            fh.write(json.dumps({"image": r["image"], "htr_text": "written %d" % i,
                                 "htr_raw": "written %d" % i, "htr_confidence": 0.9,
                                 "htr_low_confidence": False, "htr_corrections": []}) + "\n")
elif args[0] == "page":
    print(json.dumps({"lines": [
        {"text": "page line", "confidence": 0.8, "bbox": [0, 0, 50, 10]},
        {"text": "second line", "confidence": 0.7, "bbox": [0, 20, 50, 10]},
    ], "latency_ms": 5.0}))
'''


def _png(width: int = 240, height: int = 120) -> bytes:
    from PIL import Image, ImageDraw

    img = Image.new("L", (width, height), 255)
    d = ImageDraw.Draw(img)
    for y in (10, 50, 90):
        d.rectangle([10, y, 200, y + 14], fill=0)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _image() -> ImagePayload:
    data = _png()
    return ImagePayload(data=data, fmt="png", width=240, height=120,
                        byte_size=len(data), sha256="", source_kind="bytes",
                        source_label="test.png")


def _ocr(*lines) -> OcrResult:
    rows = [OcrLine(i + 1, text, conf, bbox, len(text.split()))
            for i, (text, conf, bbox) in enumerate(lines)]
    return OcrResult(True, "tesseract", "eng", "\n".join(r.text for r in rows),
                     lines=rows, word_count=sum(r.word_count for r in rows),
                     mean_confidence=sum(r.confidence for r in rows) / max(1, len(rows)))


class TestHtrMerge(unittest.TestCase):
    def test_htr_replaces_a_low_confidence_line(self):
        base = _ocr(("garbled", 20.0, (0, 0, 10, 10)))
        merged = merge_htr_lines(base, {1: {"text": "clear", "confidence": 0.9}})
        self.assertEqual(merged.lines[0].text, "clear")
        self.assertEqual(merged.backend, "tesseract+htr")

    def test_htr_does_not_replace_a_confident_line(self):
        base = _ocr(("already right", 95.0, (0, 0, 10, 10)))
        merged = merge_htr_lines(base, {1: {"text": "different", "confidence": 0.99}})
        self.assertEqual(merged.lines[0].text, "already right")

    def test_low_confidence_htr_is_rejected(self):
        base = _ocr(("garbled", 20.0, (0, 0, 10, 10)))
        merged = merge_htr_lines(
            base, {1: {"text": "still unsure", "confidence": MIN_HTR_CONFIDENCE - 0.1}})
        self.assertEqual(merged.lines[0].text, "garbled")

    def test_missing_htr_line_keeps_tesseract(self):
        base = _ocr(("keep", 20.0, (0, 0, 10, 10)))
        merged = merge_htr_lines(base, {})
        self.assertEqual(merged.lines[0].text, "keep")

    def test_lines_are_reindexed_in_reading_order(self):
        base = _ocr(("bottom", 10.0, (0, 50, 10, 10)), ("top", 10.0, (0, 0, 10, 10)))
        merged = merge_htr_lines(base, {1: {"text": "B", "confidence": 0.9},
                                       2: {"text": "T", "confidence": 0.9}})
        self.assertEqual([l.text for l in merged.lines], ["T", "B"])
        self.assertEqual([l.line_index for l in merged.lines], [1, 2])

    def test_page_result_from_htr(self):
        res = _page_result_from_htr({"lines": [
            {"text": "hello", "confidence": 0.8, "bbox": [0, 0, 10, 5]},
            {"text": "world", "confidence": 0.6, "bbox": [0, 10, 10, 5]},
        ]})
        self.assertEqual(res.backend, "htr")
        self.assertEqual(res.word_count, 2)
        self.assertAlmostEqual(res.mean_confidence, 70.0)

    def test_bbox_matching_survives_an_extra_detected_line(self):
        base = _ocr(("first", 10.0, (0, 0, 100, 20)),
                    ("second", 10.0, (0, 50, 100, 20)))
        htr = [
            {"text": "extra", "confidence": 0.9, "bbox": [0, 25, 100, 20]},
            {"text": "SECOND", "confidence": 0.9, "bbox": [0, 50, 100, 20]},
        ]
        matched = match_htr_to_base(base.lines, htr)
        # The extra line must not shift the replacement onto line 2: index
        # matching would have paired it with "first".
        self.assertEqual(matched[2]["text"], "SECOND")
        self.assertNotIn(1, matched)


class TestHtrEnhance(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.bin = root / "fake-htr"
        self.bin.write_text(FAKE_BIN)
        self.bin.chmod(self.bin.stat().st_mode | stat.S_IEXEC)
        self.model = root / "model"
        self.model.mkdir()
        self._env = {k: os.environ.get(k) for k in ("REBAR_HTR_BIN", "REBAR_HTR_MODEL_DIR")}
        os.environ["REBAR_HTR_BIN"] = str(self.bin)
        os.environ["REBAR_HTR_MODEL_DIR"] = str(self.model)

    def tearDown(self):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_available_with_binary_and_model(self):
        self.assertTrue(htr_available())

    def test_only_low_confidence_lines_are_sent_to_htr(self):
        base = _ocr(
            ("confident text is here now", 95.0, (10, 10, 120, 14)),
            ("garbled words appear too", 12.0, (10, 50, 120, 14)),
            ("", 0.0, (10, 90, 120, 14)),
        )
        merged = enhance_ocr_with_htr(_image(), base)
        # High-confidence line untouched; the other two replaced by the fake.
        self.assertEqual(merged.lines[0].text, "confident text is here now")
        self.assertEqual(merged.lines[1].text, "written 0")
        self.assertEqual(merged.lines[2].text, "written 1")

    def test_low_confidence_non_empty_page_uses_line_mode_not_page(self):
        rows = [(f"garbled line {i}", 10.0, (10, 10 + 20 * i, 120, 14))
                for i in range(8)]
        base = _ocr(*rows)
        merged = enhance_ocr_with_htr(_image(), base)
        # The fake page mode would return "page line"; line mode replaces the
        # low-confidence lines through the batch path instead.
        self.assertNotIn("page line", [l.text for l in merged.lines])
        self.assertEqual(merged.lines[0].text, "written 0")

    def test_line_batch_is_capped_to_the_lowest_confidence_lines(self):
        import organ.htr_organ as ho
        rows = [(f"garbled line {i}", 10.0 + i, (10, 10 + 20 * i, 120, 14))
                for i in range(30)]
        base = _ocr(*rows)
        old_cap = ho.MAX_HTR_LINES
        ho.MAX_HTR_LINES = 5
        try:
            merged = enhance_ocr_with_htr(_image(), base)
        finally:
            ho.MAX_HTR_LINES = old_cap
        # The five lowest-confidence lines (indices 0..4) are the ones read.
        self.assertEqual([l.text for l in merged.lines[5:]], [f"garbled line {i}" for i in range(5, 30)])

    def test_page_mode_when_tesseract_read_nothing(self):
        base = OcrResult(True, "tesseract", "eng", "", lines=[], word_count=0,
                         mean_confidence=0.0)
        merged = enhance_ocr_with_htr(_image(), base)
        self.assertEqual(merged.backend, "htr")
        self.assertEqual(merged.lines[0].text, "page line")
        self.assertEqual(len(merged.lines), 2)

    def test_falls_back_without_pil_or_binary(self):
        base = _ocr(("x", 10.0, (0, 0, 10, 10)))
        os.environ["REBAR_HTR_BIN"] = "/nonexistent/htr"
        self.assertIs(enhance_ocr_with_htr(_image(), base), base)


if __name__ == "__main__":
    unittest.main()
