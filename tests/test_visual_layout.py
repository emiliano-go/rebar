"""Unit gates for the document layout organ."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organ.visual_core import OcrLine, OcrResult  # noqa: E402
from organ.visual_layout import analyze_layout, find_value, key_value_pairs  # noqa: E402


def _ocr(lines):
    rows = [OcrLine(i + 1, text, 92.0, (x, y, w, 18), len(text.split()))
            for i, (text, x, y, w) in enumerate(lines)]
    return OcrResult(True, "tesseract", "eng", "\n".join(r.text for r in rows),
                     lines=rows, word_count=sum(r.word_count for r in rows),
                     mean_confidence=92.0)


def test_layout_names_blocks_and_order():
    ocr = _ocr([
        ("ACME LIMITED", 400, 20, 200),
        ("Invoice", 400, 60, 90),
        ("Date: 12/03/2019", 400, 100, 160),
        ("Total: 42.00", 400, 130, 120),
        ("Page 1", 400, 720, 60),
    ])
    layout = analyze_layout(ocr)
    kinds = [b.kind for b in layout.blocks]
    assert "footer" in kinds, kinds
    assert layout.reading_order == sorted(layout.reading_order) or layout.columns == 2
    assert layout.summary()["blocks"] == len(layout.blocks)


def test_key_value_pairs_and_find_value():
    ocr = _ocr([
        ("Dealer: A. C. Monk", 10, 10, 200),
        ("Address: 12 Main Street", 10, 40, 220),
        ("Total", 10, 70, 60),
        ("975.00", 200, 70, 60),
    ])
    pairs = key_value_pairs(ocr)
    labels = {p["label"].lower(): p["value"] for p in pairs}
    assert "a. c. monk" in labels.get("dealer", "").lower(), pairs
    hit = find_value(ocr, ["total"])
    assert hit and "975" in hit["value"], hit


def test_receipt_fields_read_by_position():
    from organ.visual_layout import receipt_fields

    ocr = _ocr([
        ("BOOK TA .K (TAMAN DAYA)SDN 8HD", 20, 10, 320),
        ("NO.ST 55,57 & 59, JALAN SAGU 18,", 20, 40, 320),
        ("TAMAN DAYA,", 20, 60, 140),
        ("81100 JOHOR BAKRU,", 20, 80, 180),
        ("Date 25/12/2018 8:13:39 PM", 20, 110, 260),
        ("Total : 9.00", 20, 220, 120),
    ])
    fields = receipt_fields(ocr)
    assert "SDN BHD" in fields["company"], fields
    assert "JALAN SAGU" in fields["address"], fields
    assert fields["date"] == "25/12/2018", fields
    assert fields["total"].endswith("9.00"), fields
