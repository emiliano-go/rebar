"""Unit gates for the visual VQA organ routing and fusion."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organ.visual_classify import ClassificationResult  # noqa: E402
from organ.visual_core import OcrResult, OcrWord  # noqa: E402
from organ.visual_organ import ImagePayload  # noqa: E402
from organ.visual_vqa import answer_vqa, classify_intent  # noqa: E402

IMG = ImagePayload(data=b"", fmt="png", width=800, height=600, byte_size=0,
                   sha256="", source_kind="file", source_label="page.png")
CLS = ClassificationResult("document_text", 0.5,
                           [{"label": "document_text", "score": 0.5}], "structural")


def _table(rows, pitch=30, char_w=9):
    words = []
    for r, row in enumerate(rows):
        for text, x in row:
            words.append(OcrWord(text=text, confidence=90.0,
                                 bbox=(x, r * pitch, max(10, len(text) * char_w), 20),
                                 line_index=r + 1))
    return OcrResult(True, "tesseract", "eng", "", words=words,
                     word_count=len(words), mean_confidence=90.0)


TABLE = [
    [("Name", 0), ("Age", 300), ("City", 500)],
    [("Alice", 0), ("30", 300), ("NYC", 500)],
    [("Bob", 0), ("25", 300), ("LA", 500)],
]


def test_intent_routes_table_and_chart():
    ocr = _table(TABLE)
    assert classify_intent("What is the age of Bob?", ocr).kind == "table"
    assert classify_intent("What is the max value on the chart?", ocr).kind == "chart"


def test_vqa_answers_a_table_join():
    ans = answer_vqa(IMG, _table(TABLE), CLS, "What is the age of Bob?")
    assert ans is not None and ans.answer == "25", ans


def test_vqa_declines_prose_without_grounding():
    words = [OcrWord("Some prose without any number", 90.0, (0, i * 24, 300, 18), i + 1)
             for i in range(4)]
    ocr = OcrResult(True, "tesseract", "eng", "", words=words, word_count=4)
    assert answer_vqa(IMG, ocr, CLS, "What is the capital of France?") is None
