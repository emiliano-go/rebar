"""Unit gates for the relational table organ."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organ.visual_core import OcrResult, OcrWord  # noqa: E402
from organ.visual_relational import answer_relational  # noqa: E402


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


def test_join_row_and_column():
    ans = answer_relational(_table(TABLE), "What is the age of Bob?")
    assert ans is not None and ans.answer == "25", ans


def test_argmax_returns_the_row():
    ans = answer_relational(_table(TABLE), "Who has the highest age?")
    assert ans is not None and ans.answer == "Alice", ans


def test_prose_page_has_no_relational_answer():
    words = [OcrWord("The quick brown fox jumps over the lazy dog", 90.0,
                     (0, i * 24, 300, 18), i + 1) for i in range(4)]
    ocr = OcrResult(True, "tesseract", "eng", "", words=words, word_count=4)
    assert answer_relational(ocr, "What is the capital of France?") is None
