"""Unit gates for the general-vision runner's pure helpers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH = REPO_ROOT / "bench" / "multibench"
for p in (str(REPO_ROOT), str(BENCH)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_general_vision import _object_from_presence_question, _retrieval  # noqa: E402


def test_presence_object_is_read_from_the_question():
    assert _object_from_presence_question("Is there a snowboard in the image?") == "snowboard"
    assert _object_from_presence_question("Is there an apple in the image?") == "apple"


def test_retrieval_recall_at_one_with_orthogonal_embeddings():
    img = np.eye(3, dtype=np.float32)
    txt = np.eye(3, dtype=np.float32)
    labels = ["apple", "truck", "mountain"]
    out = _retrieval(img, txt, labels, k=3)
    assert out["recall@1"] == 1.0
    assert out["recall@3"] == 1.0
