"""Unit gates for the frozen-embedding probes and the VQA head shape."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organ.visual_probe import LinearProbe, MlpProbe  # noqa: E402


def _blobs(n=60, d=8, shift=2.0):
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.3, size=(n, d))
    b = rng.normal(shift, 0.3, size=(n, d))
    x = np.vstack([a, b])
    y = ["apple"] * n + ["truck"] * n
    return x, y


def test_linear_probe_separates_embeddings():
    x, y = _blobs()
    probe = LinearProbe(ridge=1e-2).fit(x[:80], y[:80])
    assert probe.score(x[80:], y[80:]) > 0.95


def test_mlp_probe_separates_embeddings():
    x, y = _blobs()
    probe = MlpProbe(hidden=32, epochs=80).fit(x[:80], y[:80])
    assert probe.score(x[80:], y[80:]) > 0.9


def test_cross_attention_vqa_head_shape():
    import torch
    from organ.visual_vqa_head import build_vqa_head

    head = build_vqa_head(dim=16, n_answers=7, hidden=32, heads=4)
    q = torch.randn(3, 5, 16)
    qm = torch.ones(3, 5, dtype=torch.bool)
    img = torch.randn(3, 9, 16)
    im = torch.ones(3, 9, dtype=torch.bool)
    out = head(q, qm, img, im)
    assert out.shape == (3, 7)
