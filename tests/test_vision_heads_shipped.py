"""Unit gates for the shipped vision heads and their default-path wiring."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organ.visual_core import DEFAULT_VISUAL_LABELS  # noqa: E402
from organ.visual_head import load_probe  # noqa: E402

SHIPPED = REPO_ROOT / "models" / "vision_head"


def test_shipped_classifier_matches_default_labels():
    path = SHIPPED / "classifier_head.npz"
    assert path.is_file(), "models/vision_head/classifier_head.npz is not shipped"
    meta = json.loads(Path(str(path) + ".json").read_text())
    assert meta["labels"] == list(DEFAULT_VISUAL_LABELS)
    assert meta["dim"] == 768
    probe = load_probe(str(path), list(DEFAULT_VISUAL_LABELS))
    assert probe is not None and probe.dim == 768
    assert probe.classes == len(DEFAULT_VISUAL_LABELS)
    probs = probe.predict(np.zeros((2, 768), dtype=np.float32))
    assert probs.shape == (2, len(DEFAULT_VISUAL_LABELS))
    assert np.allclose(probs.sum(1), 1.0, atol=1e-4)


def test_default_vision_head_loads_shipped_probe():
    from organ.visual_organ import _default_vision_head

    with mock.patch.dict(os.environ, {"REBAR_VISION_HEAD": "auto"}, clear=False):
        os.environ.pop("REBAR_VISION_HEAD_PATH", None)
        head = _default_vision_head(list(DEFAULT_VISUAL_LABELS))
    assert head is not None and head.dim == 768
    assert head.classes == len(DEFAULT_VISUAL_LABELS)
    # A request for different labels must not borrow the shipped head.
    assert _default_vision_head(["alpha", "beta"]) is None


def test_default_vision_head_is_disabled_by_env():
    from organ.visual_organ import _default_vision_head

    with mock.patch.dict(os.environ, {"REBAR_VISION_HEAD": "off"}):
        assert _default_vision_head(list(DEFAULT_VISUAL_LABELS)) is None


def test_default_vision_head_loads_cifar100_probe():
    from organ.visual_organ import _default_vision_head

    path = SHIPPED / "cifar100_head.npz"
    assert path.is_file(), "models/vision_head/cifar100_head.npz is not shipped"
    labels = json.loads(Path(str(path) + ".json").read_text())["labels"]
    assert len(labels) == 100
    with mock.patch.dict(os.environ, {"REBAR_VISION_HEAD": "auto"}, clear=False):
        os.environ.pop("REBAR_VISION_HEAD_PATH", None)
        head = _default_vision_head(labels)
    assert head is not None and head.dim == 768 and head.classes == 100
    # The default-label probe is still selected for the default label set.
    with mock.patch.dict(os.environ, {"REBAR_VISION_HEAD": "auto"}, clear=False):
        head = _default_vision_head(list(DEFAULT_VISUAL_LABELS))
    assert head is not None and head.classes == len(DEFAULT_VISUAL_LABELS)


def test_classify_image_uses_cifar100_probe(monkeypatch):
    import io

    from PIL import Image

    from organ.visual_organ import (OcrResult, _default_vision_head,
                                    classify_image, load_image_input)

    labels = json.loads(Path(str(SHIPPED / "cifar100_head.npz") + ".json")
                        .read_text())["labels"]
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (20, 120, 40)).save(buf, format="PNG")
    monkeypatch.setenv("REBAR_VISION_HEAD", "python")
    monkeypatch.delenv("REBAR_VISION_HEAD_PATH", raising=False)
    vec = np.zeros(768, dtype=np.float32)
    vec[0] = 1.0
    monkeypatch.setattr("organ.visual_classify.compute_visual_embedding",
                        lambda image, ocr: (vec.tolist(), "siglip2"))
    head = _default_vision_head(labels)
    assert head is not None and head.classes == 100
    res = classify_image(load_image_input(buf.getvalue()),
                         OcrResult(False, None, "eng", ""),
                         labels=labels, head=head)
    assert res.backend.startswith("vision_head_python:siglip2")
    assert res.top_label in labels


def test_classify_image_uses_default_head(monkeypatch):
    import io

    from PIL import Image

    from organ.visual_organ import (OcrResult, _default_vision_head,
                                    classify_image, load_image_input)

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (30, 60, 200)).save(buf, format="PNG")
    monkeypatch.setenv("REBAR_VISION_HEAD", "python")
    monkeypatch.delenv("REBAR_VISION_HEAD_PATH", raising=False)
    vec = np.zeros(768, dtype=np.float32)
    vec[0] = 1.0

    def fake_embed(image, ocr):
        return vec.tolist(), "siglip2"

    monkeypatch.setattr("organ.visual_classify.compute_visual_embedding", fake_embed)
    head = _default_vision_head(list(DEFAULT_VISUAL_LABELS))
    assert head is not None
    res = classify_image(load_image_input(buf.getvalue()),
                         OcrResult(False, None, "eng", ""), head=head)
    assert res.backend.startswith("vision_head_python:siglip2")
    assert res.top_label in DEFAULT_VISUAL_LABELS


def test_shipped_vqa_head_default_path():
    from organ.visual_vqa_head import default_head_path, load_head

    path = default_head_path()
    assert path is not None and path.endswith(
        os.path.join("models", "vision_head", "vqa_head.pt"))
    meta = json.loads(Path(path + ".json").read_text())
    assert meta["vocab"] and meta["dim"] == 768
    assert meta.get("arch") == "pooled_fusion"
    assert meta.get("max_question_tokens", 32) > 0
    head = load_head(path, meta["dim"], len(meta["vocab"]),
                     meta.get("hidden", 256), meta.get("heads", 4))
    import torch

    logits = head(torch.zeros(1, 3, meta["dim"]),
                  torch.ones(1, 3, dtype=torch.bool),
                  torch.zeros(1, 2, meta["dim"]),
                  torch.ones(1, 2, dtype=torch.bool))
    assert logits.shape == (1, len(meta["vocab"]))


def test_classifier_trainer_roundtrip(tmp_path):
    from training.train_vision_heads import train_classifier

    rng = np.random.default_rng(0)
    classes, dim = 4, 12
    tr_x, tr_y, te_x, te_y = [], [], [], []
    for c in range(classes):
        for i in range(30):
            row = rng.normal(scale=0.2, size=dim)
            row[c] = 2.0
            if i < 20:
                tr_x.append(row)
                tr_y.append(c)
            else:
                te_x.append(row)
                te_y.append(c)
    tr_x = np.asarray(tr_x, dtype=np.float32)
    tr_y = np.asarray(tr_y, dtype=np.uint32)
    te_x = np.asarray(te_x, dtype=np.float32)
    te_y = np.asarray(te_y, dtype=np.uint32)
    feats = tmp_path / "features.npz"
    np.savez(feats, train_x=tr_x, train_y=tr_y, test_x=te_x,
             test_y=te_y, label_names=np.asarray(["a", "b", "c", "d"]))
    out = tmp_path / "head.npz"
    metrics = train_classifier(str(feats), str(out), l2=1e-2, backend="python")
    assert metrics["top1"] >= 0.9
    probe = load_probe(str(out), ["a", "b", "c", "d"])
    assert probe is not None and probe.dim == dim
    assert probe.predict(te_x).argmax(1).tolist() == te_y.tolist()


def test_vqa_trainer_roundtrip(tmp_path):
    from organ.visual_vqa_head import load_head
    from training.train_vision_heads import train_vqa

    rng = np.random.default_rng(1)
    n, qn, pn, dim, classes = 12, 3, 4, 8, 3
    q = rng.normal(size=(n, qn, dim)).astype(np.float32)
    img = rng.normal(size=(n, pn, dim)).astype(np.float32)
    y = np.asarray([i % classes for i in range(n)], dtype=np.int64)
    np.savez(tmp_path / "train.npz", question=q, image=img,
             question_mask=np.ones((n, qn), dtype=np.int64), answer=y)
    np.savez(tmp_path / "val.npz", question=q, image=img,
             question_mask=np.ones((n, qn), dtype=np.int64))
    vocab = ["zero", "one", "two"]
    (tmp_path / "vocab.json").write_text(json.dumps({"vocab": vocab}))
    (tmp_path / "val_gold.json").write_text(json.dumps(
        {"answers": [[vocab[i % classes]] for i in range(n)]}))
    out = tmp_path / "vqa_head.pt"
    metrics = train_vqa(str(tmp_path), str(out), epochs=2, batch=4,
                        hidden=16, heads=2, device="cpu")
    assert (tmp_path / "vqa_head.pt").is_file()
    assert out.with_suffix(".pt.json").is_file()
    assert "vqa_accuracy" in metrics
    meta = json.loads(Path(str(out) + ".json").read_text())
    assert meta["vocab"] == vocab
    head = load_head(str(out), dim, len(vocab), 16, 2)
    import torch

    logits = head(torch.tensor(q[:2]), torch.ones(2, qn, dtype=torch.bool),
                  torch.tensor(img[:2]), torch.ones(2, pn, dtype=torch.bool))
    assert logits.shape == (2, classes)
