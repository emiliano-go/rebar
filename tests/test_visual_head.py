"""Parity and behaviour tests for the Rust/Python vision heads."""
from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np

from organ.visual_head import (
    CCAlignment,
    CrossAttentionHead,
    VisionProbe,
    backend_status,
    concept_scores,
    resolve_backend,
    retrieval_metrics,
    similarity,
)


def _has_rust() -> bool:
    try:
        return bool(backend_status()["rust_lib"])
    except Exception:
        return False


HAS_RUST = _has_rust()
needs_rust = unittest.skipUnless(HAS_RUST, "librebar_organ.so is not built")


def _blobs(n_per: int = 20, classes: int = 4, dim: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    x, y = [], []
    for c in range(classes):
        for _ in range(n_per):
            row = rng.normal(scale=0.3, size=dim).astype(np.float32)
            row[c % dim] += 2.0
            x.append(row)
            y.append(c)
    return np.stack(x), np.asarray(y, dtype=np.uint32)


def _xattn_data(n: int = 40, t: int = 5, dk: int = 10, classes: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    tokens = rng.normal(scale=0.1, size=(n, t, dk)).astype(np.float32)
    labels = (np.arange(n) % classes).astype(np.uint32)
    for i in range(n):
        slot = i % t
        tokens[i, slot, 0] = 2.0
        tokens[i, slot, 1 + labels[i]] = 2.0
    q = np.zeros((n, dk), dtype=np.float32)
    counts = np.full(n, t, dtype=np.uint32)
    return q, tokens, counts, labels


class BackendTests(unittest.TestCase):
    def test_explicit_backends(self):
        self.assertEqual(resolve_backend("python"), "python")
        self.assertEqual(resolve_backend("off"), "off")
        if HAS_RUST:
            self.assertEqual(resolve_backend("rust"), "rust")

    def test_env_flag_selects_python(self):
        with mock.patch.dict(os.environ, {"REBAR_VISION_HEAD": "python"}):
            self.assertEqual(resolve_backend(), "python")

    def test_rust_request_without_library_is_an_error(self):
        with mock.patch.dict(os.environ, {"REBAR_VISION_HEAD": "rust"}), \
                mock.patch("organ.visual_head._load_lib", return_value=None):
            with self.assertRaises(RuntimeError):
                resolve_backend()


class ProbeTests(unittest.TestCase):
    def test_python_linear_learns(self):
        x, y = _blobs()
        probe = VisionProbe(x.shape[1], 4, "linear", backend="python").fit(x, y)
        pred = probe.predict(x).argmax(1)
        self.assertGreaterEqual(float((pred == y).mean()), 0.95)

    def test_python_mlp_learns(self):
        x, y = _blobs(classes=3, dim=4)
        probe = VisionProbe(4, 3, "mlp", hidden=12, epochs=80, lr=0.02,
                            backend="python").fit(x, y)
        pred = probe.predict(x).argmax(1)
        self.assertGreaterEqual(float((pred == y).mean()), 0.9)

    @needs_rust
    def test_linear_rust_export_runs_in_python(self):
        x, y = _blobs()
        rust = VisionProbe(x.shape[1], 4, "linear", backend="rust").fit(x, y)
        py = VisionProbe(x.shape[1], 4, "linear", backend="python").load(rust.export())
        np.testing.assert_allclose(rust.predict(x), py.predict(x), atol=1e-5)

    @needs_rust
    def test_mlp_python_export_runs_in_rust(self):
        x, y = _blobs(classes=3, dim=4)
        py = VisionProbe(4, 3, "mlp", hidden=10, epochs=30, backend="python").fit(x, y)
        rust = VisionProbe(4, 3, "mlp", hidden=10, epochs=30, backend="rust").load(py.export())
        np.testing.assert_allclose(rust.predict(x), py.predict(x), atol=1e-5)


class CrossAttentionTests(unittest.TestCase):
    @needs_rust
    def test_rust_export_runs_in_python(self):
        q, tok, counts, labels = _xattn_data()
        rust = CrossAttentionHead(q.shape[1], tok.shape[2], 4, d=8, epochs=3,
                                  backend="rust").fit(q, tok, counts, labels, tok.shape[1])
        py = CrossAttentionHead(q.shape[1], tok.shape[2], 4, d=8, epochs=3,
                                backend="python").load(rust.export())
        np.testing.assert_allclose(rust.predict(q, tok, counts, tok.shape[1]),
                                   py.predict(q, tok, counts, tok.shape[1]), atol=1e-5)

    @needs_rust
    def test_python_export_runs_in_rust(self):
        q, tok, counts, labels = _xattn_data()
        py = CrossAttentionHead(q.shape[1], tok.shape[2], 4, d=8, epochs=3,
                                backend="python").fit(q, tok, counts, labels, tok.shape[1])
        rust = CrossAttentionHead(q.shape[1], tok.shape[2], 4, d=8, epochs=3,
                                  backend="rust").load(py.export())
        np.testing.assert_allclose(rust.predict(q, tok, counts, tok.shape[1]),
                                   py.predict(q, tok, counts, tok.shape[1]), atol=1e-5)

    @needs_rust
    def test_rust_head_learns_token_lookup(self):
        q, tok, counts, labels = _xattn_data(n=120, t=6, dk=12)
        head = CrossAttentionHead(q.shape[1], tok.shape[2], 4, d=16, epochs=40,
                                  lr=0.02, backend="rust")
        head.fit(q, tok, counts, labels, tok.shape[1])
        pred = head.predict(q, tok, counts, tok.shape[1]).argmax(1)
        self.assertGreaterEqual(float((pred == labels).mean()), 0.9)


class AlignmentTests(unittest.TestCase):
    def test_similarity_is_cosine(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=(5, 7)), rng.normal(size=(4, 7))
        an = a / np.linalg.norm(a, axis=1, keepdims=True)
        bn = b / np.linalg.norm(b, axis=1, keepdims=True)
        np.testing.assert_allclose(similarity(a, b), an @ bn.T, atol=1e-5)

    def test_concept_scores_rank_matching_concept(self):
        concepts = np.eye(3, dtype=np.float32)
        scores = concept_scores(np.asarray([[0.1, 0.9, 0.0]], dtype=np.float32), concepts)
        self.assertEqual(int(scores[0].argmax()), 1)

    def test_retrieval_metrics_perfect_and_shifted(self):
        perfect = np.eye(4, dtype=np.float32)
        m = retrieval_metrics(perfect, [0, 1, 2, 3])
        self.assertEqual(m["r@1"], 1.0)
        self.assertEqual(m["map"], 1.0)
        shifted = np.roll(perfect, 1, axis=1)
        m = retrieval_metrics(shifted, [0, 1, 2, 3])
        self.assertEqual(m["r@1"], 0.0)
        self.assertEqual(m["r@5"], 1.0)

    @needs_rust
    def test_cca_rust_matches_python(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(80, 6)).astype(np.float32)
        y = rng.normal(size=(80, 4)).astype(np.float32)
        rust = CCAlignment(6, 4, shrinkage=1e-2, backend="rust").fit(x, y)
        py = CCAlignment(6, 4, shrinkage=1e-2, backend="python").fit(x, y)
        np.testing.assert_allclose(rust.transform_image(x), py.transform_image(x), atol=1e-5)
        np.testing.assert_allclose(rust.transform_text(y), py.transform_text(y), atol=1e-6)

    def test_cca_aligns_shared_latent(self):
        rng = np.random.default_rng(7)
        n, k = 120, 3
        a = rng.normal(size=(k, 8)).astype(np.float32)
        b = rng.normal(size=(k, 5)).astype(np.float32)
        z = rng.normal(size=(n, k)).astype(np.float32)
        x = z @ a + rng.normal(scale=0.05, size=(n, 8)).astype(np.float32)
        y = z @ b + rng.normal(scale=0.05, size=(n, 5)).astype(np.float32)
        align = CCAlignment(8, 5, shrinkage=1e-2, backend="python").fit(x, y)
        scores = align.score(x, y)
        self.assertGreaterEqual(float((scores.argmax(1) == np.arange(n)).mean()), 0.8)


class OrganIntegrationTests(unittest.TestCase):
    def _png(self) -> bytes:
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (16, 16), (200, 30, 30)).save(buf, format="PNG")
        return buf.getvalue()

    def test_classify_image_uses_head_when_flag_on(self):
        from organ.visual_organ import OcrResult, classify_image, load_image_input

        rng = np.random.default_rng(3)
        x = rng.normal(size=(40, 64)).astype(np.float32)
        y = np.arange(40) % 4
        head = VisionProbe(64, 4, "linear", backend="python").fit(x, y.astype(np.uint32))
        labels = ["alpha", "beta", "gamma", "delta"]
        with mock.patch.dict(os.environ, {"REBAR_VISION_HEAD": "python"}), \
                mock.patch("organ.visual_classify.compute_visual_embedding",
                           return_value=([0.0] * 64, "structural_64d")):
            res = classify_image(load_image_input(self._png()),
                                 OcrResult(False, None, "eng", ""),
                                 labels=labels, head=head)
        self.assertTrue(res.backend.startswith("vision_head_python"))
        self.assertIn(res.top_label, labels)

    def test_classify_image_ignores_head_when_flag_off(self):
        from organ.visual_organ import OcrResult, classify_image, load_image_input

        head = VisionProbe(64, 4, "linear", backend="python")
        labels = ["alpha", "beta", "gamma", "delta"]
        with mock.patch.dict(os.environ, {"REBAR_VISION_HEAD": "off"}):
            res = classify_image(load_image_input(self._png()),
                                 OcrResult(False, None, "eng", ""),
                                 labels=labels, head=head)
        self.assertFalse(res.backend.startswith("vision_head"))


if __name__ == "__main__":
    unittest.main()
