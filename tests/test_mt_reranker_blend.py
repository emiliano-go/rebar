"""Tests for the E5 + cross-encoder reranker score blend."""
from __future__ import annotations

import unittest

from organ.mt_reranker import blend_e5_rerank


class RerankerBlendTest(unittest.TestCase):
    def test_zero_weight_preserves_e5(self):
        e5 = {"a": 0.9, "b": 0.8, "c": 0.7}
        rr = {"a": 0.0, "b": 0.0, "c": 10.0}
        self.assertEqual(blend_e5_rerank(e5, rr, 0.0), e5)

    def test_reranker_signal_can_change_rank(self):
        e5 = {"a": 0.9, "b": 0.8, "c": 0.7}
        rr = {"a": 0.0, "b": 0.0, "c": 10.0}
        out = blend_e5_rerank(e5, rr, 5.0)
        self.assertEqual(max(out, key=out.get), "c")


if __name__ == "__main__":
    unittest.main()
