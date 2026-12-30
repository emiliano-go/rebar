"""Parity tests for the runtime optimization branch.

Caches and batched heads must return the same values as the uncached, one-at-a-time
paths. The Rust unit test `head_batches_match_single_exactly` covers the native CQ
batch returns; these tests cover the Python cache and dispatch layers.
"""
from __future__ import annotations

import unittest

import numpy as np

from core_py import schema_surface as S
from model.rust_encoder import MODELS, Ranker, Reader
from organ.cq_core_backend import load_default_cq_backend
from organ.non_generative_pipeline import EvidenceSpan


class SchemaCacheParityTest(unittest.TestCase):
    def test_token_cache_matches_uncached(self):
        samples = [
            "search the cities",
            "getWeather forecast for Paris",
            "accelerates acceleration",
            "搜索新闻",
            "how many sailors are on the crew?",
        ]
        for text in samples:
            cached = S._canonical_tokens(text, True, True)
            uncached = list(S._canonical_tokens_cached.__wrapped__(
                text, True, True, None))
            self.assertEqual(cached, uncached, text)

    def test_helper_caches_match_uncached(self):
        for word in ("cities", "accelerates", "搜索", "café"):
            self.assertEqual(S._fold_word(word), S._fold_word.__wrapped__(word))
            self.assertEqual(S._stem(word), S._stem.__wrapped__(word))
            self.assertEqual(tuple(S._stems(word)), tuple(S._stems.__wrapped__(word)))


class EncoderCacheAndHeadParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (MODELS / "ranker").is_dir():
            raise unittest.SkipTest("no ranker export")

    def test_ranker_cached_matches_fresh_and_batched_head_matches_per_text(self):
        q = "what is the budget?"
        texts = ["The budget is thirty two kilobytes.",
                 "The limit is one megabyte.",
                 "The crew is thirty sailors."]
        first = Ranker(MODELS / "ranker")
        scores = first(q, texts)
        # cached repeat is bit-identical and a fresh instance agrees
        self.assertEqual(first(q, texts), scores)
        fresh = Ranker(MODELS / "ranker")
        self.assertEqual(fresh(q, texts), scores)
        # batched head path equals one pooled+classifier pass per text
        states = fresh.states([fresh.tokenizer.encode(q, t) for t in texts])
        manual = [
            float(fresh.layer("classifier", np.tanh(fresh.layer("pooler", s[0])))[0])
            for s in states
        ]
        for got, want in zip(scores, manual):
            self.assertAlmostEqual(got, want, places=5)
        # returned lists cannot corrupt the cache
        scores.append(99.0)
        self.assertNotIn(99.0, first(q, texts))

    def test_reader_batched_answers_match_single_context_calls(self):
        if not (MODELS / "reader").is_dir():
            self.skipTest("no reader export")
        q = "what is the crew?"
        contexts = ["The Meridian Star carries a crew of thirty sailors.",
                    "The ship was built in 1998."]
        reader = Reader(MODELS / "reader")
        batched = reader.answer(q, contexts)
        singles = [reader.answer(q, [c])[0] for c in contexts]
        for got, want in zip(batched, singles):
            if want is None:
                self.assertIsNone(got)
                continue
            self.assertIsNotNone(got)
            self.assertEqual((got.text, got.start, got.end),
                             (want.text, want.start, want.end))
            self.assertAlmostEqual(got.margin, want.margin, places=5)

    def test_run_cache_returns_copies(self):
        if not (MODELS / "ranker").is_dir():
            self.skipTest("no ranker export")
        r = Ranker(MODELS / "ranker")
        enc = [r.tokenizer.encode("question", "context")]
        first = r.states(enc)[0]
        original = float(first[0, 0])
        mutated = r.states(enc)[0]
        mutated[0, 0] = 1234.0
        again = r.states(enc)[0]
        self.assertEqual(float(again[0, 0]), original)


class CqBatchParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = load_default_cq_backend()

    def test_batched_rerank_and_span_matches_single_calls(self):
        backend = self.backend
        if backend is None:
            self.skipTest("no CQ backend")
        if not (backend._has_batch_fused and backend._has_fused_rerank_span):
            self.skipTest("native batch CQ API unavailable")
        query = "how many sailors are on the crew?"
        spans = [
            EvidenceSpan("s1", "doc", "The Meridian Star carries a crew of thirty sailors."),
            EvidenceSpan("s2", "doc", "The ship was built in 1998."),
            EvidenceSpan("s3", "doc", "It transports medical supplies between ports."),
        ]
        backend._score_cache.clear()
        backend._span_cache.clear()
        batch_scores = backend._score_spans(query, spans)
        batch_cands = [backend._span_cache.get((query, sp.span_id, sp.text))
                       for sp in spans]
        # a second call is served from the score cache and is identical
        self.assertEqual(backend._score_spans(query, spans), batch_scores)

        backend._score_cache.clear()
        backend._span_cache.clear()
        single_scores = [backend._score_and_cache_span(query, sp) for sp in spans]
        single_cands = [backend._span_cache.get((query, sp.span_id, sp.text))
                        for sp in spans]
        for got, want in zip(batch_scores, single_scores):
            self.assertAlmostEqual(got, want, places=6)
        for got, want in zip(batch_cands, single_cands):
            if want is None:
                self.assertIsNone(got)
                continue
            self.assertIsNotNone(got)
            self.assertEqual((got.text, got.char_start, got.char_end),
                             (want.text, want.char_start, want.char_end))
            self.assertAlmostEqual(got.answerable_prob, want.answerable_prob, places=6)


if __name__ == "__main__":
    unittest.main()
