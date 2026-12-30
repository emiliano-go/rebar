"""Unit tests for cross-source counting/synthesis, symbolic aggregation,
and deterministic conversational realization in `organ.non_generative_pipeline`.
"""
from __future__ import annotations

import unittest
from typing import Sequence

from organ.non_generative_pipeline import (
    CopyGroundingVerifier,
    EvidenceSpan,
    ExtractiveSentenceSpanExtractor,
    LexicalReranker,
    NonGenerativePipeline,
    aggregate_over_spans,
    realize_conversational_answer,
    synthesize_count_or_list,
)
from tool_system.api_cq import run_cq_ask


class _CodeBackend:
    """The model's ask methods, served by the code-only pipeline components."""

    def __init__(self):
        self._rank = LexicalReranker()
        self._extract = ExtractiveSentenceSpanExtractor()
        self._verify = CopyGroundingVerifier()

    def rerank(self, query, spans, top_k=5):
        return self._rank.rerank(query, spans, top_k=top_k)

    def extract_candidates(self, query, ranked):
        return self._extract.extract_candidates(query, ranked)

    def extract(self, query, ranked):
        return self._extract.extract(query, ranked)

    def verify(self, query, candidate, ranked):
        return self._verify.verify(query, candidate, ranked)


class _ListRetriever:
    def __init__(self, spans: Sequence[EvidenceSpan]):
        self._spans = list(spans)

    def retrieve(self, query: str, limit: int = 20) -> Sequence[EvidenceSpan]:
        del query
        return self._spans[:limit]


class TestSynthesisAndAggregation(unittest.TestCase):
    def test_1_count_termination_clauses_across_sections(self):
        spans = [
            EvidenceSpan(
                span_id="sec4_c1",
                source="contract.md#section-4",
                text="Section 4.1 Termination for Convenience: Either party may terminate this agreement with 30 days written notice.",
                retrieval_score=0.9,
            ),
            EvidenceSpan(
                span_id="sec4_c2",
                source="contract.md#section-4",
                text="Section 4.2 Termination for Cause: A party may terminate immediately upon material breach.",
                retrieval_score=0.88,
            ),
            EvidenceSpan(
                span_id="sec8_c1",
                source="contract.md#section-8",
                text="Section 8.3 Insolvency Termination Clause: This contract terminates automatically upon bankruptcy filing.",
                retrieval_score=0.85,
            ),
            EvidenceSpan(
                span_id="sec2_pay",
                source="contract.md#section-2",
                text="Section 2.1 Payment Terms: Invoices are due within 30 days of receipt.",
                retrieval_score=0.5,
            ),
        ]
        query = "How many termination clauses are in the contract?"
        res = synthesize_count_or_list(query, spans)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertTrue(res.answered)
        self.assertEqual(res.verdict.label, "entails")
        self.assertEqual(res.verdict.metadata.get("mode"), "cross_source_count")
        self.assertEqual(res.verdict.metadata.get("count"), 3)
        self.assertEqual(
            res.verdict.metadata.get("matched_span_ids"),
            ["sec4_c1", "sec4_c2", "sec8_c1"],
        )
        self.assertEqual(len(res.citations), 3)
        self.assertIn("3", res.answer or "")
        self.assertIn("sec4_c1", res.answer or "")
        self.assertIn("sec4_c2", res.answer or "")
        self.assertIn("sec8_c1", res.answer or "")

        # Also verify end-to-end through NonGenerativePipeline & run_cq_ask
        status, payload = run_cq_ask(
            {
                "query": query,
                "spans": [
                    {"span_id": s.span_id, "source": s.source, "text": s.text}
                    for s in spans
                ],
            },
            backend=_CodeBackend(),
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["answered"])
        self.assertEqual(payload["synthesis"]["count"], 3)
        self.assertEqual(len(payload["citations"]), 3)

    def test_2_highest_q3_revenue_ignores_q2_distractor(self):
        spans = [
            EvidenceSpan(
                span_id="rev_acme",
                source="q3_report.md",
                text="Acme reported Q3 revenue of $1.2M.",
                retrieval_score=0.9,
            ),
            EvidenceSpan(
                span_id="rev_globex",
                source="q3_report.md",
                text="Globex reported Q3 revenue of $2.8M.",
                retrieval_score=0.92,
            ),
            EvidenceSpan(
                span_id="rev_initech",
                source="q3_report.md",
                text="Initech reported Q3 revenue of $1.9M.",
                retrieval_score=0.89,
            ),
            EvidenceSpan(
                span_id="rev_zeta_q2",
                source="q2_report.md",
                text="Zeta reported Q2 revenue of $5.0M.",
                retrieval_score=0.95,
            ),
        ]
        query = "Which vendor had the highest Q3 revenue?"
        res = aggregate_over_spans(query, spans)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertTrue(res.answered)
        self.assertEqual(res.verdict.label, "entails")
        self.assertEqual(res.verdict.metadata.get("mode"), "symbolic_aggregation")
        self.assertEqual(res.verdict.metadata.get("op"), "max")
        self.assertAlmostEqual(res.verdict.metadata.get("value"), 2_800_000.0)
        self.assertIn("Globex", res.answer or "")
        self.assertIn("$2.8M", res.answer or "")
        self.assertNotIn("Zeta", res.answer or "")
        self.assertEqual(len(res.citations), 3)
        cited_ids = {sp.span_id for sp in res.citations}
        self.assertEqual(cited_ids, {"rev_acme", "rev_globex", "rev_initech"})

    def test_3_total_q3_revenue_sum_exact(self):
        spans = [
            EvidenceSpan(
                span_id="rev_acme",
                source="q3_report.md",
                text="Acme reported Q3 revenue of $1.2M.",
            ),
            EvidenceSpan(
                span_id="rev_globex",
                source="q3_report.md",
                text="Globex reported Q3 revenue of $2.8M.",
            ),
            EvidenceSpan(
                span_id="rev_initech",
                source="q3_report.md",
                text="Initech reported Q3 revenue of $1.9M.",
            ),
            EvidenceSpan(
                span_id="rev_zeta_q2",
                source="q2_report.md",
                text="Zeta reported Q2 revenue of $5.0M.",
            ),
        ]
        query = "What is the total Q3 revenue across all vendors?"
        status, payload = run_cq_ask(
            {
                "query": query,
                "spans": [
                    {"span_id": s.span_id, "source": s.source, "text": s.text}
                    for s in spans
                ],
            },
            backend=_CodeBackend(),
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["answered"])
        self.assertEqual(payload["aggregation"]["op"], "sum")
        self.assertAlmostEqual(payload["aggregation"]["value"], 5_900_000.0)
        self.assertIn("$5.9M", payload["answer"])
        self.assertEqual(len(payload["citations"]), 3)

    def test_4_yes_no_negated_evidence_realizes_grounded_no(self):
        spans = [
            EvidenceSpan(
                span_id="inv_402",
                source="invoices.csv",
                text="Invoice #402 for $185.00 was cancelled and NOT paid.",
                retrieval_score=0.95,
            ),
        ]
        query = "Did I pay Invoice #402?"
        pipe = NonGenerativePipeline(retriever=_ListRetriever(spans))
        res = pipe.run(query)
        # Strict pipeline still marks negated_evidence abstain for backward compatibility
        self.assertFalse(res.answered)
        self.assertEqual(res.abstain_reason, "negated_evidence")
        self.assertEqual(len(res.citations), 1)
        self.assertEqual(res.citations[0].span_id, "inv_402")
        # Conversational realizer turns it into a grounded "No — ..." answer
        self.assertIsNotNone(res.formatted_answer)
        assert res.formatted_answer is not None
        self.assertTrue(res.formatted_answer.startswith("No — "))
        self.assertIn("Invoice #402 for $185.00 was cancelled and NOT paid", res.formatted_answer)

        # Direct call to realize_conversational_answer matches
        self.assertEqual(realize_conversational_answer(query, res), res.formatted_answer)

        # API surface exposes formatted_answer while preserving abstain_reason
        status, payload = run_cq_ask(
            {
                "query": query,
                "spans": [{"span_id": "inv_402", "source": "invoices.csv", "text": spans[0].text}],
            },
            backend=_CodeBackend(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["abstain_reason"], "negated_evidence")
        self.assertTrue((payload["formatted_answer"] or "").startswith("No — "))

    def test_5_multi_source_mmr_summary_non_redundant_bullets(self):
        spans = [
            EvidenceSpan(
                span_id="doc1",
                source="arch.md",
                text="Rebar uses a 4-stage non-generative pipeline for zero-hallucination QA. Every answer is grounded in cited spans.",
                retrieval_score=0.95,
            ),
            EvidenceSpan(
                span_id="doc2",
                source="arch_copy.md",
                text="Rebar uses a 4-stage non-generative pipeline for zero-hallucination QA. The Rust CQ core runs without PyTorch.",
                retrieval_score=0.90,
            ),
            EvidenceSpan(
                span_id="doc3",
                source="security.md",
                text="Negation polarity and temporal supersession are enforced deterministically.",
                retrieval_score=0.85,
            ),
            EvidenceSpan(
                span_id="doc4",
                source="vision.md",
                text="Visual organ extracts OCR text from local screenshots with honest abstention on blank images.",
                retrieval_score=0.80,
            ),
        ]
        query = "Summarize the Rebar architecture across all documents."
        res = synthesize_count_or_list(query, spans)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertTrue(res.answered)
        self.assertEqual(res.verdict.label, "entails")
        self.assertEqual(res.verdict.metadata.get("mode"), "cross_source_summary")
        bullets = [line for line in (res.answer or "").splitlines() if line.startswith("- ")]
        self.assertGreaterEqual(len(bullets), 3)
        # Duplicate sentence from doc1 & doc2 should only appear once
        dup_hits = sum(1 for b in bullets if "4-stage non-generative pipeline" in b)
        self.assertEqual(dup_hits, 1)
        # Multiple distinct sources cited
        self.assertGreaterEqual(len(res.citations), 3)


if __name__ == "__main__":
    unittest.main()
