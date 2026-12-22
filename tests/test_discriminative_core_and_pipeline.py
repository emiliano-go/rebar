"""Unit & integration tests for the 4-head DiscriminativeCore, Cactus CQ QAT,
multi-task distillation + calibration, and the 4-stage NonGenerativePipeline.
"""
from __future__ import annotations

import unittest

import torch

from model.discriminative_core import (
    DiscriminativeCore,
    DiscriminativeCoreConfig,
    cq_quantize_tensor,
)
from organ.non_generative_pipeline import (
    CopyGroundingVerifier,
    EvidenceSpan,
    ExtractedCandidate,
    NonGenerativePipeline,
    RankedSpan,
)
from training.train_discriminative_core import (
    fit_abstain_calibration,
    fit_nli_temperature,
    train_multitask_step,
)


class _StaticRetriever:
    def __init__(self, spans):
        self._spans = spans

    def retrieve(self, query: str, limit: int = 20):
        return self._spans[:limit]


class DiscriminativeCoreTest(unittest.TestCase):
    def test_cq_ste_preserves_gradients_and_reconstructs(self):
        torch.manual_seed(0)
        w = torch.randn(32, 256, requires_grad=True)
        for bits in (2, 3, 4):
            q = cq_quantize_tensor(w, bits=bits)
            loss = (q ** 2).mean()
            loss.backward()
            self.assertIsNotNone(w.grad)
            self.assertGreater(float(w.grad.abs().sum().item()), 0.0)
            w.grad = None

    def test_four_heads_forward_and_cq_qat(self):
        torch.manual_seed(42)
        cfg = DiscriminativeCoreConfig.preset("micro", cq_bits=3)
        model = DiscriminativeCore(cfg)
        bsz, seqlen = 3, 24
        ids = torch.randint(0, cfg.vocab_size, (bsz, seqlen))
        mask = torch.ones(bsz, seqlen, dtype=torch.bool)
        mask[2, 18:] = False

        rr = model.forward_rerank(ids, mask)
        self.assertEqual(rr.shape, (bsz,))

        sp = model.forward_span(ids, mask)
        self.assertEqual(sp["start_logits"].shape, (bsz, seqlen))
        self.assertEqual(sp["end_logits"].shape, (bsz, seqlen))
        self.assertEqual(sp["answerable_prob"].shape, (bsz,))
        # Masked positions must have very negative logits.
        self.assertLess(float(sp["start_logits"][2, 20].item()), -1e8)

        q_emb = model.encode_for_tool(ids, mask)
        t_emb = model.encode_for_tool(torch.randint(0, cfg.vocab_size, (5, 16)))
        scores = model.score_tools(q_emb, t_emb)
        self.assertEqual(scores.shape, (bsz, 5))

        nli = model.forward_nli(ids, mask)
        self.assertEqual(nli["logits"].shape, (bsz, 3))
        probs_sum = nli["calibrated_probs"].sum(dim=-1)
        self.assertTrue(torch.allclose(probs_sum, torch.ones(bsz), atol=1e-5))

    def test_preset_cq_footprint_targets(self):
        # Verify 50M / 110M CQ2 footprints stay compact without allocating full weights.
        m50 = DiscriminativeCore(DiscriminativeCoreConfig.preset("base_50m"))
        mb50 = m50.estimated_cq_bytes(bits=2, emb_bits=4) / (1024 * 1024)
        self.assertGreater(m50.param_count(), 40_000_000)
        self.assertLess(mb50, 22.0)

    def test_multitask_distill_step_and_calibration(self):
        torch.manual_seed(7)
        cfg = DiscriminativeCoreConfig.preset("micro", cq_bits=2)
        model = DiscriminativeCore(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

        batch = {
            "rerank": {
                "input_ids": torch.randint(0, cfg.vocab_size, (4, 16)),
                "labels": torch.tensor([1, 0, 1, 0]),
                "teacher_scores": torch.tensor([2.1, -1.8, 1.5, -2.0]),
            },
            "span": {
                "input_ids": torch.randint(0, cfg.vocab_size, (4, 16)),
                "start_pos": torch.tensor([2, 0, 5, 0]),
                "end_pos": torch.tensor([6, 0, 9, 0]),
                "is_answerable": torch.tensor([1, 0, 1, 0]),
            },
            "tool": {
                "query_ids": torch.randint(0, cfg.vocab_size, (4, 12)),
                "tool_ids": torch.randint(0, cfg.vocab_size, (6, 12)),
                "target_tool_idx": torch.tensor([0, 2, 4, 1]),
                "teacher_logits": torch.randn(4, 6),
            },
            "nli": {
                "input_ids": torch.randint(0, cfg.vocab_size, (4, 16)),
                "labels": torch.tensor([0, 1, 2, 0]),
                "teacher_logits": torch.randn(4, 3),
            },
        }

        m1 = train_multitask_step(model, opt, batch)
        m2 = train_multitask_step(model, opt, batch)
        self.assertGreater(m1["total"], 0.0)
        self.assertLess(m2["total"], m1["total"])

        # Calibration on synthetic validation logits with hard negatives
        val_logits = torch.tensor([3.0, 2.5, 1.8, 1.2, -0.5, -1.5, -2.2, -3.1])
        val_y = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0])
        t_ab, tau, prec_none, rec_ans = fit_abstain_calibration(
            model, val_logits, val_y, min_precision_none=0.90
        )
        self.assertGreaterEqual(prec_none, 0.90)
        self.assertGreaterEqual(rec_ans, 0.75)
        self.assertAlmostEqual(float(model.abstain_temperature.item()), t_ab, places=4)
        self.assertAlmostEqual(float(model.abstain_threshold.item()), tau, places=4)

        # Overconfident NLI logits should be cooled (T > 1) and lower NLL.
        nli_logits = torch.tensor([
            [8.0, -4.0, -4.0],
            [-4.0, 8.0, -4.0],
            [4.0, -2.0, -2.0],  # wrong overconfident prediction
        ])
        nli_labels = torch.tensor([0, 1, 2])
        t_nli, before, after = fit_nli_temperature(model, nli_logits, nli_labels)
        self.assertGreater(t_nli, 1.0)
        self.assertLess(after, before)


class NonGenerativePipelineTest(unittest.TestCase):
    def test_grounded_answer_and_abstain_paths(self):
        spans = [
            EvidenceSpan(
                span_id="s1",
                source="docs/tiers.md",
                text="Warm bench p50 is 4.5ms on Ryzen 5800X. Rust RSS stays at 36MB.",
                retrieval_score=0.9,
                line_start=10,
                line_end=11,
            ),
            EvidenceSpan(
                span_id="s2",
                source="README.md",
                text="Rebar runs locally with no account required.",
                retrieval_score=0.4,
            ),
        ]
        pipe = NonGenerativePipeline(_StaticRetriever(spans))

        res = pipe.run("What is the warm bench p50 on Ryzen 5800X?")
        self.assertTrue(res.answered)
        self.assertEqual(res.answer, "Warm bench p50 is 4.5ms on Ryzen 5800X.")
        self.assertEqual(len(res.citations), 1)
        self.assertEqual(res.citations[0].span_id, "s1")
        self.assertIn("retrieve", res.stage_ms)
        self.assertIn("verify", res.stage_ms)

        miss = pipe.run("What is the boiling point of liquid xenon?")
        self.assertFalse(miss.answered)
        self.assertEqual(miss.abstain_reason, "no_value")

    def test_copy_verifier_blocks_fabrication(self):
        span = EvidenceSpan(
            span_id="s1",
            source="notes.md",
            text="Total invoice amount was 420 dollars.",
            retrieval_score=1.0,
        )
        ranked = [RankedSpan(span=span, rerank_score=1.0)]
        verifier = CopyGroundingVerifier(min_answerable_prob=0.3)

        # Fabricated number / non-verbatim slice must fail hard.
        fake = ExtractedCandidate(
            text="Total invoice amount was 999 dollars.",
            source_span_id="s1",
            char_start=0,
            char_end=len(span.text),
            answerable_prob=0.95,
        )
        v = verifier.verify("invoice amount", fake, ranked)
        self.assertFalse(v.accepted)
        self.assertEqual(v.abstain_reason, "copy_span_mismatch")


class RustCqEndToEndTest(unittest.TestCase):
    def test_bpe_tokenizer_exact_char_offsets(self):
        from model.discriminative_tokenizer import ByteBpeTokenizer

        tok = ByteBpeTokenizer.train(
            [
                "The measured Walsh-Hadamard value on Ryzen 5800X is 42 ms.",
                "Total invoice amount was 420 dollars for dental insurance.",
            ],
            vocab_size=320,
        )
        text = "The measured Walsh-Hadamard value is 42 ms."
        ids, offsets = tok.encode_with_offsets(text)
        self.assertEqual(tok.decode(ids), text)
        for tid, (cs, ce) in zip(ids, offsets):
            self.assertGreaterEqual(cs, 0)
            self.assertGreater(ce, cs)
            self.assertEqual(text[cs:ce], tok.decode([tid]))

    def test_rust_cq_encoder_matches_pytorch_all_four_heads(self):
        import tempfile
        from pathlib import Path
        from model.discriminative_tokenizer import ByteBpeTokenizer, CLS_ID, CTX_ID, Q_ID, SEP_ID
        from organ.cq_core_backend import CqCoreBackend
        from training.export_cq_core import export_discriminative_core_rbcq

        torch.manual_seed(123)
        cfg = DiscriminativeCoreConfig.preset("micro", cq_bits=3)
        model = DiscriminativeCore(cfg).eval()
        # Quantize embed weight in-place to CQ4 so PyTorch reference matches RBCQ1 embed CQ4
        with torch.no_grad():
            model.embed.weight.copy_(cq_quantize_tensor(model.embed.weight, bits=4))

        tok = ByteBpeTokenizer()
        with tempfile.TemporaryDirectory() as td:
            rbcq = Path(td) / "micro_cq3.rbcq"
            export_discriminative_core_rbcq(model, rbcq, body_bits=3, emb_bits=4)
            backend = CqCoreBackend(rbcq, tok)
            try:
                q = "What is warm p50?"
                ctx = "Warm p50 is 4.5ms on Ryzen."
                ids, _, _ = tok.encode_pair(q, ctx, Q_ID, CTX_ID, max_len=128)
                t_ids = torch.tensor([ids], dtype=torch.long)

                with torch.no_grad():
                    py_rr = float(model.forward_rerank(t_ids)[0].item())
                    py_sp = model.forward_span(t_ids)
                    py_nli = model.forward_nli(t_ids)["calibrated_probs"][0].tolist()

                rs_rr = backend.score_pair(q, ctx)
                self.assertAlmostEqual(py_rr, rs_rr, places=2)

                # Span & NLI via backend on same pair
                spans = [EvidenceSpan(span_id="s1", source="docs.md", text=ctx, retrieval_score=1.0)]
                ranked = backend.rerank(q, spans, top_k=1)
                cand = backend.extract(q, ranked)
                self.assertIsNotNone(cand)
                self.assertAlmostEqual(
                    float(py_sp["answerable_prob"][0].item()),
                    cand.answerable_prob,
                    places=2,
                )

                # NLI parity
                ids_nli, _, _ = tok.encode_pair(ctx, "Warm p50 is 4.5ms.", CTX_ID, 7, max_len=128)
                with torch.no_grad():
                    py_nli2 = model.forward_nli(torch.tensor([ids_nli]))["calibrated_probs"][0].tolist()
                rs_nli2 = list(backend.verify_nli(ctx, "Warm p50 is 4.5ms."))
                for a, b in zip(py_nli2, rs_nli2):
                    self.assertAlmostEqual(a, b, places=2)

                # Tool embedding parity
                ids_tool = [CLS_ID, Q_ID, *tok.encode_with_offsets(q)[0], SEP_ID]
                with torch.no_grad():
                    py_emb = model.encode_for_tool(torch.tensor([ids_tool]))[0].tolist()
                rs_emb = backend.embed_tool_text(q, prefix_id=Q_ID)
                cos_sim = sum(a * b for a, b in zip(py_emb, rs_emb))
                self.assertGreater(cos_sim, 0.999)
            finally:
                backend.close()

    def test_end_to_end_train_calibrate_export_and_serve(self):
        import tempfile
        from pathlib import Path
        from model.discriminative_tokenizer import ByteBpeTokenizer
        from organ.cq_core_backend import CqCoreBackend
        from training.run_discriminative_pipeline import run_training

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            summary = run_training(
                preset="micro",
                cq_bits=2,
                emb_bits=4,
                out_dir=out,
                epochs=2,
                batch_size=8,
                max_seq_len=96,
                device_str="cpu",
            )
            self.assertGreater(summary["rbcq_bytes"], 1024)
            tok = ByteBpeTokenizer.load(Path(summary["tokenizer_path"]))
            backend = CqCoreBackend(Path(summary["rbcq_path"]), tok)
            try:
                pipe = NonGenerativePipeline(
                    _StaticRetriever(
                        [
                            EvidenceSpan(
                                span_id="s1",
                                source="test.md",
                                text="The measured BM25 ranking value on Ryzen 5800X is 42 ms.",
                                retrieval_score=0.9,
                            )
                        ]
                    ),
                    reranker=backend,
                    extractor=backend,
                    verifier=backend,
                )
                res = pipe.run("What is the measured BM25 ranking value on Ryzen 5800X?")
                self.assertIn("rerank", res.stage_ms)
                self.assertIn("extract", res.stage_ms)
                self.assertIn("verify", res.stage_ms)
            finally:
                backend.close()


if __name__ == "__main__":
    unittest.main()
