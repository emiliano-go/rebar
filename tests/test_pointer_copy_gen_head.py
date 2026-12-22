"""Unit tests for PointerCopyGenHead."""

from __future__ import annotations

import unittest

import torch

from model.pointer_copy_gen_head import (
    AllowedNumTrie,
    PointerCopyConfig,
    PointerCopyGenHead,
    VocabNumericIndex,
)


class TestPointerCopyGenHead(unittest.TestCase):
    def _small_model(self, vocab_size: int = 256) -> PointerCopyGenHead:
        cfg = PointerCopyConfig(
            vocab_size=vocab_size,
            enc_dim=768,
            d_model=64,
            d_emb=32,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            dropout=0.0,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        return PointerCopyGenHead(cfg)

    def test_forward_shapes_and_exact_probability_distribution(self) -> None:
        torch.manual_seed(42)
        model = self._small_model(vocab_size=256)
        B, S, T = 2, 12, 7
        enc_hidden = torch.randn(B, S, 768)
        src_ids = torch.randint(3, 256, (B, S))
        src_mask = torch.ones(B, S, dtype=torch.long)
        src_mask[1, 9:] = 0  # padded tail
        dec_ids = torch.randint(1, 256, (B, T))
        labels = torch.randint(3, 256, (B, T))
        labels[0, -2:] = -100

        out = model(
            enc_hidden=enc_hidden,
            src_input_ids=src_ids,
            dec_input_ids=dec_ids,
            src_attention_mask=src_mask,
            labels=labels,
        )

        self.assertEqual(out["p_final"].shape, (B, T, 256))
        self.assertEqual(out["p_copy"].shape, (B, T, 1))
        self.assertEqual(out["cross_attn"].shape, (B, T, S))
        self.assertIn("loss", out)
        self.assertTrue(torch.isfinite(out["loss"]))

        # Exact probability distribution check: sum(dim=-1) == 1.0
        sums = out["p_final"].sum(dim=-1)
        self.assertTrue(torch.allclose(sums, torch.ones_like(sums), atol=1e-5))
        self.assertTrue((out["p_final"] >= 0.0).all())
        self.assertTrue((out["p_copy"] >= 0.0).all() and (out["p_copy"] <= 1.0).all())

        # Cross-attention should put ~0 weight on padded source positions
        self.assertTrue(torch.allclose(out["cross_attn"][1, :, 9:], torch.zeros(T, 3), atol=1e-5))

    def test_pointer_copy_gate_gradient_flow(self) -> None:
        torch.manual_seed(7)
        model = self._small_model(vocab_size=128)
        B, S, T = 2, 10, 6
        enc_hidden = torch.randn(B, S, 768)
        src_ids = torch.randint(3, 128, (B, S))
        dec_ids = torch.randint(1, 128, (B, T))
        labels = src_ids[:, :T].clone()  # target tokens come directly from source

        out = model(
            enc_hidden=enc_hidden,
            src_input_ids=src_ids,
            dec_input_ids=dec_ids,
            labels=labels,
        )
        out["loss"].backward()

        self.assertIsNotNone(model.copy_gate.weight.grad)
        self.assertIsNotNone(model.copy_gate.bias.grad)
        self.assertTrue(torch.isfinite(model.copy_gate.weight.grad).all())
        self.assertGreater(model.copy_gate.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.copy_gate.bias.grad.abs().sum().item(), 0.0)

    def test_allowed_num_token_ids_hard_mask(self) -> None:
        torch.manual_seed(123)
        model = self._small_model(vocab_size=64)
        B, S = 1, 8
        enc_hidden = torch.randn(B, S, 768)
        src_ids = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]], dtype=torch.long)

        # Mark tokens 20..63 as digit-bearing; only allow 20 and 21
        digit_mask = torch.zeros(64, dtype=torch.bool)
        digit_mask[20:64] = True
        allowed = {20, 21}

        gen = model.generate(
            enc_hidden=enc_hidden,
            src_input_ids=src_ids,
            max_new_tokens=16,
            top_p=0.0,
            allowed_num_token_ids=allowed,
            digit_token_mask=digit_mask,
        )
        toks = gen["token_ids"][0].tolist()
        for t in toks:
            if digit_mask[t]:
                self.assertIn(t, allowed, f"Blocked digit token {t} was generated!")

    def test_cq_footprint_estimate_under_8_5_mib(self) -> None:
        # Full production config: vocab=50368, d_emb=128, d_model=384, n_layers=3, n_heads=6, d_ff=1024
        full_model = PointerCopyGenHead(PointerCopyConfig())
        est = full_model.cq_footprint_estimate()
        self.assertLessEqual(est["total_mib"], 8.5)
        self.assertGreater(est["total_params"], 10_000_000)

    def test_generate_smoke_greedy_and_top_p(self) -> None:
        torch.manual_seed(99)
        model = self._small_model(vocab_size=128)
        B, S = 2, 10
        enc_hidden = torch.randn(B, S, 768)
        src_ids = torch.randint(3, 128, (B, S))

        greedy = model.generate(enc_hidden, src_ids, max_new_tokens=10, top_p=0.0)
        self.assertEqual(greedy["token_ids"].shape[0], B)
        self.assertLessEqual(greedy["token_ids"].shape[1], 10)
        self.assertEqual(greedy["p_copy_trace"].shape, greedy["token_ids"].shape)

        nuc = model.generate(enc_hidden, src_ids, max_new_tokens=10, top_p=0.9, temperature=0.8)
        self.assertEqual(nuc["token_ids"].shape[0], B)
        self.assertLessEqual(nuc["token_ids"].shape[1], 10)

    def test_kv_cache_exact_equivalence(self) -> None:
        """Cached and uncached greedy decoding must produce identical tokens and p_copy."""
        torch.manual_seed(2026)
        model = self._small_model(vocab_size=128)
        model.eval()
        B, S = 2, 14
        enc_hidden = torch.randn(B, S, 768)
        src_ids = torch.randint(3, 128, (B, S))
        src_mask = torch.ones(B, S, dtype=torch.long)
        src_mask[1, 10:] = 0

        uncached = model.generate(
            enc_hidden=enc_hidden,
            src_input_ids=src_ids,
            src_attention_mask=src_mask,
            max_new_tokens=20,
            top_p=0.0,
            eos_token_id=-1,
            use_cache=False,
        )
        cached = model.generate(
            enc_hidden=enc_hidden,
            src_input_ids=src_ids,
            src_attention_mask=src_mask,
            max_new_tokens=20,
            top_p=0.0,
            eos_token_id=-1,
            use_cache=True,
        )

        self.assertTrue(
            torch.equal(uncached["token_ids"], cached["token_ids"]),
            f"Token mismatch!\nUncached: {uncached['token_ids']}\nCached:   {cached['token_ids']}",
        )
        self.assertTrue(
            torch.allclose(uncached["p_copy_trace"], cached["p_copy_trace"], atol=1e-5),
            f"Max p_copy diff: {(uncached['p_copy_trace'] - cached['p_copy_trace']).abs().max().item()}",
        )

    def test_allowed_num_trie_blocks_concatenated_fake_numbers(self) -> None:
        """Source has '12' and '34': trie must allow '12' and '34' but block '1234'."""
        pieces = [
            "<pad>",  # 0
            "<bos>",  # 1
            "<eos>",  # 2
            " ",      # 3
            "and",    # 4
            ".",      # 5
            "1",      # 6
            "2",      # 7
            "3",      # 8
            "4",      # 9
            "12",     # 10
            "34",     # 11
            "1234",   # 12
            " 12",    # 13
            " 34",    # 14
            "99",     # 15
        ]
        vocab_idx = VocabNumericIndex(pieces)
        trie = AllowedNumTrie(vocab_idx, source_text="We have 12 apples and 34 oranges.")

        # Initially: '12', '34', ' 12', ' 34', '1', '3' allowed; '1234', '99', '2', '4' blocked
        mask0 = trie.get_blocked_mask(eos_token_id=2)
        self.assertFalse(mask0[10].item())  # '12' allowed
        self.assertFalse(mask0[11].item())  # '34' allowed
        self.assertFalse(mask0[13].item())  # ' 12' allowed
        self.assertFalse(mask0[14].item())  # ' 34' allowed
        self.assertFalse(mask0[6].item())   # '1' allowed (prefix of '12')
        self.assertTrue(mask0[12].item())   # '1234' BLOCKED
        self.assertTrue(mask0[15].item())   # '99' BLOCKED
        self.assertTrue(mask0[7].item())    # '2' BLOCKED (not a prefix)

        # After emitting '12': '34' (would form '1234') MUST be blocked, while ' 34', ' ', '.' allowed!
        trie.advance(10)  # '12'
        mask1 = trie.get_blocked_mask(eos_token_id=2)
        self.assertTrue(mask1[11].item(), "Concatenating '34' onto '12' to form '1234' must be blocked!")
        self.assertTrue(mask1[8].item(), "Concatenating '3' onto '12' must be blocked!")
        self.assertFalse(mask1[14].item(), "Separate ' 34' after '12' must be allowed!")
        self.assertFalse(mask1[3].item(), "Space boundary after complete '12' must be allowed!")
        self.assertFalse(mask1[5].item(), "Period after complete '12' must be allowed!")
        self.assertFalse(mask1[2].item(), "EOS after complete '12' must be allowed!")

        # Mid-incomplete-number: reset and emit '1' -> space/EOS/'34' MUST be blocked, '2' allowed!
        trie.reset()
        trie.advance(6)  # '1'
        mask2 = trie.get_blocked_mask(eos_token_id=2)
        self.assertFalse(mask2[7].item(), "'2' completes '12' and must be allowed!")
        self.assertTrue(mask2[3].item(), "Space after incomplete '1' must be blocked!")
        self.assertTrue(mask2[2].item(), "EOS after incomplete '1' must be blocked!")
        self.assertTrue(mask2[11].item(), "'34' after '1' must be blocked!")

        # End-to-end generate() with AllowedNumTrie never produces unattested numbers
        torch.manual_seed(77)
        model = self._small_model(vocab_size=len(pieces))
        enc_hidden = torch.randn(1, 6, 768)
        src_ids = torch.tensor([[13, 4, 14, 5, 3, 4]], dtype=torch.long)
        gen = model.generate(
            enc_hidden=enc_hidden,
            src_input_ids=src_ids,
            max_new_tokens=16,
            top_p=0.0,
            allowed_num_trie=trie,
            use_cache=True,
        )
        text = "".join(pieces[t] for t in gen["token_ids"][0].tolist() if t not in (0, 1, 2))
        import re
        for num in re.findall(r"\d+(?:[.,]\d+)*", text):
            self.assertIn(num, {"12", "34"}, f"Unattested number '{num}' generated in '{text}'")

    def test_pointer_copy_runtime_status_and_realize(self) -> None:
        from organ.pointer_copy_runtime import (
            detect_realization_task,
            pointer_copy_status,
            realize_with_pointer_copy,
            wants_pointer_copy_realization,
        )

        # Task auto-detection
        self.assertEqual(detect_realization_task("Explain like I'm five what the budget is"), "ELI5")
        self.assertEqual(detect_realization_task("Draft a note about the Q3 budget"), "NOTE")
        self.assertEqual(detect_realization_task("Is the Q3 budget $4200?"), "VERIFY")
        self.assertEqual(detect_realization_task("What is the Q3 budget?"), "ANSWER")
        self.assertTrue(wants_pointer_copy_realization("Explain in simple terms what the budget is"))
        self.assertTrue(wants_pointer_copy_realization("Draft a quick note with the deadline"))
        self.assertFalse(wants_pointer_copy_realization("What is the Q3 budget?"))

        # Non-loading status check
        status = pointer_copy_status()
        self.assertIn("enabled", status)
        self.assertIn("ready", status)
        self.assertIn("loaded", status)
        self.assertIn("checkpoint", status)

        # Live realization when checkpoint + encoder cache exist
        if status["ready"]:
            out = realize_with_pointer_copy(
                query="Explain in simple terms what the Q3 budget is?",
                verified_span="$4,200",
                evidence="The approved Q3 budget is $4,200 for infrastructure.",
                task="ELI5",
                max_new_tokens=32,
            )
            self.assertIsNotNone(out)
            self.assertIn("$4,200", out)
            self.assertTrue(pointer_copy_status()["loaded"])


if __name__ == "__main__":
    unittest.main()
