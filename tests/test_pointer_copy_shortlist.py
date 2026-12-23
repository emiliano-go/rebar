"""Shortlist pinning tests for the Rust pointer-copy export."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from training.export_pointer_copy_cq import (
    CONTROL_SHORTLIST_STRINGS,
    SCHEMA_SHORTLIST_STRINGS,
    _tokenizer_candidates,
    build_shortlist_ids,
    load_shortlist_tokenizer,
)

try:
    import tokenizers as _tokenizers  # noqa: F401

    HAS_TOKENIZERS = True
except ImportError:
    HAS_TOKENIZERS = False

TOKENIZER_PATH = next((p for p in _tokenizer_candidates() if p.is_file()), None)
ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models" / "pointer_copy_gen_head" / "pointer_copy_head_v2.pt"


@unittest.skipUnless(
    HAS_TOKENIZERS and TOKENIZER_PATH is not None,
    "requires `tokenizers` and a ModernBERT tokenizer.json",
)
class ShortlistPinningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tok = load_shortlist_tokenizer(TOKENIZER_PATH)
        cls.vocab = int(cls.tok.get_vocab_size(True))
        # Descending norms rank low IDs first, so unpinned high-ID tokens such
        # as "arguments" cannot slip into the top-4096 by luck.
        cls.norms = np.linspace(1.0, 0.0, cls.vocab, dtype=np.float32)
        cls.bos, cls.eos, cls.pad = cls.vocab - 3, cls.vocab - 2, cls.vocab - 1

    def _shortlist(self, **kwargs):
        return build_shortlist_ids(
            vocab_size=self.vocab,
            shortlist_k=4096,
            tok_emb=self.norms,
            bos_id=self.bos,
            eos_id=self.eos,
            pad_id=self.pad,
            **kwargs,
        )

    def _token_ids(self, text: str):
        return list(self.tok.encode(text, add_special_tokens=False).ids)

    def test_default_4096_shortlist_contains_control_tokens(self):
        ids = self._shortlist(tokenizer=self.tok)
        self.assertEqual(len(ids), 4096)
        self.assertEqual(len(set(ids)), 4096)
        short = set(ids)
        for text in CONTROL_SHORTLIST_STRINGS + SCHEMA_SHORTLIST_STRINGS:
            for tid in self._token_ids(text):
                self.assertIn(tid, short, f"missing token for {text!r}")

    def test_pinning_changes_a_norm_ranked_shortlist(self):
        unpinned = set(self._shortlist(tokenizer=self.tok, pinned_strings=()))
        schema_ids = self._token_ids("arguments")
        self.assertTrue(
            any(tid not in unpinned for tid in schema_ids),
            "expected at least one schema-key token outside the unpinned top-4096",
        )
        pinned = set(self._shortlist(tokenizer=self.tok))
        for tid in schema_ids:
            self.assertIn(tid, pinned)

    @unittest.skipUnless(CHECKPOINT.is_file(), "pointer-copy checkpoint not present")
    def test_real_checkpoint_default_shortlist_contains_control_tokens(self):
        ck = torch.load(str(CHECKPOINT), map_location="cpu", weights_only=False)
        cfg = ck.get("config") or {}
        vocab = int(cfg["vocab_size"])
        self.assertEqual(vocab, self.vocab)
        ids = build_shortlist_ids(
            vocab_size=vocab,
            shortlist_k=4096,
            tok_emb=ck["state_dict"]["tok_emb.weight"],
            bos_id=int(cfg["bos_token_id"]),
            eos_id=int(cfg["eos_token_id"]),
            pad_id=int(cfg["pad_token_id"]),
            tokenizer=self.tok,
        )
        self.assertEqual(len(ids), 4096)
        short = set(ids)
        for text in CONTROL_SHORTLIST_STRINGS + SCHEMA_SHORTLIST_STRINGS:
            for tid in self._token_ids(text):
                self.assertIn(tid, short, f"missing token for {text!r}")

    def test_full_vocab_export_needs_no_tokenizer(self):
        ids = build_shortlist_ids(
            vocab_size=self.vocab,
            shortlist_k=self.vocab,
            tok_emb=self.norms,
            bos_id=self.bos,
            eos_id=self.eos,
            pad_id=self.pad,
        )
        self.assertEqual(ids, list(range(self.vocab)))

    def test_shortlisting_without_tokenizer_is_refused(self):
        with self.assertRaises(ValueError):
            self._shortlist()


if __name__ == "__main__":
    unittest.main()
