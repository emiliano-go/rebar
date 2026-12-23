"""CQ encoder state contract: post-final-norm serving, batching, HF parity.

The numeric parity bounds are deliberately loose. The RBCQ encoder stores the
body in CQ3 (8-level Lloyd-Max per 128-weight group), whose measured relative
weight error is ~18%, so raw PyTorch equality is impossible. These tests assert
*semantic* parity - the right tensor at the right place - and fail on a
pre/post-final-norm swap, which changes the cosine by ~0.4.

Artifacts are resolved from the repository, or from
``REBAR_CQ_PARITY_MODEL`` / ``REBAR_MODERNBERT_CACHE`` / ``REBAR_DECODER_SO``
when set, and every artifact-dependent test skips when they are absent.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name, "").strip()
    return Path(raw) if raw else default


MODEL = _env_path(
    "REBAR_CQ_PARITY_MODEL",
    ROOT / "models" / "modernbert_4head" / "modernbert_4head_cq3.rbcq",
)
TOKENIZER = _env_path(
    "REBAR_MODERNBERT_CACHE", ROOT / ".cache" / "modernbert-base"
)
if TOKENIZER.is_dir():
    TOKENIZER = TOKENIZER / "tokenizer.json"
SO = _env_path(
    "REBAR_DECODER_SO",
    ROOT / "decoder-rs" / "target" / "release" / "librebar_decoder.so",
)
FOUR_HEAD_CKPT = _env_path(
    "REBAR_MODERNBERT_4HEAD_CKPT",
    ROOT / "models" / "modernbert_4head" / "modernbert_4head.pt",
)
HAS_ARTIFACTS = MODEL.is_file() and TOKENIZER.is_file() and SO.is_file()

try:
    import torch
    from transformers import AutoModel, AutoTokenizer

    HAS_TORCH = True
except ImportError:  # pragma: no cover - depends on the interpreter
    HAS_TORCH = False


def _cos(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# Measured on modernbert_4head_cq3.rbcq (2026-12-23): post~last cosine
# 0.64-0.75, pre~pre-final-norm cosine 0.59-0.99. A swapped state yields
# post~last cosine 0.17-0.69, hence the ordering check on a short text.
MIN_STATE_COS = 0.5
MAX_STATE_REL = 1.2


class _FakeTokenizer:
    cls_id = 1
    sep_id = 2

    def encode_with_offsets(self, text, max_tokens=None):
        ids = [10, 11, 12]
        if max_tokens is not None:
            ids = ids[:max_tokens]
        return ids, [(-1, -1)] * len(ids)


class _RecordingEncoder:
    d_model = 4

    def __init__(self) -> None:
        self.calls = []

    def encode_states(self, ids):
        self.calls.append("encode_states")
        return [0.0] * (len(ids) * self.d_model)

    def encode_unorm_states(self, ids):
        self.calls.append("encode_unorm_states")
        return [0.0] * (len(ids) * self.d_model)


class _FailingPcgLib:
    def rb_pcg_generate_masked(self, *args):
        return 1


class PointerCopyStateContractTest(unittest.TestCase):
    """No artifacts needed: the serving path must request post-norm states."""

    def test_rust_realization_encodes_post_final_norm_states(self):
        from organ.pointer_copy_runtime import _PointerCopyRuntime

        runtime = _PointerCopyRuntime()
        encoder = _RecordingEncoder()
        runtime._rust = {
            "lib": _FailingPcgLib(),
            "ptr": None,
            "encoder": encoder,
            "tokenizer": _FakeTokenizer(),
            "num_pieces": ([], [0], b""),
        }
        # Generation fails after encoding; what matters is which encoder
        # entry point was called.
        with self.assertRaises(RuntimeError):
            runtime._realize_rust("hello", 4)
        self.assertEqual(encoder.calls, ["encode_states"])


@unittest.skipUnless(HAS_ARTIFACTS, "requires RBCQ encoder, tokenizer and decoder library")
class CqBatchParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from organ.cq_core_backend import CqCoreBackend

        cls.backend = CqCoreBackend(MODEL, TOKENIZER, lib_path=SO, max_seq_len=128)
        cls.tok = cls.backend.tok

    @classmethod
    def tearDownClass(cls) -> None:
        cls.backend.close()

    def _ids(self, text: str):
        core, _ = self.tok.encode_with_offsets(text, max_tokens=64)
        return [int(self.tok.cls_id), *core, int(self.tok.sep_id)]

    def test_batch_matches_single_sequence(self):
        if not hasattr(self.backend.lib, "rb_cq_encode_batch"):
            self.skipTest("library predates rb_cq_encode_batch")
        seqs = [
            self._ids("The quick brown fox."),
            self._ids("A shorter one"),
            [int(self.tok.cls_id), int(self.tok.sep_id)],
        ]
        batched = self.backend.encode_batch(seqs)
        self.assertEqual(len(batched), len(seqs))
        for ids, (states, pooled) in zip(seqs, batched):
            self.assertEqual(states, self.backend.encode_states(ids))
            self.assertEqual(len(pooled), self.backend.d_model)

    def test_encode_states_is_the_hf_last_hidden_state_path(self):
        if not HAS_TORCH or not FOUR_HEAD_CKPT.is_file():
            self.skipTest("requires torch/transformers and the 4-head checkpoint")
        tokenizer_dir = TOKENIZER.parent
        hf_tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        hf = AutoModel.from_pretrained(
            str(tokenizer_dir), attn_implementation="sdpa", use_kernels=False
        )
        ckpt = torch.load(str(FOUR_HEAD_CKPT), map_location="cpu", weights_only=False)
        enc_sd = {k[len("encoder."):]: v for k, v in ckpt.items() if k.startswith("encoder.")}
        hf.load_state_dict(enc_sd, strict=False)
        hf.eval()
        captured = []

        def _capture(_module, inputs, _output):
            captured.append(inputs[0].detach())
            return None

        hf.final_norm.register_forward_hook(_capture)
        text = "The quick brown fox jumps over the lazy dog."
        ids = [hf_tok.cls_token_id, *hf_tok.encode(text, add_special_tokens=False),
               hf_tok.sep_token_id]
        d = self.backend.d_model
        post = np.asarray(self.backend.encode_states(ids), dtype=np.float32).reshape(len(ids), d)
        pre = np.asarray(
            self.backend.encode_unorm_states(ids), dtype=np.float32
        ).reshape(len(ids), d)
        captured.clear()
        with torch.no_grad():
            out = hf(input_ids=torch.tensor([ids]))
        last = out.last_hidden_state[0].numpy()
        hf_pre = captured[0].numpy()

        cos_post = _cos(post, last)
        cos_pre = _cos(pre, hf_pre)
        self.assertGreaterEqual(cos_post, MIN_STATE_COS, "post-norm states drifted from HF")
        self.assertLessEqual(_rel(post, last), MAX_STATE_REL)
        self.assertGreaterEqual(cos_pre, MIN_STATE_COS, "pre-norm states drifted from HF")
        self.assertLessEqual(_rel(pre, hf_pre), MAX_STATE_REL)
        # A swapped encode/encode_unorm fails here: pre is far from the
        # post-final-norm tensor.
        self.assertGreater(cos_post, _cos(pre, last) + 0.1)


if __name__ == "__main__":
    unittest.main()
