"""BERT-family models on the Rust encoder: numpy and the tokenizer library, no torch.

A model directory holds model.safetensors, config.json, tokenizer.json and, when the model
has output layers, head.safetensors. `scripts/export_rust_models.py` writes one.
"""
from __future__ import annotations

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from model.qa import MAX_ANSWER_TOKENS, QAError, SpanAnswer

_ROOT = Path(__file__).resolve().parents[1]
LIBRARY = _ROOT / "encoder-rs" / "target" / "release" / "librebar_encoder.so"
MODELS = Path(os.environ.get("REBAR_RUST_MODELS", _ROOT / "models" / "rust"))
_U32 = ctypes.POINTER(ctypes.c_uint32)
_lib: list = []
# Whole sentences run side by side; ctypes lets go of the interpreter lock while they do.
_POOL = ThreadPoolExecutor(int(os.environ.get("REBAR_ENCODER_PARALLEL", "6")))


def _library():
    if not _lib:
        # more threads than this slows each sentence down; set before the pool starts
        os.environ.setdefault("RAYON_NUM_THREADS", str(min(8, os.cpu_count() or 1)))
        lib = ctypes.CDLL(str(LIBRARY))  # a missing library is an error, not a fallback
        lib.rb_load_as.restype = ctypes.c_void_p
        lib.rb_load_as.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
        lib.rb_hidden.restype = ctypes.c_size_t
        lib.rb_hidden.argtypes = [ctypes.c_void_p]
        lib.rb_forward.argtypes = [ctypes.c_void_p, _U32, _U32, ctypes.c_size_t,
                                   ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
                                   ctypes.POINTER(ctypes.c_float)]
        _lib.append(lib)
    return _lib[0]


#: storage types of the weights; norms and biases are always f32
DTYPES = {"f32": 0, "f16": 1, "bf16": 2}


class Encoder:
    def __init__(self, folder: Path, max_length: int = 384, dtype: str = "f32") -> None:
        folder = Path(folder)
        if dtype not in DTYPES:
            raise QAError("bad_dtype", f"dtype must be one of {sorted(DTYPES)}, not {dtype!r}")
        self.lib = _library()
        self.dtype = dtype
        self.handle = self.lib.rb_load_as(str(folder / "model.safetensors").encode(),
                                          str(folder / "config.json").encode(), DTYPES[dtype])
        if not self.handle:
            raise QAError("not_cached", f"cannot load the model in {folder}")
        self.width = self.lib.rb_hidden(self.handle)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length, strategy="only_second")
        head = folder / "head.safetensors"
        self.head = load_file(str(head)) if head.exists() else {}

    def hidden(self, ids: list[int], types: list[int],
               layers: tuple[int, ...] = ()) -> np.ndarray:
        """Last layer, or the named layer outputs (1 to the last) joined."""
        n = len(ids)
        keep = (ctypes.c_size_t * len(layers))(*layers)
        out = np.empty((n, self.width * max(len(layers), 1)), dtype=np.float32)
        a, b = np.asarray(ids, np.uint32), np.asarray(types, np.uint32)
        if self.lib.rb_forward(self.handle, a.ctypes.data_as(_U32), b.ctypes.data_as(_U32), n,
                               keep, len(layers), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))):
            raise QAError("forward_failed", "the encoder failed")
        return out

    def states(self, encoded):
        """Hidden states of several encodings, in order."""
        return _POOL.map(lambda e: self.hidden(e.ids, e.type_ids), encoded)

    def layer(self, name: str, x: np.ndarray) -> np.ndarray:
        return x @ self.head[name + ".weight"].T + self.head[name + ".bias"]


class Reader(Encoder):
    """answer(question, contexts): one SpanAnswer or None per context, as model.qa.load_qa had."""

    def answer(self, question: str, contexts: list[str]) -> list[SpanAnswer | None]:
        results: list[SpanAnswer | None] = []
        encoded = [self.tokenizer.encode(question, context) for context in contexts]
        for context, enc, state in zip(contexts, encoded, self.states(encoded)):
            logits = self.layer("qa_outputs", state)
            start, end = logits[:, 0], logits[:, 1]
            inside = np.array([s == 1 for s in enc.sequence_ids])
            scores = start[:, None] + end[None, :]
            allowed = np.triu(np.ones_like(scores, bool)) & np.tril(
                np.ones_like(scores, bool), MAX_ANSWER_TOKENS - 1)
            scores = np.where(allowed & inside[:, None] & inside[None, :], scores, -np.inf)
            i, j = np.unravel_index(int(np.argmax(scores)), scores.shape)
            margin = float(scores[i, j] - (start[0] + end[0]))
            text = context[enc.offsets[i][0]:enc.offsets[j][1]] if np.isfinite(margin) else ""
            if margin <= 0 or not text.strip():
                results.append(None)
                continue
            # RoBERTa's tokens carry the space before a word
            begin = enc.offsets[i][0] + len(text) - len(text.lstrip())
            text = text.strip()
            results.append(SpanAnswer(text, begin, begin + len(text), margin))
        return results


class Ranker(Encoder):
    """Cross-encoder: one score per (question, text) pair."""

    def __call__(self, question: str, texts: list[str]) -> list[float]:
        out = []
        for state in self.states([self.tokenizer.encode(question, t) for t in texts]):
            first = state[0]
            pooled = np.tanh(self.layer("pooler", first))
            out.append(float(self.layer("classifier", pooled)[0]))
        return out


class Embedder(Encoder):
    """Mean of the token states, unit length (e5)."""

    def __init__(self, folder: Path, max_length: int = 256) -> None:
        super().__init__(folder, max_length)
        self.tokenizer.enable_truncation(max_length)  # one text: there is no second to cut

    def __call__(self, texts: list[str]) -> np.ndarray:
        rows = []
        for state in self.states([self.tokenizer.encode(t) for t in texts]):
            mean = state.mean(axis=0)
            rows.append(mean / np.linalg.norm(mean))
        return np.stack(rows) if rows else np.empty((0, self.width), np.float32)
