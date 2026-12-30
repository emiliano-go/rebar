"""Zero-PyTorch Rust C-ABI backend (`CqCoreBackend`) for the 4-stage
`organ/non_generative_pipeline.py` contract.

Loads an `RBCQ1` `.rbcq` file into `librebar_decoder.so` via `ctypes` and
implements:
  - `Reranker`          (`rb_cq_rerank`)
  - `SpanExtractor`     (`rb_cq_span` + exact char offset mapping)
  - `GroundingVerifier` (`rb_cq_nli` + `CopyGroundingVerifier` deterministic floor)
  - `route_tool`        (`rb_cq_tool_embed` description-conditioned routing)

Supports both:
  1. Clean-room `ByteBpeTokenizer` (zero external dependencies, 50M core).
  2. Hugging Face `tokenizers.Tokenizer` via `HfTokenizerAdapter` (e.g.
     `.cache/modernbert-base/tokenizer.json`, `[CLS]=50281, [SEP]=50282`,
     exact `encoding.offsets` character-span mapping) for the 150M ModernBERT
     4-head CQ core (`models/modernbert_4head/modernbert_4head_cq3.rbcq`).
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

from collections import OrderedDict
import ctypes
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from model.discriminative_tokenizer import (
    ByteBpeTokenizer,
    CLAIM_ID,
    CLS_ID,
    CTX_ID,
    Q_ID,
    SEP_ID,
    TOOL_ID,
)
from organ.non_generative_pipeline import (
    CopyGroundingVerifier,
    EvidenceSpan,
    ExtractedCandidate,
    RankedSpan,
    VerificationVerdict,
    _enclosing_sentence_window,
    bm25_prefilter_spans,
    verify_nli_deterministic_override,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]

_DEFAULT_LIB_CANDIDATES = (
    _REPO_ROOT / "decoder-rs" / "target" / "release" / "librebar_decoder.so",
    _REPO_ROOT / "decoder-rs" / "target" / "debug" / "librebar_decoder.so",
)

HF_MODERNBERT_CLS_ID = 50281
HF_MODERNBERT_SEP_ID = 50282


class HfTokenizerAdapter:
    """Thread-safe adapter over Hugging Face `tokenizers.Tokenizer`.

    Matches `ModernBert4Head` training conventions:
      - Pair encoding:  `[CLS] text_a [SEP] text_b [SEP]` with exact char
        offsets for `text_b` and `(-1, -1)` for special tokens.
      - Single/tool:    `[CLS] text [SEP]` (no extra role prefix tokens).
    """

    def __init__(
        self,
        tokenizer_or_path: Union[Path, str, Any],
        cls_id: Optional[int] = None,
        sep_id: Optional[int] = None,
    ):
        if isinstance(tokenizer_or_path, (str, Path)):
            self.tokenizer_path: Optional[Path] = Path(tokenizer_or_path)
            if os.environ.get("REBAR_LEGACY_TOKENIZER") == "1":
                from tokenizers import Tokenizer  # dev-only A/B fallback
                self._tok = Tokenizer.from_file(str(self.tokenizer_path))
            else:
                from model.rust_tokenizer import CompactTokenizer
                self._tok = CompactTokenizer.from_file(self.tokenizer_path)
        else:
            self.tokenizer_path = None
            self._tok = tokenizer_or_path

        resolved_cls = self._tok.token_to_id("[CLS]") if hasattr(self._tok, "token_to_id") else None
        resolved_sep = self._tok.token_to_id("[SEP]") if hasattr(self._tok, "token_to_id") else None
        self.cls_id = int(cls_id if cls_id is not None else (resolved_cls if resolved_cls is not None else HF_MODERNBERT_CLS_ID))
        self.sep_id = int(sep_id if sep_id is not None else (resolved_sep if resolved_sep is not None else HF_MODERNBERT_SEP_ID))

    def encode_with_offsets(
        self,
        text: str,
        max_tokens: Optional[int] = None,
    ) -> Tuple[List[int], List[Tuple[int, int]]]:
        enc = self._tok.encode(text, add_special_tokens=False)
        ids = [int(i) for i in enc.ids]
        offsets = [(int(s), int(e)) for s, e in enc.offsets]
        if max_tokens is not None and len(ids) > max_tokens:
            ids = ids[:max_tokens]
            offsets = offsets[:max_tokens]
        return ids, offsets

    @staticmethod
    def _split_pair_budget(n_a: int, n_b: int, budget: int) -> Tuple[int, int]:
        """Split `budget` tokens between two non-empty segments.

        A long first segment must never starve the second one: the old
        `only_second` policy gave the hypothesis zero tokens for 63% of
        HaluEval summaries, so correct and hallucinated pairs encoded to the
        exact same ids. We reserve up to half of the budget for `text_b`,
        give the rest to `text_a`, and hand any unused share back.
        """
        if budget <= 0:
            return 0, 0
        if n_a <= 0:
            return 0, min(n_b, budget)
        if n_b <= 0:
            return min(n_a, budget), 0
        b_reserve = min(n_b, max(1, budget // 2))
        a_alloc = min(n_a, budget - b_reserve)
        b_alloc = min(n_b, budget - a_alloc)
        # For a one-token budget the hypothesis wins: it is the side the NLI
        # head must read to decide entailment vs contradiction.
        return a_alloc, b_alloc

    def encode_pair(
        self,
        text_a: str,
        text_b: str,
        prefix_a: int = Q_ID,
        prefix_b: int = CTX_ID,
        max_len: int = 512,
    ) -> Tuple[List[int], List[Tuple[int, int]], int]:
        # `[CLS] A [SEP] B [SEP]` with a budget split that keeps both sides
        # (see `_split_pair_budget`). Offsets are documented for `text_b` only;
        # every other position, including all of `text_a`, is `(-1, -1)`.
        del prefix_a, prefix_b
        budget = max(0, max_len - 3)
        a_full, _ = self.encode_with_offsets(text_a, max_tokens=budget)
        b_full, b_full_offsets = self.encode_with_offsets(text_b, max_tokens=budget)
        a_budget, b_budget = self._split_pair_budget(len(a_full), len(b_full), budget)
        a_ids = a_full[:a_budget]
        b_ids = b_full[:b_budget]
        b_offsets = b_full_offsets[:b_budget]
        ids = [self.cls_id, *a_ids, self.sep_id, *b_ids, self.sep_id]
        ctx_start = 1 + len(a_ids) + 1
        offsets = [(-1, -1)] * ctx_start + b_offsets + [(-1, -1)]
        return ids, offsets, ctx_start

    def encode_tool_input(self, text: str, max_len: int = 512) -> List[int]:
        ids_raw, _ = self.encode_with_offsets(text, max_tokens=max(0, max_len - 2))
        return [self.cls_id, *ids_raw, self.sep_id]


def _coerce_tokenizer(tokenizer: Any) -> Union[ByteBpeTokenizer, HfTokenizerAdapter]:
    if isinstance(tokenizer, (ByteBpeTokenizer, HfTokenizerAdapter)):
        return tokenizer
    if isinstance(tokenizer, (str, Path)):
        p = Path(tokenizer)
        if p.name.endswith(".bpe.json"):
            return ByteBpeTokenizer.load(p)
        return HfTokenizerAdapter(p)
    if hasattr(tokenizer, "encode_pair") and hasattr(tokenizer, "encode_with_offsets"):
        return tokenizer
    return HfTokenizerAdapter(tokenizer)


def _load_cdylib(lib_path: Optional[Path] = None) -> ctypes.CDLL:
    candidates = [lib_path] if lib_path is not None else list(_DEFAULT_LIB_CANDIDATES)
    for p in candidates:
        if p is not None and p.exists():
            lib = ctypes.CDLL(str(p))
            lib.rb_cq_load.argtypes = [ctypes.c_char_p]
            lib.rb_cq_load.restype = ctypes.c_void_p
            lib.rb_cq_free.argtypes = [ctypes.c_void_p]
            lib.rb_cq_free.restype = None
            lib.rb_cq_d_model.argtypes = [ctypes.c_void_p]
            lib.rb_cq_d_model.restype = ctypes.c_uint32
            lib.rb_cq_abstain_threshold.argtypes = [ctypes.c_void_p]
            lib.rb_cq_abstain_threshold.restype = ctypes.c_float
            lib.rb_cq_rerank.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
            ]
            lib.rb_cq_rerank.restype = ctypes.c_int32
            lib.rb_cq_span.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
            ]
            lib.rb_cq_span.restype = ctypes.c_int32
            if hasattr(lib, "rb_cq_rerank_and_span"):
                lib.rb_cq_rerank_and_span.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.rb_cq_rerank_and_span.restype = ctypes.c_int32
            if hasattr(lib, "rb_cq_rerank_batch"):
                lib.rb_cq_rerank_batch.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.rb_cq_rerank_batch.restype = ctypes.c_int32
            if hasattr(lib, "rb_cq_span_batch"):
                lib.rb_cq_span_batch.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.rb_cq_span_batch.restype = ctypes.c_int32
            if hasattr(lib, "rb_cq_rerank_and_span_batch"):
                lib.rb_cq_rerank_and_span_batch.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.rb_cq_rerank_and_span_batch.restype = ctypes.c_int32
            if hasattr(lib, "rb_cq_nli_batch"):
                lib.rb_cq_nli_batch.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.rb_cq_nli_batch.restype = ctypes.c_int32
            lib.rb_cq_tool_embed.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
            ]
            lib.rb_cq_tool_embed.restype = ctypes.c_int32
            lib.rb_cq_nli.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
            ]
            lib.rb_cq_nli.restype = ctypes.c_int32
            if hasattr(lib, "rb_cq_encode_states"):
                lib.rb_cq_encode_states.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.rb_cq_encode_states.restype = ctypes.c_int32
            if hasattr(lib, "rb_cq_encode_unorm_states"):
                lib.rb_cq_encode_unorm_states.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.rb_cq_encode_unorm_states.restype = ctypes.c_int32
            if hasattr(lib, "rb_cq_encode_batch"):
                lib.rb_cq_encode_batch.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.rb_cq_encode_batch.restype = ctypes.c_int32
            return lib
    raise FileNotFoundError(
        "librebar_decoder.so not found; build with `cd decoder-rs && cargo build --release --lib`"
    )


class CqCoreBackend:
    """Rust-backed 4-head DiscriminativeCore serving Rerank/Span/Tool/NLI."""

    def __init__(
        self,
        rbcq_path: Union[Path, str],
        tokenizer: Any,
        lib_path: Optional[Path] = None,
        max_seq_len: int = 512,
        nli_entail_min: float = 0.40,
        architecture: Optional[str] = None,
    ):
        self.rbcq_path = Path(rbcq_path)
        self.lib = _load_cdylib(lib_path)
        self.tok = _coerce_tokenizer(tokenizer)
        self._is_hf_tokenizer = isinstance(self.tok, HfTokenizerAdapter)
        self.max_seq_len = max_seq_len
        self.nli_entail_min = nli_entail_min
        self._lock = threading.RLock()
        self._handle = self.lib.rb_cq_load(str(self.rbcq_path).encode("utf-8"))
        if not self._handle:
            raise RuntimeError(f"rb_cq_load failed for {self.rbcq_path}")
        self.d_model = int(self.lib.rb_cq_d_model(self._handle))
        self.abstain_threshold = float(self.lib.rb_cq_abstain_threshold(self._handle))
        self._copy_floor = CopyGroundingVerifier(min_answerable_prob=self.abstain_threshold)
        try:
            self.size_mb = round(self.rbcq_path.stat().st_size / (1024.0 * 1024.0), 2)
        except OSError:
            self.size_mb = 0.0
        self.threads = int(os.environ.get("RAYON_NUM_THREADS") or os.cpu_count() or 1)
        self.zero_pytorch = True
        self.architecture = architecture or self._infer_architecture()
        self._has_fused_rerank_span = hasattr(self.lib, "rb_cq_rerank_and_span")
        self._has_batch_rerank = hasattr(self.lib, "rb_cq_rerank_batch")
        self._has_batch_fused = hasattr(self.lib, "rb_cq_rerank_and_span_batch")
        self._span_cache: "OrderedDict[Tuple[str, str, str], Optional[ExtractedCandidate]]" = OrderedDict()
        self._span_cache_max = 64
        self._score_cache: "OrderedDict[Tuple[str, str, str], float]" = OrderedDict()
        self._score_cache_max = 256
        self.prefilter_threshold = 6
        self.prefilter_max_candidates = 4

    def _infer_architecture(self) -> str:
        name = self.rbcq_path.name.lower()
        if "modernbert" in name or self._is_hf_tokenizer:
            if "cq3" in name:
                return "modernbert_4head_cq3"
            if "cq2" in name:
                return "modernbert_4head_cq2"
            return "modernbert_4head"
        if "50m" in name:
            return "discriminative_core_50m"
        return "discriminative_core"

    def info(self) -> Dict[str, Any]:
        return {
            "path": str(self.rbcq_path),
            "size_mb": self.size_mb,
            "architecture": self.architecture,
            "d_model": self.d_model,
            "abstain_threshold": round(self.abstain_threshold, 4),
            "tokenizer": "hf_tokenizers" if self._is_hf_tokenizer else "byte_bpe",
            "threads": self.threads,
            "zero_pytorch": True,
        }

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                if getattr(self, "_handle", None):
                    self.lib.rb_cq_free(self._handle)
                    self._handle = None
        elif getattr(self, "_handle", None):
            self.lib.rb_cq_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def _u32_arr(self, ids: Sequence[int]):
        return (ctypes.c_uint32 * len(ids))(*ids)

    def encode_states(self, ids: Sequence[int]):
        """Return full token hidden states `[T, d_model]` from the Rust encoder.

        These are post-final-norm states, matching HuggingFace
        `last_hidden_state`. Used by the pure-Rust pointer-copy generator.
        Raises when the loaded library predates `rb_cq_encode_states` so
        callers can fall back rather than silently changing the encoder
        contract.
        """
        if not hasattr(self.lib, "rb_cq_encode_states"):
            raise RuntimeError("rb_cq_encode_states is not exported by this library")
        if not ids:
            raise RuntimeError("encode_states needs at least one token")
        n = len(ids)
        d = self.d_model
        arr = self._u32_arr(ids)
        out = (ctypes.c_float * (n * d))()
        with self._lock:
            rc = self.lib.rb_cq_encode_states(
                self._handle, arr, n, out)
        if rc != 0:
            raise RuntimeError(f"rb_cq_encode_states failed rc={rc}")
        return [float(out[i]) for i in range(n * d)]

    def encode_unorm_states(self, ids: Sequence[int]):
        """Return token states *before* the final norm.

        This is not HF `last_hidden_state` (ModernBERT applies its final norm
        before returning it); use :meth:`encode_states` for parity.
        """
        if not hasattr(self.lib, "rb_cq_encode_unorm_states"):
            raise RuntimeError("rb_cq_encode_unorm_states is not exported")
        if not ids:
            raise RuntimeError("encode_unorm_states needs at least one token")
        n = len(ids)
        d = self.d_model
        arr = self._u32_arr(ids)
        out = (ctypes.c_float * (n * d))()
        with self._lock:
            rc = self.lib.rb_cq_encode_unorm_states(
                self._handle, arr, n, out)
        if rc != 0:
            raise RuntimeError(f"rb_cq_encode_unorm_states failed rc={rc}")
        return [float(out[i]) for i in range(n * d)]

    def _encode_batch_raw(self, seqs: Sequence[Sequence[int]]):
        """Run `rb_cq_encode_batch`; return (lengths, states, pooled) buffers."""
        if not hasattr(self.lib, "rb_cq_encode_batch"):
            raise RuntimeError("rb_cq_encode_batch is not exported by this library")
        seq_list = [list(s) for s in seqs]
        if not seq_list or any(not s for s in seq_list):
            raise RuntimeError("encode_batch needs non-empty sequences")
        lengths = [len(s) for s in seq_list]
        flat = [int(t) for s in seq_list for t in s]
        d = self.d_model
        ids_arr = (ctypes.c_uint32 * len(flat))(*flat)
        len_arr = (ctypes.c_uint32 * len(lengths))(*lengths)
        out_states = (ctypes.c_float * (len(flat) * d))()
        out_pooled = (ctypes.c_float * (len(seq_list) * d))()
        with self._lock:
            rc = self.lib.rb_cq_encode_batch(
                self._handle, ids_arr, len_arr, len(seq_list), out_states, out_pooled)
        if rc != 0:
            raise RuntimeError(f"rb_cq_encode_batch failed rc={rc}")
        return lengths, out_states, out_pooled

    def encode_batch(self, seqs: Sequence[Sequence[int]]):
        """Encode several sequences in one Rust call.

        Returns `[(token_states [T_i, d_model], pooled [d_model]), ...]` in
        input order, bit-identical to one :meth:`encode_states` call per
        sequence but with a single FFI crossing and shared pool dispatches.
        """
        import numpy as np

        lengths, out_states, out_pooled = self._encode_batch_raw(seqs)
        d = self.d_model
        flat = np.frombuffer(out_states, dtype=np.float32)
        states = []
        off = 0
        for n in lengths:
            states.append(flat[off * d:(off + n) * d].tolist())
            off += n
        pooled = np.frombuffer(out_pooled, dtype=np.float32).reshape(len(lengths), d).tolist()
        return list(zip(states, pooled))

    def encode_states_batch(self, seqs: Sequence[Sequence[int]]):
        """Token states only for each sequence in `seqs`, as `np.float32 [T_i, d]`.

        Unlike :meth:`encode_batch` this never materializes one Python float
        object per element: the Rust output buffer is sliced as a numpy view
        and copied once per sequence. That keeps the batched precompute both
        fast and memory-bounded (the caller controls the chunk size).
        """
        import numpy as np

        lengths, out_states, _pooled = self._encode_batch_raw(seqs)
        d = self.d_model
        flat = np.frombuffer(out_states, dtype=np.float32)
        out = []
        off = 0
        for n in lengths:
            block = flat[off * d:(off + n) * d]
            out.append(np.array(block, dtype=np.float32, copy=True).reshape(n, d))
            off += n
        return out

    # -- Head 1: Reranker protocol ------------------------------------------
    def _decode_span_from_logits(
        self,
        span: EvidenceSpan,
        offsets: Sequence[Tuple[int, int]],
        ctx_start: int,
        n: int,
        s_buf: Sequence[float],
        e_buf: Sequence[float],
        prob: float,
    ) -> Tuple[Optional[ExtractedCandidate], float]:
        ctx_end = n - 1  # exclude trailing [SEP]
        if ctx_start >= ctx_end:
            return None, float("-inf")

        best_ij = (ctx_start, ctx_start)
        best_span_logit = float("-inf")
        for i in range(ctx_start, ctx_end):
            si = s_buf[i]
            max_j = min(ctx_end, i + 64)
            for j in range(i, max_j):
                sc = si + e_buf[j]
                if sc > best_span_logit:
                    best_span_logit = sc
                    best_ij = (i, j)

        i0, j0 = best_ij
        c_start = offsets[i0][0]
        c_end = offsets[j0][1]
        if c_start < 0 or c_end <= c_start:
            return None, float("-inf")

        raw_cand = span.text[c_start:c_end]
        stripped = raw_cand.strip()
        if not stripped:
            return None, float("-inf")
        lead = len(raw_cand) - len(raw_cand.lstrip())
        c_start += lead
        c_end = c_start + len(stripped)
        c_start, c_end = _snap_numeric_boundary(span.text, c_start, c_end)
        cand_text = span.text[c_start:c_end]

        cand = ExtractedCandidate(
            text=cand_text,
            source_span_id=span.span_id,
            char_start=c_start,
            char_end=c_end,
            answerable_prob=prob,
        )
        return cand, prob + 0.05 * best_span_logit

    def _cache_span(self, key: Tuple[str, str, str], val: Optional[ExtractedCandidate]) -> None:
        self._span_cache[key] = val
        self._span_cache.move_to_end(key)
        while len(self._span_cache) > self._span_cache_max:
            self._span_cache.popitem(last=False)

    def _cache_score(self, key: Tuple[str, str, str], val: float) -> None:
        self._score_cache[key] = val
        self._score_cache.move_to_end(key)
        while len(self._score_cache) > self._score_cache_max:
            self._score_cache.popitem(last=False)

    def _score_and_cache_span(self, query: str, span: EvidenceSpan) -> float:
        key = (query, span.span_id, span.text)
        hit = self._score_cache.get(key)
        if hit is not None:
            self._score_cache.move_to_end(key)
            return hit
        if not self._has_fused_rerank_span:
            score = self.score_pair(query, span.text)
            self._cache_score(key, score)
            return score
        ids, offsets, ctx_start = self.tok.encode_pair(
            query, span.text, Q_ID, CTX_ID, max_len=self.max_seq_len
        )
        n = len(ids)
        arr = self._u32_arr(ids)
        out_logit = ctypes.c_float(0.0)
        s_buf = (ctypes.c_float * n)()
        e_buf = (ctypes.c_float * n)()
        p_ans = ctypes.c_float(0.0)
        with self._lock:
            rc = self.lib.rb_cq_rerank_and_span(
                self._handle,
                arr,
                n,
                ctypes.byref(out_logit),
                s_buf,
                e_buf,
                ctypes.byref(p_ans),
            )
        if rc != 0:
            raise RuntimeError(f"rb_cq_rerank_and_span failed rc={rc}")
        cand, _ = self._decode_span_from_logits(
            span, offsets, ctx_start, n, s_buf, e_buf, float(p_ans.value)
        )
        self._cache_span(key, cand)
        score = float(out_logit.value)
        self._cache_score(key, score)
        return score

    def score_pair(self, query: str, text: str) -> float:
        ids, _, _ = self.tok.encode_pair(query, text, Q_ID, CTX_ID, max_len=self.max_seq_len)
        arr = self._u32_arr(ids)
        out = ctypes.c_float(0.0)
        with self._lock:
            rc = self.lib.rb_cq_rerank(self._handle, arr, len(ids), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"rb_cq_rerank failed rc={rc}")
        return float(out.value)

    def _score_spans(self, query: str, spans: Sequence[EvidenceSpan]) -> List[float]:
        """Scores for spans, batching the uncached ones into one native call."""
        scores: List[Optional[float]] = [None] * len(spans)
        pending: List[Tuple[int, Tuple[str, str, str], EvidenceSpan]] = []
        for i, sp in enumerate(spans):
            key = (query, sp.span_id, sp.text)
            hit = self._score_cache.get(key)
            if hit is not None:
                self._score_cache.move_to_end(key)
                scores[i] = hit
            else:
                pending.append((i, key, sp))
        if not pending:
            return [float(s) for s in scores]
        if self._has_fused_rerank_span and self._has_batch_fused:
            encoded = [
                self.tok.encode_pair(query, sp.text, Q_ID, CTX_ID, max_len=self.max_seq_len)
                for _, _, sp in pending
            ]
            lengths = [len(item[0]) for item in encoded]
            flat = [tok for item in encoded for tok in item[0]]
            total = len(flat)
            ids_arr = (ctypes.c_uint32 * total)(*flat) if total else (ctypes.c_uint32 * 1)()
            len_arr = (ctypes.c_uint32 * len(lengths))(*lengths)
            out_logits = (ctypes.c_float * len(pending))()
            out_start = (ctypes.c_float * total)()
            out_end = (ctypes.c_float * total)()
            out_ans = (ctypes.c_float * len(pending))()
            with self._lock:
                rc = self.lib.rb_cq_rerank_and_span_batch(
                    self._handle,
                    ids_arr,
                    len_arr,
                    len(pending),
                    out_logits,
                    out_start,
                    out_end,
                    out_ans,
                )
            if rc != 0:
                raise RuntimeError(f"rb_cq_rerank_and_span_batch failed rc={rc}")
            off = 0
            for j, (i, key, key_span) in enumerate(pending):
                ids, offsets, ctx_start = encoded[j]
                n = lengths[j]
                s_buf = [out_start[off + t] for t in range(n)]
                e_buf = [out_end[off + t] for t in range(n)]
                cand, _ = self._decode_span_from_logits(
                    key_span, offsets, ctx_start, n, s_buf, e_buf, float(out_ans[j])
                )
                score = float(out_logits[j])
                self._cache_span(key, cand)
                self._cache_score(key, score)
                scores[i] = score
                off += n
            return [float(s) for s in scores]
        if self._has_batch_rerank:
            encoded = [
                self.tok.encode_pair(query, sp.text, Q_ID, CTX_ID, max_len=self.max_seq_len)[0]
                for _, _, sp in pending
            ]
            lengths = [len(ids) for ids in encoded]
            flat = [tok for ids in encoded for tok in ids]
            ids_arr = (ctypes.c_uint32 * len(flat))(*flat)
            len_arr = (ctypes.c_uint32 * len(lengths))(*lengths)
            out_logits = (ctypes.c_float * len(pending))()
            with self._lock:
                rc = self.lib.rb_cq_rerank_batch(
                    self._handle, ids_arr, len_arr, len(pending), out_logits
                )
            if rc != 0:
                raise RuntimeError(f"rb_cq_rerank_batch failed rc={rc}")
            for j, (i, key, _sp) in enumerate(pending):
                score = float(out_logits[j])
                self._cache_score(key, score)
                scores[i] = score
            return [float(s) for s in scores]
        for i, _key, sp in pending:
            scores[i] = self._score_and_cache_span(query, sp)
        return [float(s) for s in scores]

    def rerank(self, query: str, spans: Sequence[EvidenceSpan], top_k: int = 5) -> List[RankedSpan]:
        if not spans:
            return []
        if len(spans) > self.prefilter_threshold:
            k_neural = max(self.prefilter_max_candidates, min(6, top_k)) if top_k > 5 else self.prefilter_max_candidates
            shortlist, remainder = bm25_prefilter_spans(query, spans, max_candidates=k_neural)
        else:
            shortlist, remainder = list(spans), []

        scores = self._score_spans(query, shortlist)
        scored = [RankedSpan(span=sp, rerank_score=score)
                  for sp, score in zip(shortlist, scores)]
        scored.sort(key=lambda r: r.rerank_score, reverse=True)

        if remainder and len(scored) < top_k:
            floor_score = min(r.rerank_score for r in scored) - 1.0 if scored else -5.0
            for idx, sp in enumerate(remainder[: top_k - len(scored)]):
                scored.append(RankedSpan(span=sp, rerank_score=floor_score - 0.01 * (idx + 1)))
        return scored[:top_k]

    # -- Head 2: SpanExtractor protocol -------------------------------------
    def extract_candidates(
        self, query: str, ranked: Sequence[RankedSpan]
    ) -> List[Tuple[RankedSpan, ExtractedCandidate]]:
        if not ranked:
            return []
        has_positive = any(item.rerank_score >= 0.0 for item in ranked)
        top_rr = max(item.rerank_score for item in ranked)
        results: List[Tuple[RankedSpan, ExtractedCandidate]] = []

        for idx, item in enumerate(ranked):
            # Skip clearly negative-rerank noise spans once positive candidates exist
            if has_positive and item.rerank_score < 0.0:
                continue
            # Also skip far-below-top uncached spans to keep latency bounded
            key = (query, item.span.span_id, item.span.text)
            if key in self._span_cache:
                cand = self._span_cache[key]
                self._span_cache.move_to_end(key)
                if cand is not None:
                    results.append((item, cand))
                continue
            if has_positive and idx >= 2 and item.rerank_score < top_rr - 3.0:
                continue

            ids, offsets, ctx_start = self.tok.encode_pair(
                query, item.span.text, Q_ID, CTX_ID, max_len=self.max_seq_len
            )
            n = len(ids)
            arr = self._u32_arr(ids)
            s_buf = (ctypes.c_float * n)()
            e_buf = (ctypes.c_float * n)()
            p_ans = ctypes.c_float(0.0)
            with self._lock:
                rc = self.lib.rb_cq_span(self._handle, arr, n, s_buf, e_buf, ctypes.byref(p_ans))
            if rc != 0:
                raise RuntimeError(f"rb_cq_span failed rc={rc}")

            cand, _ = self._decode_span_from_logits(
                item.span, offsets, ctx_start, n, s_buf, e_buf, float(p_ans.value)
            )
            self._cache_span(key, cand)
            if cand is not None:
                results.append((item, cand))
        return results

    def extract(self, query: str, ranked: Sequence[RankedSpan]) -> Optional[ExtractedCandidate]:
        cands = self.extract_candidates(query, ranked)
        if not cands:
            return None
        best_r, best_c = max(
            cands,
            key=lambda rc: (rc[1].answerable_prob + 0.15 * rc[0].rerank_score, rc[0].rerank_score),
        )
        del best_r
        return best_c

    # -- Head 3: Description-conditioned tool routing -----------------------
    def embed_tool_text(self, text: str, prefix_id: int = TOOL_ID) -> List[float]:
        if self._is_hf_tokenizer:
            ids = self.tok.encode_tool_input(text, max_len=self.max_seq_len)
        else:
            ids_raw, _ = self.tok.encode_with_offsets(text, max_tokens=self.max_seq_len - 3)
            ids = [CLS_ID, prefix_id, *ids_raw, SEP_ID]
        arr = self._u32_arr(ids)
        buf = (ctypes.c_float * self.d_model)()
        with self._lock:
            rc = self.lib.rb_cq_tool_embed(self._handle, arr, len(ids), buf, self.d_model)
        if rc != 0:
            raise RuntimeError(f"rb_cq_tool_embed failed rc={rc}")
        return [float(buf[i]) for i in range(self.d_model)]

    def route_tool(self, query: str, tool_descriptions: Sequence[str]) -> Tuple[int, List[float]]:
        if not tool_descriptions:
            return -1, []
        q_emb = self.embed_tool_text(query, prefix_id=Q_ID)
        scores: List[float] = []
        for desc in tool_descriptions:
            t_emb = self.embed_tool_text(desc, prefix_id=TOOL_ID)
            scores.append(sum(a * b for a, b in zip(q_emb, t_emb)))
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        return best_idx, scores

    # -- Head 4: GroundingVerifier protocol ---------------------------------
    def verify_nli(self, evidence: str, claim: str) -> Tuple[float, float, float]:
        ids, _, _ = self.tok.encode_pair(
            evidence, claim, CTX_ID, CLAIM_ID, max_len=self.max_seq_len
        )
        arr = self._u32_arr(ids)
        probs = (ctypes.c_float * 3)()
        with self._lock:
            rc = self.lib.rb_cq_nli(self._handle, arr, len(ids), probs)
        if rc != 0:
            raise RuntimeError(f"rb_cq_nli failed rc={rc}")
        return float(probs[0]), float(probs[1]), float(probs[2])

    def verify_nli_grounded(self, evidence: str, claim: str) -> Tuple[float, float, float, Optional[str]]:
        p_ent, p_con, p_ins = self.verify_nli(evidence, claim)
        return verify_nli_deterministic_override(evidence, claim, p_ent, p_con, p_ins)

    def verify(
        self,
        query: str,
        candidate: Optional[ExtractedCandidate],
        ranked: Sequence[RankedSpan],
    ) -> VerificationVerdict:
        # 1. Hard deterministic copy-span, numeric, and negation-polarity floor.
        floor = self._copy_floor.verify(query, candidate, ranked)
        if not floor.accepted or candidate is None:
            return floor

        # 2. Cross-encoder rerank relevance floor: a negative logit means the
        # reranker judged the cited span irrelevant to the query.
        ranked_item = next(
            (r for r in ranked if r.span.span_id == candidate.source_span_id),
            None,
        )
        if ranked_item is None:
            return floor
        if ranked_item.rerank_score < 0.0:
            return VerificationVerdict(
                accepted=False,
                label="insufficient",
                confidence=0.0,
                abstain_reason="low_rerank_score",
            )

        # 3. Calibrated neural NLI verification over the focused sentence window
        # around the extracted span (keeps long-chunk NLI fast and focused).
        # Bare value phrases (e.g. "$185.00" or "250 requests per minute") lack
        # a finite verb for NLI hypothesis scoring, so when a short phrase falls
        # short on direct NLI we also check its enclosing verbatim clause while
        # still rejecting contradictions on either check.
        src = ranked_item.span
        premise = _enclosing_sentence_window(src.text, candidate.char_start, candidate.char_end)
        clause = _enclosing_clause(src.text, candidate.char_start, candidate.char_end)
        # For bare value phrases (e.g. "$185.00", "DELTA-9472", "250 requests per minute"),
        # verify the enclosing verbatim clause directly when available to avoid
        # paying two NLI forward passes on a predicate-less noun phrase.
        use_clause_first = (
            bool(clause)
            and clause != candidate.text
            and len(candidate.text.split()) <= 5
            and len(clause.split()) >= 3
        )
        primary_hyp = clause if use_clause_first else candidate.text
        p_ent, p_con, p_ins = self.verify_nli(premise, primary_hyp)
        if p_con > p_ent and p_con >= 0.5:
            return VerificationVerdict(
                accepted=False,
                label="contradicts",
                confidence=p_con,
                abstain_reason="nli_contradicts",
            )
        if p_ent < self.nli_entail_min and primary_hyp != candidate.text:
            c_ent, c_con, c_ins = self.verify_nli(premise, candidate.text)
            if c_con > c_ent and c_con >= 0.5:
                return VerificationVerdict(
                    accepted=False,
                    label="contradicts",
                    confidence=c_con,
                    abstain_reason="nli_contradicts",
                )
            if c_ent > p_ent:
                p_ent, p_con, p_ins = c_ent, c_con, c_ins
        elif p_ent < self.nli_entail_min and clause and clause != primary_hyp and len(candidate.text.split()) <= 6:
            c_ent, c_con, c_ins = self.verify_nli(premise, clause)
            if c_con > c_ent and c_con >= 0.5:
                return VerificationVerdict(
                    accepted=False,
                    label="contradicts",
                    confidence=c_con,
                    abstain_reason="nli_contradicts",
                )
            if c_ent > p_ent:
                p_ent, p_con, p_ins = c_ent, c_con, c_ins
        if p_ent < self.nli_entail_min:
            return VerificationVerdict(
                accepted=False,
                label="insufficient",
                confidence=p_ins,
                abstain_reason="nli_insufficient",
            )
        return VerificationVerdict(
            accepted=True,
            label="entails",
            confidence=p_ent,
            abstain_reason=None,
        )


def _snap_numeric_boundary(text: str, c_start: int, c_end: int) -> Tuple[int, int]:
    """Expand a span boundary if subword tokenization split a number/currency token."""
    n = len(text)
    if c_start < 0 or c_end <= c_start or c_end > n:
        return c_start, c_end

    # Extend right across decimal/thousands continuations (e.g. "$185" -> "$185.00")
    while c_end < n and text[c_end - 1].isdigit():
        if text[c_end].isdigit():
            c_end += 1
        elif text[c_end] in ".," and c_end + 1 < n and text[c_end + 1].isdigit():
            c_end += 2
        else:
            break

    # Extend left across split number prefixes and leading currency symbol
    while c_start > 0 and text[c_start].isdigit():
        if text[c_start - 1].isdigit():
            c_start -= 1
        elif text[c_start - 1] in ".," and c_start >= 2 and text[c_start - 2].isdigit():
            c_start -= 2
        else:
            break
    if c_start > 0 and text[c_start].isdigit() and text[c_start - 1] in "$€£¥":
        c_start -= 1

    return c_start, c_end


def _enclosing_clause(text: str, c_start: int, c_end: int) -> str:
    """Return the verbatim clause enclosing [c_start, c_end] in `text`."""
    delims = ("\n", ";", "—", "--", "|", ". ", "! ", "? ")
    left = 0
    for d in delims:
        idx = text.rfind(d, 0, c_start)
        if idx >= 0:
            left = max(left, idx + len(d))
    right = len(text)
    for d in delims:
        idx = text.find(d, c_end)
        if idx >= 0:
            right = min(right, idx)
    sent = text[left:right].strip()
    # If the sentence has a leading adverbial/temporal prefix separated by ", "
    # (e.g. "Effective 2026, the API rate limit is updated to 250 requests per minute"),
    # prefer the main comma-clause containing the candidate when it has >= 4 words.
    comma_idx = text.rfind(", ", left, c_start)
    if comma_idx >= left:
        sub = text[comma_idx + 2 : right].strip()
        if len(sub.split()) >= 4:
            return sub
    return sent


def _infer_tokenizer_path(rbcq_path: Path, root: Path) -> Optional[Path]:
    env_tok = os.environ.get("REBAR_CQ_TOKENIZER", "").strip()
    if env_tok:
        p = Path(env_tok)
        if not p.is_absolute():
            p = root / p
        return p if p.exists() else None

    name = rbcq_path.name.lower()
    if "modernbert" in name:
        for cand in (
            rbcq_path.parent / "tokenizer.json",
            root / ".cache" / "modernbert-base" / "tokenizer.json",
        ):
            if cand.exists():
                return cand
        return None

    for cand in (
        rbcq_path.parent / "base_50m.bpe.json",
        *sorted(rbcq_path.parent.glob("*.bpe.json")),
        rbcq_path.parent / "tokenizer.json",
    ):
        if cand.exists():
            return cand
    return None


def load_default_cq_backend(
    repo_root: Optional[Path] = None,
    lib_path: Optional[Path] = None,
) -> Optional[CqCoreBackend]:
    """Load the active Rust CQ core backend from env or auto-discovered models.

    Checks `REBAR_CQ_MODEL` first (set to `"none"` / `"off"` / `"0"` to disable),
    then auto-discovers:
      1. `models/modernbert_4head/modernbert_4head_cq3.rbcq` (HF `tokenizers`)
      2. `models/modernbert_4head/modernbert_4head_cq2.rbcq` (HF `tokenizers`)
      3. `models/discriminative_core_gpu/base_50m_cq2.rbcq` (zero-dep ByteBPE)
      4. `models/discriminative_core_open80k/base_50m_cq2.rbcq`
      5. `models/discriminative_core/base_50m_cq2.rbcq`

    Returns a ready `CqCoreBackend` or `None` gracefully if unavailable.
    """
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT

    env_model = os.environ.get("REBAR_CQ_MODEL", "").strip()
    if env_model:
        if env_model.lower() in ("none", "off", "0", "false", "disabled"):
            return None
        model_path = Path(env_model)
        if not model_path.is_absolute():
            model_path = root / model_path
        if not model_path.exists():
            return None
        tok_path = _infer_tokenizer_path(model_path, root)
        if tok_path is None:
            return None
        try:
            return CqCoreBackend(model_path, tok_path, lib_path=lib_path)
        except Exception:
            _fell_back()
            return None

    candidates: Tuple[Tuple[Path, Path], ...] = (
        (
            root / "models" / "modernbert_4head" / "modernbert_4head_cq3.rbcq",
            root / ".cache" / "modernbert-base" / "tokenizer.json",
        ),
        (
            root / "models" / "modernbert_4head" / "modernbert_4head_cq2.rbcq",
            root / ".cache" / "modernbert-base" / "tokenizer.json",
        ),
        (
            root / "models" / "discriminative_core_gpu" / "base_50m_cq2.rbcq",
            root / "models" / "discriminative_core_gpu" / "base_50m.bpe.json",
        ),
        (
            root / "models" / "discriminative_core_open80k" / "base_50m_cq2.rbcq",
            root / "models" / "discriminative_core_open80k" / "base_50m.bpe.json",
        ),
        (
            root / "models" / "discriminative_core" / "base_50m_cq2.rbcq",
            root / "models" / "discriminative_core" / "base_50m.bpe.json",
        ),
    )

    for model_path, tok_path in candidates:
        if not (model_path.exists() and tok_path.exists()):
            continue
        try:
            return CqCoreBackend(model_path, tok_path, lib_path=lib_path)
        except Exception:
            _fell_back()
            continue
    return None


_CQ_SINGLETON_LOCK = threading.Lock()
_CQ_SINGLETON_INITIALIZED = False
_CQ_SINGLETON_BACKEND: Any = None


def get_cq_backend() -> Any:
    """Lazily load and return the process-wide CQ backend (or None if unavailable)."""
    global _CQ_SINGLETON_INITIALIZED, _CQ_SINGLETON_BACKEND
    if _CQ_SINGLETON_INITIALIZED:
        return _CQ_SINGLETON_BACKEND
    with _CQ_SINGLETON_LOCK:
        if not _CQ_SINGLETON_INITIALIZED:
            try:
                _CQ_SINGLETON_BACKEND = load_default_cq_backend()
            except Exception:
                _fell_back()
                _CQ_SINGLETON_BACKEND = None
            _CQ_SINGLETON_INITIALIZED = True
    return _CQ_SINGLETON_BACKEND


def set_cq_backend(backend: Any) -> None:
    """Override the process-wide CQ backend (for tests or custom wiring)."""
    global _CQ_SINGLETON_INITIALIZED, _CQ_SINGLETON_BACKEND
    with _CQ_SINGLETON_LOCK:
        _CQ_SINGLETON_BACKEND = backend
        _CQ_SINGLETON_INITIALIZED = True


def reset_cq_backend() -> None:
    """Reset the cached CQ backend so the next call re-runs auto-discovery."""
    global _CQ_SINGLETON_INITIALIZED, _CQ_SINGLETON_BACKEND
    with _CQ_SINGLETON_LOCK:
        _CQ_SINGLETON_BACKEND = None
        _CQ_SINGLETON_INITIALIZED = False
