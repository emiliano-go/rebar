"""Lazy-loading runtime wrapper for PointerCopyGenHead v2.

Provides grounded natural-language realization of verified spans with:
- Lazy initialization on first call (zero import/load cost at server startup)
- KV-cached greedy decoding (`use_cache=True`)
- Hard numeric grounding via `AllowedNumTrie` (0.00% numeric hallucination)
- Post-generation verified-span preservation check with clean `None` fallback
- Non-loading `pointer_copy_status()` for `/health` and `/v1/rebar/capabilities`
"""

from __future__ import annotations

import os
import re
import threading
import ctypes
import json
import struct
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT_PATH = _REPO_ROOT / "models" / "pointer_copy_gen_head" / "pointer_copy_head_v2.pt"
DEFAULT_RBCQ_PATH = _REPO_ROOT / "models" / "pointer_copy_gen_head" / "pointer_copy_head_v2_cq3.rbcq"
DEFAULT_SO_PATH = _REPO_ROOT / "decoder-rs" / "target" / "release" / "librebar_decoder.so"
DEFAULT_CACHE_DIR = _REPO_ROOT / ".cache" / "modernbert-base"
DEFAULT_4HEAD_CKPT = _REPO_ROOT / "models" / "modernbert_4head" / "modernbert_4head.pt"
DEFAULT_ENCODER_RBCQ = (
    _REPO_ROOT / "models" / "modernbert_4head" / "modernbert_4head_cq3.rbcq"
)

_NUM_SPAN_RE = re.compile(r"\d+(?:[.,]\d+)*")

_ELI5_RE = re.compile(
    r"\b(?:explain\s+like\s+i'?m\s+(?:five|5)|eli5|in\s+simple\s+terms|plain\s+english|simply\s+put)\b",
    re.I,
)
_NOTE_RE = re.compile(
    r"\b(?:draft\s+a\s+note|quick\s+note|write\s+a\s+note|short\s+note|draft\s+an?\s+email|email)\b",
    re.I,
)
_VERIFY_RE = re.compile(
    r"^(?:is|are|was|were|did|does|do|has|have|had|can|could|should|will|would)\b|\b(?:verify|true\s+or\s+false)\b",
    re.I,
)
_REALIZE_TRIGGER_RE = re.compile(
    r"\b(?:explain\s+like\s+i'?m\s+(?:five|5)|eli5|in\s+simple\s+terms|plain\s+english|simply\s+put"
    r"|draft\s+a\s+note|quick\s+note|write\s+a\s+note|short\s+note|draft\s+an?\s+email|email"
    r"|in\s+natural\s+(?:language|terms|words)|natural\s+sentence|rephrase)\b",
    re.I,
)


def _env_enabled() -> bool:
    raw = os.environ.get("REBAR_GEN_HEAD", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _ckpt_path() -> Path:
    override = os.environ.get("REBAR_GEN_HEAD_CKPT", "").strip()
    return Path(override) if override else DEFAULT_CKPT_PATH


def _rbcq_path() -> Path:
    override = os.environ.get("REBAR_GEN_HEAD_RBCQ", "").strip()
    return Path(override) if override else DEFAULT_RBCQ_PATH


def _so_path() -> Path:
    override = os.environ.get("REBAR_DECODER_SO", "").strip()
    return Path(override) if override else DEFAULT_SO_PATH


def _cache_dir() -> Path:
    override = os.environ.get("REBAR_MODERNBERT_CACHE", "").strip()
    return Path(override) if override else DEFAULT_CACHE_DIR


def _four_head_ckpt() -> Path:
    override = os.environ.get("REBAR_MODERNBERT_4HEAD_CKPT", "").strip()
    return Path(override) if override else DEFAULT_4HEAD_CKPT


def _encoder_rbcq_path() -> Path:
    override = os.environ.get("REBAR_GEN_HEAD_ENCODER_RBCQ", "").strip()
    return Path(override) if override else DEFAULT_ENCODER_RBCQ


def _numeric_piece_table(tokenizer: Any) -> tuple[list[int], list[int], bytes]:
    """Token IDs and joined pieces that can participate in a numeric span."""
    tok = getattr(tokenizer, "_tok", tokenizer)
    vocab = int(tok.get_vocab_size(True))
    ids: list[int] = []
    offsets: list[int] = [0]
    blob = bytearray()
    for tid in range(vocab):
        piece = tok.decode([tid], skip_special_tokens=False)
        if any(ch.isdigit() for ch in piece) or any(ch in ".," for ch in piece):
            raw = piece.encode("utf-8")
            ids.append(tid)
            blob.extend(raw)
            offsets.append(len(blob))
    return ids, offsets, bytes(blob)


def _rbcq_prompt_style(path: Path) -> str:
    """Read the optional prompt-style tag from an RBCQPCG1 header."""
    try:
        with path.open("rb") as fh:
            magic = fh.read(8)
            if magic != b"RBCQPCG1":
                return "task"
            n = struct.unpack("<I", fh.read(4))[0]
            header = json.loads(fh.read(n).decode("utf-8"))
            return str(header.get("prompt_style") or "task")
    except Exception:
        return "task"


def detect_realization_task(query: str) -> str:
    """Auto-detect grounded realization task from a user query."""
    q = (query or "").strip()
    if _ELI5_RE.search(q):
        return "ELI5"
    if _NOTE_RE.search(q):
        return "NOTE"
    if _VERIFY_RE.search(q):
        return "VERIFY"
    return "ANSWER"


def wants_pointer_copy_realization(query: str) -> bool:
    """Return True when the query explicitly asks for ELI5 / note / natural realization."""
    return bool(_REALIZE_TRIGGER_RE.search(query or ""))


class _PointerCopyRuntime:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._failed = False
        self._device: Optional[str] = None
        self._tokenizer: Any = None
        self._encoder: Any = None
        self._head: Any = None
        self._vocab_num_idx: Any = None
        self._rust: Optional[dict[str, Any]] = None
        self._backend: str = "none"
        self._prompt_style: str = "task"

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> Optional[str]:
        return self._device

    def _load_rust(self) -> bool:
        """Load the CQ encoder + PCG generator without importing torch."""
        tokenizer_path = _cache_dir() / "tokenizer.json"
        encoder_path = _encoder_rbcq_path()
        if not tokenizer_path.is_file() or not encoder_path.is_file():
            return False
        from organ.cq_core_backend import CqCoreBackend

        so = _so_path()
        lib = ctypes.CDLL(str(so))
        lib.rb_pcg_load.argtypes = [ctypes.c_char_p]
        lib.rb_pcg_load.restype = ctypes.c_void_p
        lib.rb_pcg_free.argtypes = [ctypes.c_void_p]
        lib.rb_pcg_free.restype = None
        lib.rb_pcg_generate.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.rb_pcg_generate.restype = ctypes.c_int32
        lib.rb_pcg_generate_masked.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.rb_pcg_generate_masked.restype = ctypes.c_int32
        ptr = lib.rb_pcg_load(str(_rbcq_path()).encode("utf-8"))
        if not ptr:
            raise RuntimeError("rb_pcg_load failed")
        encoder = CqCoreBackend(encoder_path, tokenizer_path, lib_path=so)
        self._rust = {
            "lib": lib,
            "ptr": ptr,
            "encoder": encoder,
            "tokenizer": encoder.tok,
            "num_pieces": _numeric_piece_table(encoder.tok),
        }
        self._backend = "rust_cq"
        self._prompt_style = _rbcq_prompt_style(_rbcq_path())
        self._device = "rust_cq"
        return True

    def ensure_loaded(self) -> bool:
        if self._loaded:
            return True
        if self._failed or not _env_enabled():
            return False
        with self._lock:
            if self._loaded:
                return True
            if self._failed or not _env_enabled():
                return False
            ckpt = _ckpt_path()
            cache = _cache_dir()
            preferred = os.environ.get("REBAR_GEN_HEAD_BACKEND", "auto").strip().lower()
            if preferred not in ("torch", "pytorch"):
                try:
                    if _rbcq_path().is_file() and _so_path().is_file():
                        if self._load_rust():
                            self._loaded = True
                            return True
                except Exception:
                    self._rust = None
                    self._backend = "none"
                    self._device = None
            if preferred in ("rust", "rust_cq"):
                self._failed = True
                return False
            if not ckpt.is_file() or not cache.is_dir():
                self._failed = True
                return False
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer

                from model.pointer_copy_gen_head import (
                    PointerCopyConfig,
                    PointerCopyGenHead,
                    VocabNumericIndex,
                )

                dev_override = os.environ.get("REBAR_GEN_HEAD_DEVICE", "").strip()
                if dev_override:
                    device = torch.device(dev_override)
                else:
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

                tokenizer = AutoTokenizer.from_pretrained(str(cache))
                encoder = AutoModel.from_pretrained(
                    str(cache),
                    attn_implementation="sdpa",
                    use_kernels=False,
                )
                four_head = _four_head_ckpt()
                if four_head.is_file():
                    ck4 = torch.load(str(four_head), map_location="cpu", weights_only=False)
                    sd4 = ck4.get("model_state_dict", ck4.get("state_dict", ck4)) if isinstance(ck4, dict) else ck4
                    enc_sd = {k[len("encoder."):]: v for k, v in sd4.items() if k.startswith("encoder.")}
                    if enc_sd:
                        encoder.load_state_dict(enc_sd, strict=False)
                encoder = encoder.to(device)
                encoder.eval()

                ck_head = torch.load(str(ckpt), map_location="cpu", weights_only=False)
                cfg_dict = ck_head.get("config") or {}
                cfg = PointerCopyConfig(**cfg_dict)
                self._prompt_style = getattr(cfg, "prompt_style", "task")
                head = PointerCopyGenHead(cfg)
                head.load_state_dict(ck_head["state_dict"], strict=True)
                head = head.to(device)
                head.eval()

                self._tokenizer = tokenizer
                self._encoder = encoder
                self._head = head
                self._vocab_num_idx = VocabNumericIndex.from_tokenizer(tokenizer)
                self._device = str(device)
                self._backend = "pytorch"
                self._loaded = True
                return True
            except Exception:
                self._failed = True
                return False

    def _realize_rust(self, src: str, max_new_tokens: int,
                      max_src_tokens: int = 158) -> Optional[str]:
        rust = self._rust
        if not rust:
            return None
        encoder = rust["encoder"]
        tokenizer = rust["tokenizer"]
        ids, _offsets = tokenizer.encode_with_offsets(
            src, max_tokens=max(8, int(max_src_tokens)))
        if not ids:
            return None
        ids = [int(getattr(tokenizer, "cls_id", 50281))] + list(ids) + [
            int(getattr(tokenizer, "sep_id", 50282))
        ]
        # PointerCopyGenHead was trained on ModernBERT's post-final-norm
        # `last_hidden_state`; `encode_unorm_states` is the pre-final-norm
        # tensor and has a much larger scale, so use `encode_states` here.
        states = encoder.encode_states(ids)
        t = len(ids)
        d = encoder.d_model
        if len(states) != t * d:
            raise RuntimeError("encoder state length mismatch")
        arr = (ctypes.c_float * (t * d))(*states)
        id_arr = (ctypes.c_uint32 * t)(*ids)
        n_new = max(8, int(max_new_tokens))
        out_ids = (ctypes.c_uint32 * n_new)()
        out_pc = (ctypes.c_float * n_new)()
        out_len = ctypes.c_size_t(0)
        piece_ids, piece_offsets, piece_blob = rust["num_pieces"]
        p_ids = (ctypes.c_uint32 * len(piece_ids))(*piece_ids)
        p_offs = (ctypes.c_uint32 * len(piece_offsets))(*piece_offsets)
        p_blob = ((ctypes.c_uint8 * len(piece_blob)).from_buffer_copy(piece_blob)
                  if piece_blob else None)
        numbers = _NUM_SPAN_RE.findall(src)
        n_blob = bytearray()
        n_offsets = [0]
        for num in numbers:
            n_blob.extend(num.encode("utf-8"))
            n_offsets.append(len(n_blob))
        n_offs = (ctypes.c_uint32 * len(n_offsets))(*n_offsets)
        n_blob_arr = ((ctypes.c_uint8 * len(n_blob)).from_buffer_copy(bytes(n_blob))
                      if n_blob else None)
        rc = rust["lib"].rb_pcg_generate_masked(
            rust["ptr"], arr, t, id_arr, None, n_new, 1,
            p_blob, len(piece_blob), p_offs, p_ids, len(piece_ids),
            n_blob_arr, len(n_blob), n_offs, len(numbers),
            out_ids, out_pc, ctypes.byref(out_len))
        if rc != 0:
            raise RuntimeError(f"rb_pcg_generate failed rc={rc}")
        tokens = [int(out_ids[i]) for i in range(out_len.value)]
        return tokenizer._tok.decode(tokens, skip_special_tokens=True).strip()

    def _realize_torch(self, src: str, max_new_tokens: int,
                       max_src_tokens: int = 160) -> Optional[str]:
        import torch
        from model.pointer_copy_gen_head import AllowedNumTrie

        device = torch.device(self._device or "cpu")
        enc_in = self._tokenizer(
            src,
            return_tensors="pt",
            truncation=True,
            max_length=max(8, int(max_src_tokens)),
        ).to(device)
        trie = AllowedNumTrie(self._vocab_num_idx, source_text=src)
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            enc_hidden = self._encoder(
                input_ids=enc_in["input_ids"],
                attention_mask=enc_in["attention_mask"],
            ).last_hidden_state
            gen = self._head.generate(
                enc_hidden=enc_hidden,
                src_input_ids=enc_in["input_ids"],
                src_attention_mask=enc_in["attention_mask"],
                max_new_tokens=max(8, int(max_new_tokens)),
                top_p=0.0,
                allowed_num_trie=trie,
                use_cache=True,
                repetition_penalty=(
                    1.2 if self._prompt_style == "style" else 1.0),
                no_repeat_ngram_size=(
                    3 if self._prompt_style == "style" else 0),
            )
        return self._tokenizer.decode(
            gen["token_ids"][0].tolist(), skip_special_tokens=True).strip()

    def realize(

        self,
        query: str,
        verified_span: str,
        evidence: str,
        task: Optional[str] = None,
        max_new_tokens: int = 48,
        style: Optional[str] = None,
    ) -> Optional[str]:
        span_clean = (verified_span or "").strip()
        if not span_clean:
            return None
        if not self.ensure_loaded():
            return None

        task_upper = (task or "").strip().upper()
        if not task_upper or task_upper == "AUTO":
            task_upper = detect_realization_task(query)
        if task_upper not in ("ANSWER", "VERIFY", "ELI5", "NOTE"):
            task_upper = "ANSWER"

        ev_limit = 700 if self._prompt_style == "style" else 420
        ev_clean = " ".join((evidence or span_clean).strip().split())[:ev_limit]
        q_clean = " ".join((query or "").strip().split())
        if self._prompt_style == "style":
            style_upper = (
                style or os.environ.get("REBAR_GEN_HEAD_STYLE", "")
            ).strip().upper()
            if not style_upper:
                if task_upper == "VERIFY":
                    style_upper = "BRIEF"
                elif task_upper == "NOTE":
                    style_upper = "BULLETS"
                else:
                    style_upper = "EXPLAIN"
            if style_upper not in ("BRIEF", "EXPLAIN", "BULLETS"):
                style_upper = "EXPLAIN"
            src = (
                f"[STYLE: {style_upper}] Question: {q_clean} "
                f"Verified: {span_clean} Evidence: {ev_clean}"
            )
        else:
            if task_upper == "VERIFY":
                src = f"[TASK: VERIFY] Claim: {q_clean} Verified: {span_clean} Evidence: {ev_clean}"
            else:
                src = f"[TASK: {task_upper}] Question: {q_clean} Verified: {span_clean} Evidence: {ev_clean}"

        try:
            if self._prompt_style == "style" and max_new_tokens <= 64:
                max_new_tokens = 160
            src_tokens = 320 if self._prompt_style == "style" else 158
            if self._backend == "rust_cq":
                text = self._realize_rust(src, max_new_tokens, src_tokens)
            else:
                text = self._realize_torch(src, max_new_tokens, src_tokens)
            if not text:
                return None

            # Hard post-generation verification: verified span must be preserved
            # and every generated number must appear in the source.
            if span_clean.lower() not in text.lower():
                return None
            src_nums = set(_NUM_SPAN_RE.findall(src))
            for num in _NUM_SPAN_RE.findall(text):
                if num not in src_nums:
                    return None
            return text
        except Exception:
            return None

    def generate_text(self, src: str, max_new_tokens: int = 160,
                      max_src_tokens: int = 240) -> Optional[str]:
        """Raw grounded generation for non-realization prompts (e.g. calls)."""
        if not (src or "").strip() or not self.ensure_loaded():
            return None
        try:
            if self._backend == "rust_cq":
                return self._realize_rust(src, max_new_tokens, max_src_tokens)
            return self._realize_torch(src, max_new_tokens, max_src_tokens)
        except Exception:
            return None


_RUNTIME = _PointerCopyRuntime()


def pointer_copy_status() -> dict[str, Any]:
    """Non-loading readiness dict for `/health` and `/v1/rebar/capabilities`."""
    enabled = _env_enabled()
    ckpt = _ckpt_path()
    rbcq = _rbcq_path()
    so = _so_path()
    cache = _cache_dir()
    ckpt_exists = ckpt.is_file()
    rbcq_exists = rbcq.is_file()
    so_exists = so.is_file()
    cache_exists = cache.is_dir()
    use_rust = bool(enabled and rbcq_exists and so_exists)
    backend = _RUNTIME._backend if _RUNTIME.loaded else ("rust_cq" if use_rust else "pytorch")
    return {
        "enabled": enabled,
        "ready": bool(enabled and (use_rust or ckpt_exists) and cache_exists),
        "loaded": _RUNTIME.loaded,
        "backend": backend,
        "zero_pytorch": backend == "rust_cq",
        "rbcq_path": str(rbcq),
        "rbcq_exists": rbcq_exists,
        "checkpoint": str(ckpt),
        "checkpoint_exists": ckpt_exists,
        "encoder_cache_exists": cache_exists,
        "device": _RUNTIME.device,
    }


def realize_with_pointer_copy(
    query: str,
    verified_span: str,
    evidence: str,
    task: Optional[str] = None,
    max_new_tokens: int = 48,
    style: Optional[str] = None,
) -> Optional[str]:
    """Realize a verified span into a grounded answer via PointerCopyGenHead.

    Long-form checkpoints (config/header ``prompt_style=style``) accept a
    ``style`` of BRIEF, EXPLAIN or BULLETS and emit a multi-sentence answer;
    v2 checkpoints keep the short ``[TASK: ...]`` prompt.
    Returns the realized string if available and verified, or `None` to signal
    a seamless fallback to deterministic copy-first formatting.
    """
    return _RUNTIME.realize(
        query=query,
        verified_span=verified_span,
        evidence=evidence,
        task=task,
        max_new_tokens=max_new_tokens,
        style=style,
    )


def generate_with_pointer_copy(
    src: str,
    max_new_tokens: int = 160,
    max_src_tokens: int = 240,
) -> Optional[str]:
    """Generate raw text from a PointerCopyGenHead prompt."""
    return _RUNTIME.generate_text(
        src=src,
        max_new_tokens=max_new_tokens,
        max_src_tokens=max_src_tokens,
    )
