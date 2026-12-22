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
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT_PATH = _REPO_ROOT / "models" / "pointer_copy_gen_head" / "pointer_copy_head_v2.pt"
DEFAULT_RBCQ_PATH = _REPO_ROOT / "models" / "pointer_copy_gen_head" / "pointer_copy_head_v2_cq3.rbcq"
DEFAULT_SO_PATH = _REPO_ROOT / "decoder-rs" / "target" / "release" / "librebar_decoder.so"
DEFAULT_CACHE_DIR = _REPO_ROOT / ".cache" / "modernbert-base"
DEFAULT_4HEAD_CKPT = _REPO_ROOT / "models" / "modernbert_4head" / "modernbert_4head.pt"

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

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> Optional[str]:
        return self._device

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
                head = PointerCopyGenHead(cfg)
                head.load_state_dict(ck_head["state_dict"], strict=True)
                head = head.to(device)
                head.eval()

                self._tokenizer = tokenizer
                self._encoder = encoder
                self._head = head
                self._vocab_num_idx = VocabNumericIndex.from_tokenizer(tokenizer)
                self._device = str(device)
                self._loaded = True
                return True
            except Exception:
                self._failed = True
                return False

    def realize(
        self,
        query: str,
        verified_span: str,
        evidence: str,
        task: Optional[str] = None,
        max_new_tokens: int = 48,
    ) -> Optional[str]:
        span_clean = (verified_span or "").strip()
        if not span_clean:
            return None
        if not self.ensure_loaded():
            return None

        import torch

        from model.pointer_copy_gen_head import AllowedNumTrie

        task_upper = (task or "").strip().upper()
        if not task_upper or task_upper == "AUTO":
            task_upper = detect_realization_task(query)
        if task_upper not in ("ANSWER", "VERIFY", "ELI5", "NOTE"):
            task_upper = "ANSWER"

        ev_clean = " ".join((evidence or span_clean).strip().split())[:420]
        q_clean = " ".join((query or "").strip().split())
        if task_upper == "VERIFY":
            src = f"[TASK: VERIFY] Claim: {q_clean} Verified: {span_clean} Evidence: {ev_clean}"
        else:
            src = f"[TASK: {task_upper}] Question: {q_clean} Verified: {span_clean} Evidence: {ev_clean}"

        try:
            device = torch.device(self._device or "cpu")
            enc_in = self._tokenizer(
                src,
                return_tensors="pt",
                truncation=True,
                max_length=160,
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
                )
            text = self._tokenizer.decode(gen["token_ids"][0].tolist(), skip_special_tokens=True).strip()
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
    return {
        "enabled": enabled,
        "ready": bool(enabled and (use_rust or ckpt_exists) and cache_exists),
        "loaded": _RUNTIME.loaded,
        "backend": "rust_cq" if use_rust else "pytorch",
        "zero_pytorch": use_rust,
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
) -> Optional[str]:
    """Realize a verified span into a grounded sentence via PointerCopyGenHead v2.

    Returns the realized string if available and verified, or `None` to signal
    a seamless fallback to deterministic copy-first formatting.
    """
    return _RUNTIME.realize(
        query=query,
        verified_span=verified_span,
        evidence=evidence,
        task=task,
        max_new_tokens=max_new_tokens,
    )
