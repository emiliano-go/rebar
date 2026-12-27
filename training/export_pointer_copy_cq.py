"""Export `PointerCopyGenHead` v2 (`pointer_copy_head_v2.pt`) to the
`RBCQ_PCG` binary format (`RBCQPCG1`) consumed directly by
`decoder-rs/src/pcg_decoder.rs` with zero PyTorch at inference time.

- Embeddings (`tok_emb`): CQ4 (`group_size=128`, Lloyd-Max + Walsh-Hadamard)
- Decoder body weights (`emb_in_proj`, `emb_out_proj`, `enc_proj`, self-attn,
  cross-attn, SwiGLU): CQ3 (`group_size=128`)
- RMSNorm gammas & `copy_gate` (weight + bias): FP32 (tiny: < 12 KB total)
- Shortlist: top `K=4096` token IDs for sparse LM head (~92% fewer rows)
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from model.pointer_copy_gen_head import PointerCopyConfig, PointerCopyGenHead
from training.export_cq_core import _write_cq, _write_f32

RBCQ_PCG_MAGIC = b"RBCQPCG1"
DEFAULT_IN = _REPO_ROOT / "models" / "pointer_copy_gen_head" / "pointer_copy_head_v2.pt"
DEFAULT_OUT = _REPO_ROOT / "models" / "pointer_copy_gen_head" / "pointer_copy_head_v2_cq3.rbcq"

#: Grammar/control strings whose tokens must survive shortlisting. Missing
#: any of these corrupts emitted calls (``<call>``/``</call>``/``<none>``),
#: argument indices (``@0``..``@15``) or literals (``true``/``false``).
CONTROL_SHORTLIST_STRINGS: tuple[str, ...] = (
    "<call>",
    "</call>",
    "<none>",
    *(f"@{i}" for i in range(16)),
    "true",
    "false",
    "null",
    "True",
    "False",
    "None",
    '"',
    "'",
    "`",
    "\\",
    " ",
    "\n",
    "\t",
    *tuple("()[]{}<>=:,;.-_/|@#$%&*+~^!?"),
)

#: Common schema keys and words. Function names and argument keys are copied
#: from the prompt, but keys the model spells itself (or a dotted name's parts)
#: still need their tokens in the shortlist.
SCHEMA_SHORTLIST_STRINGS: tuple[str, ...] = (
    "name",
    "arguments",
    "description",
    "parameters",
    "type",
    "properties",
    "required",
    "function",
    "functions",
    "query",
    "tool",
    "tools",
    "calls",
    "args",
    "id",
    "value",
    "values",
    "text",
    "title",
    "url",
    "path",
    "city",
    "location",
    "date",
    "price",
    "count",
    "limit",
    "offset",
    "language",
    "code",
    "data",
    "result",
    "error",
    "message",
    "role",
    "content",
    "of",
    "the",
    "a",
    "an",
    "in",
    "for",
    "to",
    "and",
    "or",
    "is",
    "with",
    "on",
    "by",
    "from",
    "at",
    "as",
    "be",
    "this",
    "that",
)


def _tokenizer_candidates() -> List[Path]:
    cands: List[Path] = []
    env = os.environ.get("REBAR_MODERNBERT_CACHE", "").strip()
    if env:
        p = Path(env)
        cands.extend([p / "tokenizer.json", p] if p.is_dir() else [p])
    cands.append(_REPO_ROOT / ".cache" / "modernbert-base" / "tokenizer.json")
    return cands


def load_shortlist_tokenizer(path: Optional[Path] = None):
    """Load the tokenizer used to resolve pinned shortlist strings."""
    from tokenizers import Tokenizer

    candidates = [Path(path)] if path is not None else _tokenizer_candidates()
    for cand in candidates:
        if cand.is_file():
            return Tokenizer.from_file(str(cand))
    raise FileNotFoundError(
        "tokenizer.json not found for shortlist pinning; pass --tokenizer or set "
        "REBAR_MODERNBERT_CACHE (or export with --shortlist-k >= vocab_size)"
    )


def pinned_shortlist_token_ids(
    tokenizer: Any,
    vocab_size: int,
    pinned_strings: Sequence[str] = CONTROL_SHORTLIST_STRINGS + SCHEMA_SHORTLIST_STRINGS,
) -> List[int]:
    """Token IDs reached by encoding every pinned string, in first-seen order."""
    seen = set()
    ids: List[int] = []
    for text in pinned_strings:
        enc = tokenizer.encode(text, add_special_tokens=False)
        for tid in getattr(enc, "ids", enc):
            tid = int(tid)
            if 0 <= tid < vocab_size and tid not in seen:
                seen.add(tid)
                ids.append(tid)
    return ids


def _embedding_norms(tok_emb: Any) -> np.ndarray:
    if isinstance(tok_emb, np.ndarray):
        return tok_emb.astype(np.float32, copy=False)
    return tok_emb.detach().cpu().float().norm(dim=-1).numpy()


def build_shortlist_ids(
    vocab_size: int,
    shortlist_k: int,
    tok_emb: Any,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    tokenizer: Any = None,
    pinned_strings: Sequence[str] = CONTROL_SHORTLIST_STRINGS + SCHEMA_SHORTLIST_STRINGS,
) -> List[int]:
    """Build deterministic top-K shortlist token IDs.

    Always includes special tokens (BOS, EOS, PAD), the tokens reached by
    `pinned_strings` (grammar controls, ``@0``..``@15``, literals, punctuation
    and common schema keys), and low-ID ASCII/common BPE tokens (0..255), then
    ranks the remaining vocabulary by L2 norm of the learned embedding vector
    (a strong proxy for token usage frequency when training data frequencies
    aren't stored in the checkpoint).

    A `shortlist_k` at or above `vocab_size` exports the full vocabulary and
    needs no tokenizer.
    """
    k = max(256, min(int(shortlist_k), int(vocab_size)))
    if k >= vocab_size:
        return list(range(vocab_size))
    seen = set()
    ids: List[int] = []

    for tid in (bos_id, eos_id, pad_id):
        if 0 <= tid < vocab_size and tid not in seen:
            seen.add(tid)
            ids.append(tid)

    if pinned_strings:
        if tokenizer is None:
            raise ValueError(
                "shortlist pinning needs a tokenizer; pass one or export the "
                "full vocabulary"
            )
        for tid in pinned_shortlist_token_ids(tokenizer, vocab_size, pinned_strings):
            if tid not in seen:
                seen.add(tid)
                ids.append(tid)
        if len(ids) > k:
            raise ValueError(
                f"{len(ids)} pinned tokens do not fit in shortlist_k={k}"
            )

    # ModernBERT BPE puts common ASCII / punctuation / byte tokens in low IDs
    for tid in range(min(512, vocab_size)):
        if len(ids) >= k:
            break
        if tid not in seen:
            seen.add(tid)
            ids.append(tid)

    if len(ids) < k:
        norms = _embedding_norms(tok_emb)
        order = np.argsort(-norms, kind="stable")
        for tid in order:
            tid_i = int(tid)
            if tid_i not in seen:
                seen.add(tid_i)
                ids.append(tid_i)
                if len(ids) >= k:
                    break

    return ids


def export_pointer_copy_rbcq(
    ckpt_path: Path = DEFAULT_IN,
    out_path: Path = DEFAULT_OUT,
    emb_bits: int = 4,
    body_bits: int = 3,
    shortlist_k: int = 4096,
    tokenizer_path: Optional[Path] = None,
) -> int:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg_dict = ck.get("config") or {}
    cfg = PointerCopyConfig(**cfg_dict)
    model = PointerCopyGenHead(cfg)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()

    tokenizer = None
    if int(shortlist_k) < int(cfg.vocab_size):
        tokenizer = load_shortlist_tokenizer(tokenizer_path)
    shortlist_ids = build_shortlist_ids(
        vocab_size=cfg.vocab_size,
        shortlist_k=shortlist_k,
        tok_emb=model.tok_emb.weight,
        bos_id=cfg.bos_token_id,
        eos_id=cfg.eos_token_id,
        pad_id=cfg.pad_token_id,
        tokenizer=tokenizer,
    )

    header = {
        "vocab_size": int(cfg.vocab_size),
        "enc_dim": int(cfg.enc_dim),
        "d_model": int(cfg.d_model),
        "d_emb": int(cfg.d_emb),
        "n_layers": int(cfg.n_layers),
        "n_heads": int(cfg.n_heads),
        "d_ff": int(cfg.d_ff),
        "max_seq_len": int(cfg.max_seq_len),
        "bos_token_id": int(cfg.bos_token_id),
        "eos_token_id": int(cfg.eos_token_id),
        "pad_token_id": int(cfg.pad_token_id),
        "prompt_style": str(getattr(cfg, "prompt_style", "task")),
        "emb_bits": int(emb_bits),
        "body_bits": int(body_bits),
        "shortlist_k": len(shortlist_ids),
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(RBCQ_PCG_MAGIC)
        fh.write(struct.pack("<I", len(header_bytes)))
        fh.write(header_bytes)

        # Shortlist token IDs (little-endian u32 array)
        fh.write(np.asarray(shortlist_ids, dtype="<u4").tobytes())

        # 1. Factorized tied token embedding (CQ4) + projections (CQ3)
        _write_cq(fh, model.tok_emb.weight, emb_bits)
        _write_cq(fh, model.emb_in_proj.weight, body_bits)
        _write_cq(fh, model.emb_out_proj.weight, body_bits)

        # 2. Encoder projection (CQ3) + norm (FP32)
        _write_cq(fh, model.enc_proj.weight, body_bits)
        _write_f32(fh, model.enc_norm.weight)

        # 3. Decoder layers
        for layer in model.layers:
            _write_f32(fh, layer.norm1.weight)
            _write_cq(fh, layer.self_attn.qkv.weight, body_bits)
            _write_cq(fh, layer.self_attn.out_proj.weight, body_bits)
            _write_f32(fh, layer.norm2.weight)
            _write_cq(fh, layer.cross_attn.q_proj.weight, body_bits)
            _write_cq(fh, layer.cross_attn.k_proj.weight, body_bits)
            _write_cq(fh, layer.cross_attn.v_proj.weight, body_bits)
            _write_cq(fh, layer.cross_attn.out_proj.weight, body_bits)
            _write_f32(fh, layer.norm3.weight)
            _write_cq(fh, layer.ffn.w_gate.weight, body_bits)
            _write_cq(fh, layer.ffn.w_up.weight, body_bits)
            _write_cq(fh, layer.ffn.w_down.weight, body_bits)

        # 4. Final norm (FP32) + copy gate (FP32 weight & bias)
        _write_f32(fh, model.final_norm.weight)
        _write_f32(fh, model.copy_gate.weight)
        _write_f32(fh, model.copy_gate.bias)

    return out_path.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out", dest="out_path", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--emb-bits", type=int, default=4)
    ap.add_argument("--body-bits", type=int, default=3)
    ap.add_argument("--shortlist-k", type=int, default=4096)
    ap.add_argument("--tokenizer", type=Path, default=None,
                    help="tokenizer.json used to pin control/schema tokens "
                         "(auto-discovered under .cache/modernbert-base)")
    args = ap.parse_args()

    nbytes = export_pointer_copy_rbcq(
        ckpt_path=args.in_path,
        out_path=args.out_path,
        emb_bits=args.emb_bits,
        body_bits=args.body_bits,
        shortlist_k=args.shortlist_k,
        tokenizer_path=args.tokenizer,
    )
    print(f"Exported {args.out_path}: {nbytes:,} bytes ({nbytes / (1024 * 1024):.2f} MiB)")


if __name__ == "__main__":
    main()
