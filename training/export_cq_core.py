"""Export `model.discriminative_core.DiscriminativeCore` to the MIT-licensed
`RBCQ1` binary format consumed directly by `decoder-rs/src/cq_encoder.rs`.

Zero proprietary containers: packs linear layers into exact Lloyd-Max +
Walsh-Hadamard CQ2/CQ3/CQ4 bytes (`group_size=128`) and stores tiny norms/heads
as little-endian FP32.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import BinaryIO, Tuple

import numpy as np
import torch

from model.discriminative_core import (
    CQ_GROUP_SIZE,
    DiscriminativeCore,
    _CQ_CODEBOOKS,
)

RBCQ_MAGIC = b"RBCQ1\x00\x00\x00"
KIND_F32 = 0
KIND_CQ2 = 1
KIND_CQ3 = 2
KIND_CQ4 = 3

_BITS_TO_KIND = {2: KIND_CQ2, 3: KIND_CQ3, 4: KIND_CQ4}


def _hadamard_np(n: int = CQ_GROUP_SIZE) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(n)).astype(np.float32)


_H128 = _hadamard_np(CQ_GROUP_SIZE)


def pack_cq_matrix_np(weights: np.ndarray, bits: int) -> Tuple[np.ndarray, bytes]:
    """Pack a 2D float32 array `[rows, cols]` into `(norms_u16, packed_bytes)`
    bit-compatible with `decoder-rs/src/cq.rs`.
    """
    assert weights.ndim == 2
    rows, cols = weights.shape
    groups_per_row = (cols + CQ_GROUP_SIZE - 1) // CQ_GROUP_SIZE
    padded_cols = groups_per_row * CQ_GROUP_SIZE

    w = weights.astype(np.float32, copy=False)
    if padded_cols != cols:
        w = np.pad(w, ((0, 0), (0, padded_cols - cols)), mode="constant")

    groups = w.reshape(rows * groups_per_row, CQ_GROUP_SIZE)
    rot = groups @ _H128  # [G, 128]
    norms = np.linalg.norm(rot, axis=-1, keepdims=True)
    inv_norms = np.where(norms > 1e-12, 1.0 / np.maximum(norms, 1e-12), 0.0)
    unit = rot * inv_norms

    norms_f16_u16 = norms.squeeze(-1).astype(np.float16).view(np.uint16)

    cb = np.asarray(_CQ_CODEBOOKS[bits], dtype=np.float32) / math.sqrt(CQ_GROUP_SIZE)
    # Vectorized nearest codebook index
    idx = np.argmin(np.abs(unit[:, :, None] - cb[None, None, :]), axis=-1).astype(np.uint8)

    if bits == 2:
        g4 = idx.reshape(-1, 4)
        packed = (g4[:, 0] | (g4[:, 1] << 2) | (g4[:, 2] << 4) | (g4[:, 3] << 6)).astype(np.uint8)
    elif bits == 3:
        g8 = idx.reshape(-1, 8).astype(np.uint32)
        v = (
            g8[:, 0]
            | (g8[:, 1] << 3)
            | (g8[:, 2] << 6)
            | (g8[:, 3] << 9)
            | (g8[:, 4] << 12)
            | (g8[:, 5] << 15)
            | (g8[:, 6] << 18)
            | (g8[:, 7] << 21)
        )
        b0 = (v & 0xFF).astype(np.uint8)
        b1 = ((v >> 8) & 0xFF).astype(np.uint8)
        b2 = ((v >> 16) & 0xFF).astype(np.uint8)
        packed = np.stack([b0, b1, b2], axis=-1).reshape(-1)
    elif bits == 4:
        g2 = idx.reshape(-1, 2)
        packed = (g2[:, 0] | (g2[:, 1] << 4)).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported CQ bits={bits}")

    return norms_f16_u16, packed.tobytes()


def _write_f32(fh: BinaryIO, t: torch.Tensor) -> None:
    arr = np.ascontiguousarray(t.detach().cpu().float().numpy())
    if arr.ndim == 1:
        rows, cols = 1, arr.shape[0]
    elif arr.ndim == 2:
        rows, cols = arr.shape
    else:
        raise ValueError(f"Expected 1D/2D tensor, got {arr.shape}")
    fh.write(struct.pack("<BII", KIND_F32, rows, cols))
    fh.write(arr.astype("<f4").tobytes())


def _write_cq(fh: BinaryIO, t: torch.Tensor, bits: int) -> None:
    arr = np.ascontiguousarray(t.detach().cpu().float().numpy())
    assert arr.ndim == 2
    rows, cols = arr.shape
    norms_u16, packed = pack_cq_matrix_np(arr, bits)
    fh.write(struct.pack("<BII", _BITS_TO_KIND[bits], rows, cols))
    fh.write(norms_u16.astype("<u2").tobytes())
    fh.write(packed)


def export_discriminative_core_rbcq(
    model: DiscriminativeCore,
    out_path: Path,
    body_bits: int = 2,
    emb_bits: int = 4,
) -> int:
    """Export `model` to `out_path` in `RBCQ1` format; returns written byte size."""
    cfg = model.cfg
    hidden_dim = model.layers[0].mlp.down.in_features
    header = {
        "vocab_size": int(cfg.vocab_size),
        "d_model": int(cfg.d_model),
        "n_layers": int(cfg.n_layers),
        "n_heads": int(cfg.n_heads),
        "hidden_dim": int(hidden_dim),
        "max_seq_len": int(cfg.max_seq_len),
        "rope_theta": float(cfg.rope_theta),
        "body_bits": int(body_bits),
        "emb_bits": int(emb_bits),
        "nli_temperature": float(model.nli_temperature.item()),
        "abstain_temperature": float(model.abstain_temperature.item()),
        "abstain_threshold": float(model.abstain_threshold.item()),
        "tool_logit_scale": float(model.tool_logit_scale.item()),
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(RBCQ_MAGIC)
        fh.write(struct.pack("<I", len(header_bytes)))
        fh.write(header_bytes)

        # 1. Embeddings (CQ4)
        _write_cq(fh, model.embed.weight, emb_bits)

        # 2. Encoder layers
        for layer in model.layers:
            _write_f32(fh, layer.norm1.weight)
            _write_cq(fh, layer.attn.qkv.weight, body_bits)
            _write_cq(fh, layer.attn.out.weight, body_bits)
            _write_f32(fh, layer.norm2.weight)
            _write_cq(fh, layer.mlp.gate_up.weight, body_bits)
            _write_cq(fh, layer.mlp.down.weight, body_bits)

        # 3. Final norm + attention pool
        _write_f32(fh, model.norm.weight)
        _write_f32(fh, model.pool_gate.weight)

        # 4. Rerank head
        _write_f32(fh, model.rerank_head[0].weight)
        _write_f32(fh, model.rerank_head[0].bias)
        _write_f32(fh, model.rerank_head[2].weight)
        _write_f32(fh, model.rerank_head[2].bias)

        # 5. Span head
        _write_f32(fh, model.span_start_end.weight)
        _write_f32(fh, model.span_start_end.bias)
        _write_f32(fh, model.span_answerable.weight)
        _write_f32(fh, model.span_answerable.bias)

        # 6. Tool projection head
        _write_f32(fh, model.tool_proj.weight)

        # 7. NLI head
        _write_f32(fh, model.nli_head[0].weight)
        _write_f32(fh, model.nli_head[0].bias)
        _write_f32(fh, model.nli_head[2].weight)
        _write_f32(fh, model.nli_head[2].bias)

    return out_path.stat().st_size
