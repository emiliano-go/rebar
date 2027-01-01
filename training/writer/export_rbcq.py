"""Export a `train_350m_writer.py` checkpoint (`enc` + `writer` state dicts)
into a compact CQ3/CQ4 quantized binary + JSON manifest.

- 2D linear/embedding weights in `writer` are quantized with CQ3 or CQ4
  (group_size=128, normalized Walsh-Hadamard transform, f16 group L2 norms,
  Lloyd-Max Gaussian codebook indices).
- 1D norms/biases in `writer` and all `enc` weights are stored as IEEE-754 f16.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
from typing import Any

import numpy as np
import torch

CQ_GROUP_SIZE = 128
INV_SQRT_128 = 1.0 / math.sqrt(128.0)

# Exact Lloyd-Max Gaussian codebooks (unscaled N(0, 1)), matching decoder-rs/src/cq.rs
CB_3_UNIT = np.array(
    [-2.1412479, -1.3337165, -0.7483983, -0.2377402, 0.2500446, 0.7555868, 1.3379826, 2.1476363],
    dtype=np.float32,
)
CB_4_UNIT = np.array(
    [
        -2.7099900, -2.0444556, -1.5947570, -1.2333362,
        -0.9222140, -0.6395374, -0.3726639, -0.1144507,
        0.1438063, 0.4039890, 0.6726934, 0.9614053,
        1.2755258, 1.6370588, 2.0844264, 2.7410141,
    ],
    dtype=np.float32,
)


def fwht_128_batch(x: np.ndarray) -> np.ndarray:
    """In-place-equivalent normalized Walsh-Hadamard transform along last axis (size 128)."""
    v = x.astype(np.float32, copy=True)
    h = 1
    while h < CQ_GROUP_SIZE:
        v = v.reshape(*x.shape[:-1], -1, 2, h)
        a = v[..., 0, :]
        b = v[..., 1, :]
        v = np.concatenate([a + b, a - b], axis=-1).reshape(x.shape)
        h <<= 1
    return (v * INV_SQRT_128).astype(np.float32, copy=False)


def _pack_3bit(idx: np.ndarray) -> bytes:
    """Pack uint8 indices (0..7) of shape (..., 128) into 48 bytes per group."""
    flat = idx.reshape(-1, 8).astype(np.uint32)
    b0 = (flat[:, 0] & 0x7) | ((flat[:, 1] & 0x7) << 3) | ((flat[:, 2] & 0x3) << 6)
    b1 = ((flat[:, 2] >> 2) & 0x1) | ((flat[:, 3] & 0x7) << 1) | ((flat[:, 4] & 0x7) << 4) | ((flat[:, 5] & 0x1) << 7)
    b2 = ((flat[:, 5] >> 1) & 0x3) | ((flat[:, 6] & 0x7) << 2) | ((flat[:, 7] & 0x7) << 5)
    packed = np.stack([b0, b1, b2], axis=-1).astype(np.uint8)
    return packed.tobytes()


def _pack_4bit(idx: np.ndarray) -> bytes:
    """Pack uint8 indices (0..15) of shape (..., 128) into 64 bytes per group."""
    flat = idx.reshape(-1, 2).astype(np.uint8)
    packed = (flat[:, 0] & 0xF) | ((flat[:, 1] & 0xF) << 4)
    return packed.tobytes()


def quantize_cq(weight: np.ndarray, bits: int) -> tuple[bytes, int]:
    """Quantize a 2D float matrix (rows, cols) into CQ3 or CQ4 bytes.

    Layout per row: [groups_per_row * f16 norms] + [groups_per_row * packed_group_bytes].
    """
    assert weight.ndim == 2, f"Expected 2D weight, got {weight.shape}"
    assert bits in (3, 4), f"Unsupported bits={bits}, expected 3 or 4"
    rows, cols = weight.shape
    groups = (cols + CQ_GROUP_SIZE - 1) // CQ_GROUP_SIZE
    pad_cols = groups * CQ_GROUP_SIZE
    if pad_cols > cols:
        w_pad = np.zeros((rows, pad_cols), dtype=np.float32)
        w_pad[:, :cols] = weight.astype(np.float32, copy=False)
    else:
        w_pad = weight.astype(np.float32, copy=False)

    w_grp = w_pad.reshape(rows * groups, CQ_GROUP_SIZE)
    norms = np.linalg.norm(w_grp, axis=-1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = w_grp / safe_norms
    rot = fwht_128_batch(unit)

    cb = (CB_3_UNIT if bits == 3 else CB_4_UNIT) * INV_SQRT_128
    # Nearest codebook entry
    dists = np.abs(rot[..., None] - cb[None, None, :])
    idx = np.argmin(dists, axis=-1).astype(np.uint8)

    norms_f16 = norms.reshape(rows, groups).astype(np.float16)
    idx_rows = idx.reshape(rows, groups, CQ_GROUP_SIZE)

    out = bytearray()
    for r in range(rows):
        out.extend(norms_f16[r].tobytes())
        out.extend(_pack_3bit(idx_rows[r]) if bits == 3 else _pack_4bit(idx_rows[r]))
    return bytes(out), groups


def export_checkpoint(ckpt_path: pathlib.Path, out_bin: pathlib.Path, out_manifest: pathlib.Path, bits: int = 3) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    enc_sd: dict[str, torch.Tensor] = ckpt["enc"]
    writer_sd: dict[str, torch.Tensor] = ckpt["writer"]

    tensors_meta: list[dict[str, Any]] = []
    offset = 0
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    with out_bin.open("wb") as f:
        # Magic header: RBCQ + version(u32=1) + bits(u32)
        header = struct.pack("<4sII", b"RBCQ", 1, bits)
        f.write(header)
        offset += len(header)

        for prefix, sd, allow_cq in (("enc", enc_sd, False), ("writer", writer_sd, True)):
            for name, tensor in sd.items():
                arr = tensor.detach().cpu().to(torch.float32).numpy()
                full_name = f"{prefix}.{name}"
                if allow_cq and arr.ndim == 2 and arr.shape[1] >= 64:
                    raw, groups = quantize_cq(arr, bits=bits)
                    dtype_str = f"cq{bits}"
                else:
                    raw = arr.astype(np.float16).tobytes()
                    groups = 0
                    dtype_str = "f16"
                f.write(raw)
                tensors_meta.append({
                    "name": full_name,
                    "dtype": dtype_str,
                    "shape": list(arr.shape),
                    "offset": offset,
                    "nbytes": len(raw),
                    "groups_per_row": groups,
                })
                offset += len(raw)

    manifest = {
        "format": "rbcq-v1",
        "bits": bits,
        "cq_group_size": CQ_GROUP_SIZE,
        "step": int(ckpt.get("step", 0)),
        "binary_file": out_bin.name,
        "total_bytes": offset,
        "tensors": tensors_meta,
    }
    out_manifest.write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Export train_350m_writer.py checkpoint to CQ3/CQ4 binary + JSON manifest")
    ap.add_argument("--ckpt", required=True, type=pathlib.Path)
    ap.add_argument("--out-bin", required=True, type=pathlib.Path)
    ap.add_argument("--out-manifest", type=pathlib.Path, default=None)
    ap.add_argument("--bits", type=int, choices=[3, 4], default=3)
    args = ap.parse_args()

    out_manifest = args.out_manifest or args.out_bin.with_suffix(".manifest.json")
    manifest = export_checkpoint(args.ckpt, args.out_bin, out_manifest, bits=args.bits)
    print(f"Exported {len(manifest['tensors'])} tensors ({manifest['total_bytes'] / (1024**2):.2f} MiB, cq{args.bits}) -> {args.out_bin}")


if __name__ == "__main__":
    main()
