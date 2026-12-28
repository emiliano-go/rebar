"""CQ2/CQ3 Vision Weight Export prototype for Rebar (`RBCQ1` format).

Exports a cached SigLIP / SigLIP2 vision backbone (`model.vision_model`) into
the MIT-licensed `RBCQ1` binary format using the exact Lloyd-Max + Walsh-Hadamard
CQ2/CQ3/CQ4 quantizer (`group_size=128`) from `training/export_cq_core.py`
and `decoder-rs/src/cq.rs`.

Measures exact FP32 vs CQ3 vs CQ2 disk footprint (MiB / MB), compression ratio,
and embedding cosine similarity retention against FP32.
"""
from __future__ import annotations

import argparse
import json
import struct
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from model.discriminative_core import cq_quantize_tensor
from training.export_cq_core import RBCQ_MAGIC, _write_cq, _write_f32


def vision_fp32_bytes(vision_model: torch.nn.Module) -> int:
    """Return exact raw FP32 weight + bias byte count of `vision_model`."""
    return sum(int(p.numel()) * 4 for p in vision_model.parameters())


def export_siglip_vision_rbcq(
    vision_model: torch.nn.Module,
    out_path: Path,
    body_bits: int = 3,
    emb_bits: int = 4,
    dense: bool = False,
) -> int:
    """Export SigLIP/SigLIP2 `vision_model` weights to `RBCQ1` format; returns bytes written."""
    vcfg = vision_model.config
    header = {
        "arch_siglip_vision": 1,
        "hidden_size": int(vcfg.hidden_size),
        "intermediate_size": int(vcfg.intermediate_size),
        "num_hidden_layers": int(vcfg.num_hidden_layers),
        "num_attention_heads": int(vcfg.num_attention_heads),
        "patch_size": int(vcfg.patch_size),
        "image_size": int(vcfg.image_size),
        "body_bits": int(body_bits),
        "emb_bits": int(emb_bits),
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    def write(fh, tensor, bits):
        if dense:
            _write_f32(fh, tensor)
        else:
            _write_cq(fh, tensor, bits)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(RBCQ_MAGIC)
        fh.write(struct.pack("<I", len(header_bytes)))
        fh.write(header_bytes)

        # 1. Patch & position embeddings (CQ4 by default, like token embeddings)
        emb = vision_model.embeddings
        patch_w = emb.patch_embedding.weight.detach().reshape(vcfg.hidden_size, -1)
        write(fh, patch_w, emb_bits)
        if emb.patch_embedding.bias is not None:
            _write_f32(fh, emb.patch_embedding.bias)
        write(fh, emb.position_embedding.weight, emb_bits)

        # 2. ViT encoder blocks
        for layer in vision_model.encoder.layers:
            _write_f32(fh, layer.layer_norm1.weight)
            _write_f32(fh, layer.layer_norm1.bias)
            for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                proj = getattr(layer.self_attn, proj_name)
                write(fh, proj.weight, body_bits)
                if proj.bias is not None:
                    _write_f32(fh, proj.bias)
            _write_f32(fh, layer.layer_norm2.weight)
            _write_f32(fh, layer.layer_norm2.bias)
            write(fh, layer.mlp.fc1.weight, body_bits)
            if layer.mlp.fc1.bias is not None:
                _write_f32(fh, layer.mlp.fc1.bias)
            write(fh, layer.mlp.fc2.weight, body_bits)
            if layer.mlp.fc2.bias is not None:
                _write_f32(fh, layer.mlp.fc2.bias)

        # 3. Post-layernorm & MAP attention pooling head
        _write_f32(fh, vision_model.post_layernorm.weight)
        _write_f32(fh, vision_model.post_layernorm.bias)

        head = getattr(vision_model, "head", None)
        if head is not None:
            _write_f32(fh, head.probe.reshape(-1))
            write(fh, head.attention.in_proj_weight, body_bits)
            if head.attention.in_proj_bias is not None:
                _write_f32(fh, head.attention.in_proj_bias)
            write(fh, head.attention.out_proj.weight, body_bits)
            if head.attention.out_proj.bias is not None:
                _write_f32(fh, head.attention.out_proj.bias)
            _write_f32(fh, head.layernorm.weight)
            _write_f32(fh, head.layernorm.bias)
            write(fh, head.mlp.fc1.weight, body_bits)
            if head.mlp.fc1.bias is not None:
                _write_f32(fh, head.mlp.fc1.bias)
            write(fh, head.mlp.fc2.weight, body_bits)
            if head.mlp.fc2.bias is not None:
                _write_f32(fh, head.mlp.fc2.bias)

    return out_path.stat().st_size


def _fake_quantize_vision_state(
    orig_sd: Dict[str, torch.Tensor],
    body_bits: int,
    emb_bits: int = 4,
) -> Dict[str, torch.Tensor]:
    """Apply straight-through Cactus CQ fake quantization to `vision_model` state dict."""
    q_sd: Dict[str, torch.Tensor] = {}
    for k, v in orig_sd.items():
        if "position_embedding" in k and v.ndim == 2:
            q_sd[k] = cq_quantize_tensor(v, bits=emb_bits)
        elif "patch_embedding.weight" in k and v.ndim == 4:
            flat = v.reshape(v.shape[0], -1)
            q_sd[k] = cq_quantize_tensor(flat, bits=emb_bits).reshape(v.shape)
        elif v.ndim == 2:
            q_sd[k] = cq_quantize_tensor(v, bits=body_bits)
        else:
            q_sd[k] = v
    return q_sd


def measure_vision_cq(
    model_dir: Path,
    bits_list: Sequence[int] = (3, 2),
    emb_bits: int = 4,
    out_dir: Optional[Path] = None,
    eval_images: Optional[Sequence[Path]] = None,
    dense: bool = False,
) -> Dict[str, Any]:
    """Export CQ2/CQ3 vision weights and measure footprint + embedding similarity."""
    from transformers import AutoModel

    from model.vision_torch import _extract_pooler, _image_to_pixel_values
    from organ.visual_core import _detect_vision_backend
    from organ.visual_encoding import _read_preproc_config
    from organ.visual_image import load_image_input

    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).eval()
    backend = _detect_vision_backend(str(model_dir))
    preproc = _read_preproc_config(str(model_dir), backend)
    vmodel = model.vision_model
    fp32_bytes = vision_fp32_bytes(vmodel)
    param_count = sum(int(p.numel()) for p in vmodel.parameters())

    eval_pixels: List[tuple[str, torch.Tensor]] = []
    fp32_vecs: Dict[str, torch.Tensor] = {}
    if eval_images:
        for p in eval_images:
            if p.is_file():
                payload = load_image_input(str(p))
                px = _image_to_pixel_values(payload, preproc, "cpu")
                eval_pixels.append((p.name, px))
        if eval_pixels:
            with torch.no_grad():
                for name, px in eval_pixels:
                    f = _extract_pooler(model.get_image_features(pixel_values=px))
                    fp32_vecs[name] = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    orig_sd = {k: v.detach().clone() for k, v in vmodel.state_dict().items()}
    variants: List[Dict[str, Any]] = []

    def _run_export(target_dir: Path) -> None:
        for bits in bits_list:
            out_file = target_dir / f"{backend}-vision-cq{bits}.rbcq"
            nbytes = export_siglip_vision_rbcq(vmodel, out_file, body_bits=bits,
                                               emb_bits=emb_bits, dense=dense)
            cos_scores: Dict[str, float] = {}
            if eval_pixels:
                vmodel.load_state_dict(_fake_quantize_vision_state(orig_sd, body_bits=bits, emb_bits=emb_bits))
                with torch.no_grad():
                    for name, px in eval_pixels:
                        qf = _extract_pooler(model.get_image_features(pixel_values=px))
                        qf = qf / qf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                        cos_scores[name] = round(float((qf * fp32_vecs[name]).sum()), 4)
            variants.append({
                "bits": int(bits),
                "emb_bits": int(emb_bits),
                "path": str(out_file) if out_dir is not None else None,
                "bytes": int(nbytes),
                "mb": round(nbytes / 1e6, 2),
                "mib": round(nbytes / (1024 * 1024), 2),
                "compression_ratio": round(fp32_bytes / max(1, nbytes), 2),
                "cosine_vs_fp32": cos_scores,
            })

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        _run_export(out_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="rebar_vision_cq_") as td:
            _run_export(Path(td))

    vmodel.load_state_dict(orig_sd)
    return {
        "model_dir": str(model_dir),
        "backend": backend,
        "vision_params": param_count,
        "fp32_bytes": fp32_bytes,
        "fp32_mb": round(fp32_bytes / 1e6, 2),
        "fp32_mib": round(fp32_bytes / (1024 * 1024), 2),
        "variants": variants,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export SigLIP/SigLIP2 vision encoder to CQ2/CQ3 RBCQ1.")
    ap.add_argument("--model-dir", type=Path, default=Path(".cache/vision-encoder"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--bits", type=int, nargs="+", default=[3, 2], choices=[2, 3, 4])
    ap.add_argument("--emb-bits", type=int, default=4, choices=[2, 3, 4])
    ap.add_argument("--eval-images", type=Path, nargs="*", default=[])
    ap.add_argument("--dense", action="store_true",
                    help="write F32 matrices instead of CQ (exact torch weights)")
    args = ap.parse_args()

    report = measure_vision_cq(
        model_dir=args.model_dir,
        bits_list=args.bits,
        emb_bits=args.emb_bits,
        out_dir=args.out_dir,
        eval_images=args.eval_images,
        dense=args.dense,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
