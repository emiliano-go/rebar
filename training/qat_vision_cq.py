"""Self-Distillation CQ2/CQ3 QAT for SigLIP / SigLIP2 Vision Encoder.

Trains a copy of `model.vision_model` with Straight-Through Estimator (STE)
Lloyd-Max + Walsh-Hadamard CQ3 / CQ2 fake-quantization (`group_size=128`)
minimizing `1 - cosine_similarity(student_emb, teacher_emb)` against the
frozen FP32 teacher, then exports `RBCQ1` weights via `training/export_vision_cq.py`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
from PIL import Image, ImageEnhance, ImageOps

from model.discriminative_core import cq_quantize_tensor
from training.export_vision_cq import (
    _fake_quantize_vision_state,
    export_siglip_vision_rbcq,
    vision_fp32_bytes,
)


HELDOUT_NAMES = {
    "rebar_ui_argparse_mermaid.png",
    "rebar_ui_fact_and_expenses.png",
    "uploaded_media_1797961886563.jpg",
}


class CQParametrization(nn.Module):
    """STE Lloyd-Max + Walsh-Hadamard CQ fake-quantization parametrization."""

    def __init__(self, bits: int, is_conv: bool = False) -> None:
        super().__init__()
        self.bits = int(bits)
        self.is_conv = bool(is_conv)

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        if self.is_conv:
            flat = w.reshape(w.shape[0], -1)
            return cq_quantize_tensor(flat, bits=self.bits).reshape(w.shape)
        return cq_quantize_tensor(w, bits=self.bits)


def attach_cq_parametrizations(
    vision_model: nn.Module,
    body_bits: int,
    emb_bits: int = 4,
) -> List[Tuple[nn.Module, str]]:
    """Attach STE CQ parametrizations matching `export_siglip_vision_rbcq`."""
    attached: List[Tuple[nn.Module, str]] = []

    emb = vision_model.embeddings
    parametrize.register_parametrization(
        emb.patch_embedding, "weight", CQParametrization(emb_bits, is_conv=True)
    )
    attached.append((emb.patch_embedding, "weight"))

    parametrize.register_parametrization(
        emb.position_embedding, "weight", CQParametrization(emb_bits, is_conv=False)
    )
    attached.append((emb.position_embedding, "weight"))

    for layer in vision_model.encoder.layers:
        for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            proj = getattr(layer.self_attn, proj_name)
            parametrize.register_parametrization(
                proj, "weight", CQParametrization(body_bits, is_conv=False)
            )
            attached.append((proj, "weight"))
        for fc_name in ("fc1", "fc2"):
            fc = getattr(layer.mlp, fc_name)
            parametrize.register_parametrization(
                fc, "weight", CQParametrization(body_bits, is_conv=False)
            )
            attached.append((fc, "weight"))

    head = getattr(vision_model, "head", None)
    if head is not None:
        parametrize.register_parametrization(
            head.attention, "in_proj_weight", CQParametrization(body_bits, is_conv=False)
        )
        attached.append((head.attention, "in_proj_weight"))
        parametrize.register_parametrization(
            head.attention.out_proj, "weight", CQParametrization(body_bits, is_conv=False)
        )
        attached.append((head.attention.out_proj, "weight"))
        for fc_name in ("fc1", "fc2"):
            fc = getattr(head.mlp, fc_name)
            parametrize.register_parametrization(
                fc, "weight", CQParametrization(body_bits, is_conv=False)
            )
            attached.append((fc, "weight"))

    return attached


def detach_cq_parametrizations(attached: List[Tuple[nn.Module, str]]) -> None:
    """Restore trained FP32 master weights cleanly onto modules."""
    for mod, param_name in attached:
        parametrize.remove_parametrizations(mod, param_name, leave_parametrized=False)


def _collect_training_images(roots: Sequence[Path], exclude_names: set[str]) -> List[Image.Image]:
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    paths: List[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file() and root.suffix.lower() in exts and root.name not in exclude_names:
            paths.append(root)
        elif root.is_dir():
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.lower() in exts and p.name not in exclude_names:
                    paths.append(p)
    images: List[Image.Image] = []
    for p in paths:
        try:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                # Cap very large images to keep augmentation fast in RAM
                if max(rgb.size) > 768:
                    rgb.thumbnail((768, 768), Image.Resampling.BILINEAR)
                images.append(rgb)
        except Exception:
            continue
    return images


def _make_synthetic_patch(size: int, rng: random.Random) -> Image.Image:
    """Generate a synthetic multi-scale UI/geometric/gradient patch."""
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    mode = rng.randint(0, 2)
    if mode == 0:
        # Smooth 2D gradient + random rectangles (UI-like blocks)
        x = np.linspace(0.0, 1.0, size, dtype=np.float32)
        y = np.linspace(0.0, 1.0, size, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)
        c1 = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
        c2 = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
        grad = (xx[..., None] * c1 + yy[..., None] * c2) * 0.5
        arr = np.clip(grad, 0, 255).astype(np.uint8)
        for _ in range(rng.randint(3, 10)):
            x0 = rng.randint(0, size - 16)
            y0 = rng.randint(0, size - 16)
            x1 = min(size, x0 + rng.randint(12, size // 2))
            y1 = min(size, y0 + rng.randint(12, size // 2))
            arr[y0:y1, x0:x1] = [rng.randint(0, 255) for _ in range(3)]
    elif mode == 1:
        # Multi-scale checkerboard / grid
        step = rng.choice([8, 16, 28, 32, 56])
        c1 = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.uint8)
        c2 = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.uint8)
        yy, xx = np.indices((size, size))
        mask = ((xx // step) + (yy // step)) % 2 == 0
        arr[mask] = c1
        arr[~mask] = c2
    else:
        # Low-frequency upsampled noise
        low = rng.choice([8, 16, 32, 64])
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        small = np_rng.integers(0, 256, size=(low, low, 3), dtype=np.uint8)
        return Image.fromarray(small, mode="RGB").resize((size, size), Image.Resampling.BILINEAR)
    return Image.fromarray(arr, mode="RGB")


def _augment_pil(im: Image.Image, size: int, rng: random.Random) -> Image.Image:
    w, h = im.size
    # Random resized crop (scale 0.35 to 1.0)
    if w >= 32 and h >= 32 and rng.random() < 0.85:
        scale = rng.uniform(0.35, 1.0)
        cw = max(16, int(w * math.sqrt(scale) * rng.uniform(0.8, 1.25)))
        ch = max(16, int(h * math.sqrt(scale) * rng.uniform(0.8, 1.25)))
        cw = min(w, cw)
        ch = min(h, ch)
        x0 = rng.randint(0, max(0, w - cw))
        y0 = rng.randint(0, max(0, h - ch))
        im = im.crop((x0, y0, x0 + cw, y0 + ch))

    im = im.resize((size, size), Image.Resampling.BILINEAR)

    if rng.random() < 0.5:
        im = ImageOps.mirror(im)
    if rng.random() < 0.6:
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.75, 1.25))
    if rng.random() < 0.6:
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.75, 1.25))
    if rng.random() < 0.5:
        im = ImageEnhance.Color(im).enhance(rng.uniform(0.75, 1.25))
    return im


def _pil_batch_to_tensor(
    imgs: Sequence[Image.Image],
    mean: Sequence[float],
    std: Sequence[float],
    device: torch.device,
) -> torch.Tensor:
    arr = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in imgs], axis=0)
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device, non_blocking=True)
    m = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return (t - m) / s


def _vision_pooler(vmodel: nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
    out = vmodel(pixel_values=pixel_values)
    feat = getattr(out, "pooler_output", None)
    if feat is None:
        feat = out[1] if isinstance(out, (tuple, list)) and len(out) > 1 else out[0][:, 0]
    return F.normalize(feat.float(), dim=-1, eps=1e-8)


@torch.no_grad()
def evaluate_heldout(
    vmodel: nn.Module,
    teacher_vecs: Dict[str, torch.Tensor],
    eval_pixels: List[Tuple[str, torch.Tensor]],
    body_bits: int,
    emb_bits: int,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate exact fake-quantized `vmodel` cosine similarity vs FP32 teacher."""
    orig_sd = {k: v.detach().clone() for k, v in vmodel.state_dict().items()}
    q_sd = _fake_quantize_vision_state(orig_sd, body_bits=body_bits, emb_bits=emb_bits)
    vmodel.load_state_dict(q_sd)
    vmodel.eval()
    scores: Dict[str, float] = {}
    for name, px in eval_pixels:
        emb = _vision_pooler(vmodel, px.to(device))
        cos = float((emb * teacher_vecs[name]).sum().item())
        scores[name] = round(cos, 4)
    vmodel.load_state_dict(orig_sd)
    return scores


def run_qat_variant(
    teacher_vmodel: nn.Module,
    base_state_dict: Dict[str, torch.Tensor],
    train_images: List[Image.Image],
    eval_pixels: List[Tuple[str, torch.Tensor]],
    teacher_eval_vecs: Dict[str, torch.Tensor],
    mean: Sequence[float],
    std: Sequence[float],
    image_size: int,
    body_bits: int,
    emb_bits: int,
    out_path: Path,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = random.Random(seed + body_bits)
    torch.manual_seed(seed + body_bits)

    student = copy.deepcopy(teacher_vmodel).to(device)
    student.load_state_dict(base_state_dict)

    # 1. Measure PTQ baseline (before QAT)
    ptq_scores = evaluate_heldout(
        student, teacher_eval_vecs, eval_pixels, body_bits=body_bits, emb_bits=emb_bits, device=device
    )
    ptq_mean = round(float(np.mean(list(ptq_scores.values()))), 4) if ptq_scores else 0.0

    # 2. Attach STE CQ parametrizations & train 1 fast epoch
    attached = attach_cq_parametrizations(student, body_bits=body_bits, emb_bits=emb_bits)
    student.train()
    for p in student.parameters():
        p.requires_grad_(True)

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-2)
    warmup = max(5, steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    t0 = time.perf_counter()
    losses: List[float] = []
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for step in range(steps):
        batch_imgs: List[Image.Image] = []
        for _ in range(batch_size):
            if train_images and rng.random() < 0.85:
                src = rng.choice(train_images)
                batch_imgs.append(_augment_pil(src, image_size, rng))
            else:
                batch_imgs.append(_make_synthetic_patch(image_size, rng))

        px = _pil_batch_to_tensor(batch_imgs, mean, std, device)

        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                t_emb = _vision_pooler(teacher_vmodel, px)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            s_emb = _vision_pooler(student, px)
            cos = (s_emb * t_emb).sum(dim=-1)
            loss = (1.0 - cos).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        losses.append(float(loss.item()))
        if (step + 1) % max(1, steps // 5) == 0 or step == 0:
            avg_l = float(np.mean(losses[-10:]))
            print(
                f"[CQ{body_bits}] step {step+1:3d}/{steps} | loss={avg_l:.4f} | cos={1.0 - avg_l:.4f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    train_secs = round(time.perf_counter() - t0, 2)

    # 3. Detach parametrizations (leaves trained FP32 master weights) & evaluate QAT
    detach_cq_parametrizations(attached)
    student.eval()

    qat_scores = evaluate_heldout(
        student, teacher_eval_vecs, eval_pixels, body_bits=body_bits, emb_bits=emb_bits, device=device
    )
    qat_mean = round(float(np.mean(list(qat_scores.values()))), 4) if qat_scores else 0.0

    # 4. Export RBCQ1 via export_vision_cq.py
    student_cpu = student.to("cpu")
    nbytes = export_siglip_vision_rbcq(
        student_cpu, out_path, body_bits=body_bits, emb_bits=emb_bits
    )
    del student, student_cpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "bits": body_bits,
        "emb_bits": emb_bits,
        "out_path": str(out_path),
        "bytes": int(nbytes),
        "mb": round(nbytes / 1e6, 2),
        "mib": round(nbytes / (1024 * 1024), 2),
        "train_seconds": train_secs,
        "steps": steps,
        "batch_size": batch_size,
        "final_train_cos": round(1.0 - float(np.mean(losses[-10:])), 4),
        "ptq_cosine_vs_fp32": ptq_scores,
        "ptq_mean_cosine": ptq_mean,
        "qat_cosine_vs_fp32": qat_scores,
        "qat_mean_cosine": qat_mean,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Self-Distillation CQ2/CQ3 QAT for SigLIP2 Vision.")
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/home/eclipse/Documents/GitHub/rebar/.cache/vision-encoder"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/eclipse/Documents/GitHub/rebar/models/vision_cq"),
    )
    ap.add_argument("--bits", type=int, nargs="+", default=[3, 2], choices=[2, 3, 4])
    ap.add_argument("--emb-bits", type=int, default=4, choices=[2, 3, 4])
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    from transformers import AutoModel
    from model.vision_torch import _image_to_pixel_values
    from organ.visual_core import _detect_vision_backend
    from organ.visual_encoding import _read_preproc_config
    from organ.visual_image import load_image_input

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Self-Distillation CQ QAT on {device} (model={args.model_dir})", flush=True)

    t_total = time.perf_counter()
    model = AutoModel.from_pretrained(str(args.model_dir), local_files_only=True).eval()
    backend = _detect_vision_backend(str(args.model_dir))
    preproc = _read_preproc_config(str(args.model_dir), backend)
    image_size = int(preproc.get("size", 224))
    mean = preproc.get("mean", [0.5, 0.5, 0.5])
    std = preproc.get("std", [0.5, 0.5, 0.5])

    teacher_vmodel = model.vision_model.to(device).eval()
    for p in teacher_vmodel.parameters():
        p.requires_grad_(False)

    base_state_dict = {k: v.detach().clone() for k, v in teacher_vmodel.state_dict().items()}
    fp32_bytes = vision_fp32_bytes(teacher_vmodel)

    # Load heldout eval images
    eval_paths = [
        Path("/home/eclipse/.gemini/antigravity/brain/8c5e5e64-ca26-406a-955a-1a2925588a8a/rebar_ui_argparse_mermaid.png"),
        Path("/home/eclipse/.gemini/antigravity/brain/8c5e5e64-ca26-406a-955a-1a2925588a8a/rebar_ui_fact_and_expenses.png"),
        Path("/home/eclipse/.gemini/antigravity/brain/8c5e5e64-ca26-406a-955a-1a2925588a8a/.user_uploaded/uploaded_media_1797961886563.jpg"),
    ]
    eval_pixels: List[Tuple[str, torch.Tensor]] = []
    teacher_eval_vecs: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for p in eval_paths:
            if p.is_file():
                payload = load_image_input(str(p))
                px = _image_to_pixel_values(payload, preproc, "cpu")
                eval_pixels.append((p.name, px))
                teacher_eval_vecs[p.name] = _vision_pooler(teacher_vmodel, px.to(device))

    # Load training images (excluding heldout)
    train_roots = [
        Path("/tmp/rebar-vision-large-eval"),
        Path("/tmp/rebar-vision-open-eval"),
        Path("/home/eclipse/.gemini/antigravity/brain/8c5e5e64-ca26-406a-955a-1a2925588a8a"),
    ]
    train_images = _collect_training_images(train_roots, HELDOUT_NAMES)
    print(f"Loaded {len(train_images)} training images and {len(eval_pixels)} heldout eval images.", flush=True)

    results: List[Dict[str, Any]] = []
    for bits in args.bits:
        out_path = args.out_dir / f"siglip2_vision_cq{bits}_qat.rbcq"
        res = run_qat_variant(
            teacher_vmodel=teacher_vmodel,
            base_state_dict=base_state_dict,
            train_images=train_images,
            eval_pixels=eval_pixels,
            teacher_eval_vecs=teacher_eval_vecs,
            mean=mean,
            std=std,
            image_size=image_size,
            body_bits=bits,
            emb_bits=args.emb_bits,
            out_path=out_path,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
        )
        results.append(res)

    report = {
        "device": str(device),
        "fp32_mb": round(fp32_bytes / 1e6, 2),
        "train_image_count": len(train_images),
        "heldout_images": [name for name, _ in eval_pixels],
        "total_wall_seconds": round(time.perf_counter() - t_total, 2),
        "variants": results,
    }
    print("\n=== QAT REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
