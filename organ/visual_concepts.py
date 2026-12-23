"""Visual concept bank lookup and spatial region description.

Matches an image against the prompt bank with the local CLIP/SigLIP model,
caches the encoded bank, and describes left/center/right crops.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from organ.visual_core import (
    ImagePayload,
    _CLIP_LOCK,
    _CLIP_STATE,
    _CONCEPT_BANK_PATH,
)
from organ.visual_encoding import (
    _crop_regions_to_pixel_batch,
    _encode_image_features,
    _encode_text_prompts,
    _extract_pooler,
    _load_local_clip,
)
from organ.visual_image import load_image_input
from organ.visual_prompts import _CONCEPT_BANK

def _concept_bank_hash(backend: str) -> str:
    payload = "\n".join(f"{backend}|{b}|{g}|{lbl}|{p}" for b, g, lbl, p in _CONCEPT_BANK)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

def _load_or_build_concept_bank() -> Optional[Dict[str, Any]]:
    """Load the cached float16 SigLIP/CLIP concept bank `.npz` or build it once."""
    import numpy as np

    backend, model, tokenizer, device, preproc = _load_local_clip()
    if backend is None or model is None or tokenizer is None or preproc is None:
        return None

    expected_hash = _concept_bank_hash(backend)
    with _CLIP_LOCK:
        cached = _CLIP_STATE.get("concept_bank")
        if cached is not None and cached.get("bank_hash") == expected_hash:
            return cached

    if _CONCEPT_BANK_PATH.is_file():
        try:
            with np.load(str(_CONCEPT_BANK_PATH), allow_pickle=False) as npz:
                file_hash = str(npz["bank_hash"].item()) if "bank_hash" in npz else ""
                emb_f16 = npz["embeddings"]
                if file_hash == expected_hash and emb_f16.ndim == 2 and emb_f16.shape[0] == len(_CONCEPT_BANK):
                    bank = {
                        "bank_hash": expected_hash,
                        "backend": backend,
                        "embeddings_f32": np.ascontiguousarray(emb_f16, dtype=np.float32),
                        "buckets": [str(x) for x in npz["buckets"].tolist()],
                        "groups": [str(x) for x in npz["groups"].tolist()],
                        "labels": [str(x) for x in npz["labels"].tolist()],
                        "logit_scale": float(npz["logit_scale"].item()) if "logit_scale" in npz else 1.0,
                        "logit_bias": float(npz["logit_bias"].item()) if "logit_bias" in npz else 0.0,
                        "cache_path": str(_CONCEPT_BANK_PATH),
                    }
                    with _CLIP_LOCK:
                        _CLIP_STATE["concept_bank"] = bank
                    return bank
        except Exception:
            pass

    # Build once by encoding all _CONCEPT_BANK prompts in batches
    import torch

    prompts = [row[3] for row in _CONCEPT_BANK]
    tok_kwargs: Dict[str, Any] = {
        "padding": preproc["padding"],
        "max_length": int(preproc["max_length"]),
        "truncation": True,
        "return_tensors": "pt",
    }
    chunks: List[np.ndarray] = []
    batch_size = 64
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start:start + batch_size]
            inputs = tokenizer(batch_prompts, **tok_kwargs)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            feats = _extract_pooler(model.get_text_features(**inputs))
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            chunks.append(feats.detach().cpu().numpy().astype(np.float32))

    mat_f32 = np.vstack(chunks)
    norms = np.linalg.norm(mat_f32, axis=1, keepdims=True)
    mat_f32 = mat_f32 / np.clip(norms, 1e-8, None)
    mat_f16 = mat_f32.astype(np.float16)

    scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 1.0
    bias = float(model.logit_bias.item()) if getattr(model, "logit_bias", None) is not None else 0.0

    buckets_arr = np.asarray([row[0] for row in _CONCEPT_BANK])
    groups_arr = np.asarray([row[1] for row in _CONCEPT_BANK])
    labels_arr = np.asarray([row[2] for row in _CONCEPT_BANK])

    _CONCEPT_BANK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_npz = tempfile.mkstemp(prefix="concept_bank_", suffix=".npz", dir=str(_CONCEPT_BANK_PATH.parent))
    os.close(fd)
    try:
        np.savez_compressed(
            tmp_npz,
            embeddings=mat_f16,
            buckets=buckets_arr,
            groups=groups_arr,
            labels=labels_arr,
            bank_hash=np.asarray(expected_hash),
            backend=np.asarray(backend),
            logit_scale=np.asarray(scale, dtype=np.float32),
            logit_bias=np.asarray(bias, dtype=np.float32),
        )
        os.replace(tmp_npz, _CONCEPT_BANK_PATH)
    finally:
        if os.path.exists(tmp_npz):
            try:
                os.unlink(tmp_npz)
            except OSError:
                pass

    bank = {
        "bank_hash": expected_hash,
        "backend": backend,
        "embeddings_f32": np.ascontiguousarray(mat_f16.astype(np.float32)),
        "buckets": [row[0] for row in _CONCEPT_BANK],
        "groups": [row[1] for row in _CONCEPT_BANK],
        "labels": [row[2] for row in _CONCEPT_BANK],
        "logit_scale": scale,
        "logit_bias": bias,
        "cache_path": str(_CONCEPT_BANK_PATH),
    }
    with _CLIP_LOCK:
        _CLIP_STATE["concept_bank"] = bank
    return bank

def _join_concept_phrases(items: Sequence[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"

def lookup_visual_concepts(
    image_source: Union[str, Path, bytes, Dict[str, Any], ImagePayload],
    top_k: int = 4,
) -> Optional[Dict[str, Any]]:
    """Match an image against the cached SigLIP 2 concept bank in < 1 ms."""
    try:
        import numpy as np
    except Exception:
        return None

    if isinstance(image_source, ImagePayload):
        image = image_source
    elif isinstance(image_source, Path):
        image = load_image_input(str(image_source))
    else:
        image = load_image_input(image_source)

    backend, _feats, vec = _encode_image_features(image)
    if backend is None or vec is None:
        return None

    bank = _load_or_build_concept_bank()
    if bank is None:
        return None

    img_vec = np.asarray(vec, dtype=np.float32)
    mat = bank["embeddings_f32"]
    scale = float(bank["logit_scale"])
    bias = float(bank["logit_bias"])
    buckets = bank["buckets"]
    groups = bank["groups"]
    labels = bank["labels"]

    # Timed < 1 ms dot-product lookup + SigLIP 2 sigmoid calibration
    t0 = time.perf_counter()
    sims = np.dot(mat, img_vec)
    if backend.startswith("siglip"):
        logits = np.clip(sims * scale + bias, -60.0, 60.0)
        cals = 1.0 / (1.0 + np.exp(-logits))
    else:
        cals = np.clip((sims - 0.15) / 0.20, 0.0, 1.0)

    is_solid_blank = (
        image.pixel_stats is not None and image.pixel_stats.contrast_std < 0.015
    )

    order = np.argsort(-sims)
    style_indices = [int(i) for i in order if buckets[int(i)] == "style_medium"]
    subj_indices = [int(i) for i in order if buckets[int(i)] != "style_medium"]

    # Check if blank solid canvas dominates
    blank_idx = next((i for i in style_indices if groups[i] == "style_blank"), None)
    top_subj_sig = float(cals[subj_indices[0]]) if subj_indices else 0.0
    if is_solid_blank or (
        blank_idx is not None
        and float(cals[blank_idx]) >= max(0.01, top_subj_sig * 2.5)
        and labels[blank_idx] == labels[style_indices[0]]
    ):
        lookup_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        st_idx = blank_idx if blank_idx is not None else style_indices[0]
        st_entry = {
            "label": labels[st_idx],
            "bucket": buckets[st_idx],
            "cosine": round(float(sims[st_idx]), 4),
            "calibrated": round(float(cals[st_idx]), 6),
        }
        return {
            "matched": True,
            "summary": "Blank solid color canvas with no distinct visual subjects.",
            "style": st_entry,
            "subjects": [],
            "lookup_ms": lookup_ms,
            "backend": backend,
            "bank_size": len(labels),
        }

    # Pick top non-blank style above threshold
    selected_style: Optional[Dict[str, Any]] = None
    style_cos_floor = 0.065 if backend.startswith("siglip") else 0.16
    for i in style_indices:
        if groups[i] == "style_blank":
            continue
        if float(sims[i]) >= style_cos_floor:
            selected_style = {
                "label": labels[i],
                "bucket": buckets[i],
                "cosine": round(float(sims[i]), 4),
                "calibrated": round(float(cals[i]), 6),
            }
        break

    # Pick up to max_subjects (default 3 for top_k=4) distinct subjects above calibrated threshold
    max_subjects = max(1, min(4, int(top_k) - (1 if selected_style else 0)))
    if backend.startswith("siglip"):
        abs_cos_floor = 0.088
        abs_sig_floor = 0.001
    else:
        abs_cos_floor = 0.18
        abs_sig_floor = 0.15

    selected_subjects: List[Dict[str, Any]] = []
    seen_groups = set()
    lead_cos: Optional[float] = None
    lead_sig: Optional[float] = None

    for i in subj_indices:
        grp = groups[i]
        if grp in seen_groups:
            continue
        cos_v = float(sims[i])
        sig_v = float(cals[i])
        if cos_v < abs_cos_floor or sig_v < abs_sig_floor:
            if len(selected_subjects) == 0:
                break
            continue
        if lead_cos is None:
            lead_cos = cos_v
            lead_sig = sig_v
        else:
            rel_ok = (sig_v >= (lead_sig or 0.0) * 0.12) or (
                cos_v >= 0.092 and ((lead_cos - cos_v) <= 0.018)
            )
            if not rel_ok:
                continue
        seen_groups.add(grp)
        selected_subjects.append({
            "label": labels[i],
            "bucket": buckets[i],
            "cosine": round(cos_v, 4),
            "calibrated": round(sig_v, 6),
        })
        if len(selected_subjects) >= max_subjects:
            break

    lookup_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    subj_phrases = [s["label"] for s in selected_subjects]
    if selected_style and subj_phrases:
        summary = f"{selected_style['label']} showing {_join_concept_phrases(subj_phrases)}."
    elif subj_phrases:
        summary = f"Image showing {_join_concept_phrases(subj_phrases)}."
    elif selected_style:
        summary = f"{selected_style['label']} with no distinct high-confidence visual subjects."
    else:
        summary = ""

    return {
        "matched": bool(selected_subjects or selected_style),
        "summary": summary,
        "style": selected_style,
        "subjects": selected_subjects,
        "lookup_ms": lookup_ms,
        "backend": backend,
        "bank_size": len(labels),
    }

def describe_spatial_regions(
    image_path: Union[str, Path, bytes, Dict[str, Any], ImagePayload],
    concepts: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Batch-encode left/center/right overlapping crops in one SigLIP 2 pass and score via concept bank."""
    try:
        import numpy as np
        import torch
    except Exception:
        return None

    if isinstance(image_path, ImagePayload):
        image = image_path
    elif isinstance(image_path, Path):
        image = load_image_input(str(image_path))
    else:
        image = load_image_input(image_path)

    if image.pixel_stats is not None and image.pixel_stats.contrast_std < 0.015:
        return {
            "matched": False,
            "summary": "",
            "regions": {},
            "forward_ms": 0.0,
            "lookup_ms": 0.0,
            "backend": "siglip2",
        }

    backend, model, _tokenizer, device, preproc = _load_local_clip()
    if backend is None or model is None or preproc is None:
        return None

    W, H = max(1, image.width), max(1, image.height)
    x_center_0 = int(round(W * 0.27))
    x_center_1 = max(x_center_0 + 1, int(round(W * 0.73)))
    x_right_0 = min(W - 1, int(round(W * 0.55)))
    region_specs: Tuple[Tuple[str, Tuple[int, int, int, int]], ...] = (
        ("left", (0, 0, max(1, int(round(W * 0.45))), H)),
        ("center", (x_center_0, 0, max(1, x_center_1 - x_center_0), H)),
        ("right", (x_right_0, 0, max(1, W - x_right_0), H)),
    )

    custom_list = [str(c).strip() for c in (concepts or []) if str(c).strip()]
    if custom_list:
        prompts = [f"This is a photo of {c}." for c in custom_list]
        txt_feats = _encode_text_prompts(prompts)
        if txt_feats is None:
            return None
        mat = txt_feats.detach().cpu().numpy().astype(np.float32)
        labels = custom_list
        cand_indices = list(range(len(labels)))
        scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 1.0
        bias = float(model.logit_bias.item()) if getattr(model, "logit_bias", None) is not None else 0.0
    else:
        bank = _load_or_build_concept_bank()
        if bank is None:
            return None
        mat = bank["embeddings_f32"]
        labels = bank["labels"]
        buckets = bank["buckets"]
        cand_indices = [i for i, b in enumerate(buckets) if b != "style_medium"]
        scale = float(bank["logit_scale"])
        bias = float(bank["logit_bias"])

    batch_px = _crop_regions_to_pixel_batch(
        image,
        [spec[1] for spec in region_specs],
        preproc,
        device,
    )

    t_fwd0 = time.perf_counter()
    with torch.no_grad():
        feats = _extract_pooler(model.get_image_features(pixel_values=batch_px))
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    if device == "cuda":
        torch.cuda.synchronize()
    forward_ms = round((time.perf_counter() - t_fwd0) * 1000.0, 2)
    embs = np.ascontiguousarray(feats.detach().cpu().numpy(), dtype=np.float32)

    t_dot0 = time.perf_counter()
    sims = embs @ mat.T
    if backend.startswith("siglip"):
        logits = np.clip(sims * scale + bias, -60.0, 60.0)
        cals = 1.0 / (1.0 + np.exp(-logits))
        cos_floor = 0.088
        sig_floor = 0.001
    else:
        cals = np.clip((sims - 0.15) / 0.20, 0.0, 1.0)
        cos_floor = 0.18
        sig_floor = 0.15

    regions_out: Dict[str, Dict[str, Any]] = {}
    summary_parts: List[str] = []
    for r_idx, (r_name, bbox) in enumerate(region_specs):
        ranked = sorted(cand_indices, key=lambda i: float(sims[r_idx, i]), reverse=True)
        hits: List[Dict[str, Any]] = []
        for idx in ranked[:3]:
            cos_v = float(sims[r_idx, idx])
            sig_v = float(cals[r_idx, idx])
            if cos_v >= cos_floor and sig_v >= sig_floor:
                hits.append({
                    "label": labels[idx],
                    "cosine": round(cos_v, 4),
                    "calibrated": round(sig_v, 6),
                })
        top_hit = hits[0] if hits else None
        regions_out[r_name] = {
            "bbox": list(bbox),
            "top_label": top_hit["label"] if top_hit else None,
            "cosine": top_hit["cosine"] if top_hit else round(float(sims[r_idx, ranked[0]]), 4),
            "calibrated": top_hit["calibrated"] if top_hit else round(float(cals[r_idx, ranked[0]]), 6),
            "matches": hits,
        }
        if top_hit:
            summary_parts.append(f"{r_name}: {top_hit['label']}")

    lookup_ms = round((time.perf_counter() - t_dot0) * 1000.0, 3)
    summary = " · ".join(summary_parts)

    return {
        "matched": bool(summary_parts),
        "summary": summary,
        "regions": regions_out,
        "forward_ms": forward_ms,
        "lookup_ms": lookup_ms,
        "backend": backend,
    }

def describe_visual_concepts(
    image_path: Union[str, Path, bytes, Dict[str, Any], ImagePayload],
    top_k: int = 4,
    include_spatial: bool = False,
) -> str:
    """Return a fast (< 1 ms lookup) SigLIP 2 multi-concept visual summary string."""
    res = lookup_visual_concepts(image_path, top_k=top_k)
    if not res:
        return ""
    summary = str(res.get("summary") or "")
    if include_spatial and summary and res.get("subjects"):
        spatial = describe_spatial_regions(image_path)
        if spatial and spatial.get("summary"):
            summary = f"{summary} Spatial layout: {spatial['summary']}."
    return summary
