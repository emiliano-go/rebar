"""CLIP/SigLIP encoding helpers for the visual organ.

Loads the local vision model, turns an image or text prompts into normalized
feature tensors, and crops spatial regions into one pixel batch.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from organ.visual_core import (
    ImagePayload,
    _CLIP_LOCK,
    _CLIP_STATE,
    _detect_vision_backend,
    _has_pil,
    _has_vision_runtime,
    _magick_bin,
    _probe_local_clip_model,
)

def _read_preproc_config(model_path: str, backend: str) -> Dict[str, Any]:
    """Read image resize/normalization & text tokenization parameters from local config JSONs."""
    cfg: Dict[str, Any] = {
        "width": 224,
        "height": 224,
        "mean": (0.5, 0.5, 0.5) if backend.startswith("siglip") else (0.48145466, 0.4578275, 0.40821073),
        "std": (0.5, 0.5, 0.5) if backend.startswith("siglip") else (0.26862954, 0.26130258, 0.27577711),
        "rescale": 1.0 / 255.0,
        "max_length": 64 if backend.startswith("siglip") else 77,
        "padding": "max_length" if backend.startswith("siglip") else True,
    }
    p = Path(model_path) / "preprocessor_config.json"
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            sz = raw.get("size")
            if isinstance(sz, dict):
                cfg["height"] = int(sz.get("height") or sz.get("shortest_edge") or cfg["height"])
                cfg["width"] = int(sz.get("width") or sz.get("shortest_edge") or cfg["width"])
            elif isinstance(sz, int):
                cfg["height"] = cfg["width"] = sz
            if isinstance(raw.get("image_mean"), (list, tuple)) and len(raw["image_mean"]) == 3:
                cfg["mean"] = tuple(float(x) for x in raw["image_mean"])
            if isinstance(raw.get("image_std"), (list, tuple)) and len(raw["image_std"]) == 3:
                cfg["std"] = tuple(float(x) for x in raw["image_std"])
            if raw.get("rescale_factor") is not None:
                cfg["rescale"] = float(raw["rescale_factor"])
        except Exception:
            pass
    tok_p = Path(model_path) / "tokenizer_config.json"
    if tok_p.is_file():
        try:
            traw = json.loads(tok_p.read_text(encoding="utf-8"))
            ml = int(traw.get("model_max_length") or 0)
            if 16 <= ml <= 256:
                cfg["max_length"] = ml
        except Exception:
            pass
    return cfg

def _load_local_clip() -> Tuple[Optional[str], Any, Any, str, Optional[Dict[str, Any]]]:
    """Lazily load a locally cached CLIP/SigLIP/SigLIP2 encoder (zero-PIL compatible)."""
    with _CLIP_LOCK:
        if _CLIP_STATE["checked"]:
            return (
                _CLIP_STATE["backend"],
                _CLIP_STATE["model"],
                _CLIP_STATE["tokenizer"],
                _CLIP_STATE["device"],
                _CLIP_STATE["preproc"],
            )
        _CLIP_STATE["checked"] = True
        model_path = _probe_local_clip_model()
        if not model_path or not (_has_pil() or _magick_bin()) or not _has_vision_runtime():
            return None, None, None, "cpu", None
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            backend = _detect_vision_backend(model_path)
            preproc = _read_preproc_config(model_path, backend)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device)
            model.eval()
            _CLIP_STATE.update(
                backend=backend,
                model=model,
                tokenizer=tokenizer,
                device=device,
                preproc=preproc,
            )
            return backend, model, tokenizer, device, preproc
        except Exception:
            return None, None, None, "cpu", None

def _image_to_pixel_values(image: ImagePayload, preproc: Dict[str, Any], device: str) -> Any:
    """Decode an `ImagePayload` to normalized `[1, 3, H, W]` float32 tensor (PIL or ImageMagick)."""
    import numpy as np
    import torch

    w = int(preproc["width"])
    h = int(preproc["height"])
    mean = np.asarray(preproc["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(preproc["std"], dtype=np.float32).reshape(1, 1, 3)
    rescale = float(preproc["rescale"])

    arr: Optional[np.ndarray] = None
    if _has_pil():
        try:
            from PIL import Image

            with Image.open(io.BytesIO(image.data)) as im:
                if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                    rgba = im.convert("RGBA")
                    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    im = Image.alpha_composite(bg, rgba)
                rgb = im.convert("RGB").resize((w, h), resample=Image.BICUBIC)
                arr = np.asarray(rgb, dtype=np.float32) * rescale
        except Exception:
            arr = None

    if arr is None:
        magick = _magick_bin()
        if not magick:
            raise RuntimeError("neither Pillow nor ImageMagick is available for pixel decoding")
        expected_bytes = w * h * 3
        raw_out: Optional[bytes] = None
        if image.file_path and os.path.isfile(image.file_path):
            cmd = [
                magick,
                image.file_path,
                "-background", "white",
                "-alpha", "remove",
                "-alpha", "off",
                "-resize", f"{w}x{h}!",
                "-depth", "8",
                "-colorspace", "sRGB",
                "rgb:-",
            ]
            proc = subprocess.run(cmd, capture_output=True, timeout=10.0, check=False)
            if proc.returncode == 0 and len(proc.stdout) == expected_bytes:
                raw_out = proc.stdout
        if raw_out is None:
            fmt_hint = "jpg" if image.fmt == "jpeg" else image.fmt
            cmd = [
                magick,
                f"{fmt_hint}:-",
                "-background", "white",
                "-alpha", "remove",
                "-alpha", "off",
                "-resize", f"{w}x{h}!",
                "-depth", "8",
                "-colorspace", "sRGB",
                "rgb:-",
            ]
            proc = subprocess.run(cmd, input=image.data, capture_output=True, timeout=10.0, check=False)
            if proc.returncode == 0 and len(proc.stdout) == expected_bytes:
                raw_out = proc.stdout
        if raw_out is None:
            ext = ".jpg" if image.fmt == "jpeg" else f".{image.fmt}"
            fd, tmp_path = tempfile.mkstemp(prefix="rebar_px_", suffix=ext)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(image.data)
                cmd = [
                    magick,
                    tmp_path,
                    "-background", "white",
                    "-alpha", "remove",
                    "-alpha", "off",
                    "-resize", f"{w}x{h}!",
                    "-depth", "8",
                    "-colorspace", "sRGB",
                    "rgb:-",
                ]
                proc = subprocess.run(cmd, capture_output=True, timeout=10.0, check=True)
                raw_out = proc.stdout
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        if raw_out is None or len(raw_out) != expected_bytes:
            raise RuntimeError("ImageMagick RGB resize produced unexpected byte length")
        arr = np.frombuffer(raw_out, dtype=np.uint8).reshape(h, w, 3).astype(np.float32) * rescale

    normed = (arr - mean) / std
    return torch.from_numpy(np.ascontiguousarray(normed)).permute(2, 0, 1).unsqueeze(0).to(device)

def _crop_regions_to_pixel_batch(
    image: ImagePayload,
    boxes: Sequence[Tuple[int, int, int, int]],
    preproc: Dict[str, Any],
    device: str,
) -> Any:
    """Decode & resize multiple `(x0, y0, cw, ch)` crops into one `[N, 3, H, W]` tensor."""
    import numpy as np
    import torch

    w = int(preproc["width"])
    h = int(preproc["height"])
    mean = np.asarray(preproc["mean"], dtype=np.float32).reshape(1, 1, 1, 3)
    std = np.asarray(preproc["std"], dtype=np.float32).reshape(1, 1, 1, 3)
    rescale = float(preproc["rescale"])
    n_crops = len(boxes)

    batch_arr: Optional[np.ndarray] = None
    if _has_pil():
        try:
            from PIL import Image

            with Image.open(io.BytesIO(image.data)) as im:
                if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                    rgba = im.convert("RGBA")
                    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    im = Image.alpha_composite(bg, rgba)
                rgb_full = im.convert("RGB")
                crops_np = []
                for x0, y0, cw, ch in boxes:
                    crop_im = rgb_full.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), resample=Image.BICUBIC)
                    crops_np.append(np.asarray(crop_im, dtype=np.float32) * rescale)
                batch_arr = np.stack(crops_np, axis=0)
        except Exception:
            batch_arr = None

    if batch_arr is None:
        magick = _magick_bin()
        if not magick:
            raise RuntimeError("neither Pillow nor ImageMagick is available for region cropping")
        expected_bytes = n_crops * w * h * 3
        tmp_path = None
        try:
            target = image.file_path
            if not target or not os.path.isfile(target):
                ext = ".jpg" if image.fmt == "jpeg" else f".{image.fmt}"
                fd, tmp_path = tempfile.mkstemp(prefix="rebar_reg_", suffix=ext)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(image.data)
                target = tmp_path

            cmd: List[str] = [
                magick,
                target,
                "-background", "white",
                "-alpha", "remove",
                "-alpha", "off",
                "-write", "mpr:src",
                "+delete",
            ]
            for x0, y0, cw, ch in boxes:
                cmd += [
                    "(",
                    "mpr:src",
                    "-crop", f"{cw}x{ch}+{x0}+{y0}",
                    "+repage",
                    "-resize", f"{w}x{h}!",
                    ")",
                ]
            cmd += ["-depth", "8", "-colorspace", "sRGB", "rgb:-"]
            proc = subprocess.run(cmd, capture_output=True, timeout=10.0, check=True)
            if len(proc.stdout) != expected_bytes:
                raise RuntimeError(
                    f"ImageMagick region crop produced {len(proc.stdout)} bytes, expected {expected_bytes}"
                )
            batch_arr = np.frombuffer(proc.stdout, dtype=np.uint8).reshape(n_crops, h, w, 3).astype(np.float32) * rescale
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    normed = (batch_arr - mean) / std
    return torch.from_numpy(np.ascontiguousarray(normed)).permute(0, 3, 1, 2).to(device)

def _extract_pooler(out: Any) -> Any:
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if isinstance(out, (tuple, list)):
        return out[0]
    return out

def _encode_image_features(image: ImagePayload) -> Tuple[Optional[str], Any, Optional[List[float]]]:
    """Encode an image into an L2-normalized vision embedding tensor + rounded float list."""
    cq_mode = os.environ.get("REBAR_VISION_CQ", "1").strip().lower()
    # Default "1" enables the CQ tower whenever the exact Python tower is not
    # available (the zero-PyTorch serving path). When torch/transformers are
    # present, prefer the exact F32 tower: the shipped CQ3 QAT export measured
    # 0.8355 mean cosine / 40% answer agreement and changed real zero-shot
    # decisions. "force" selects CQ even with the Python runtime present.
    use_cq = cq_mode not in ("0", "false", "off", "no")
    if use_cq and cq_mode != "force":
        from organ.visual_core import _has_vision_runtime

        use_cq = not _has_vision_runtime()
    if use_cq:
        try:
            import numpy as np

            from organ.vision_cq_runtime import encode_image as _encode_image_cq

            model_path = _probe_local_clip_model()
            if model_path:
                backend = _detect_vision_backend(model_path)
                preproc = _read_preproc_config(model_path, backend)
                vec = _encode_image_cq(image, preproc)
                if vec:
                    return backend, np.asarray(vec, dtype=np.float32).reshape(1, -1), vec
        except Exception:
            pass
    backend, model, _tokenizer, device, preproc = _load_local_clip()
    if backend is None or model is None or preproc is None:
        return None, None, None
    import torch

    cache_key = (image.sha256, backend)
    cached_vec = _CLIP_STATE["img_cache"].get(cache_key)
    if cached_vec is not None:
        t = torch.tensor(cached_vec, dtype=torch.float32, device=device).unsqueeze(0)
        return backend, t, list(cached_vec)

    px = _image_to_pixel_values(image, preproc, device)
    with torch.no_grad():
        feats = _extract_pooler(model.get_image_features(pixel_values=px))
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    vec = [round(float(x), 6) for x in feats[0].detach().cpu().tolist()]
    with _CLIP_LOCK:
        cache = _CLIP_STATE["img_cache"]
        if len(cache) >= 16:
            cache.clear()
        cache[cache_key] = vec
    return backend, feats, vec

def _encode_text_prompts(prompts: Sequence[str]) -> Optional[Any]:
    """Encode and cache L2-normalized text feature embeddings for zero-shot classification."""
    backend, model, tokenizer, device, preproc = _load_local_clip()
    if backend is None or model is None or tokenizer is None or preproc is None:
        return None
    import torch

    key = (backend, device, tuple(prompts))
    cached = _CLIP_STATE["text_cache"].get(key)
    if cached is not None:
        return cached

    tok_kwargs: Dict[str, Any] = {
        "padding": preproc["padding"],
        "max_length": int(preproc["max_length"]),
        "truncation": True,
        "return_tensors": "pt",
    }
    inputs = tokenizer(list(prompts), **tok_kwargs)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        feats = _extract_pooler(model.get_text_features(**inputs))
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    with _CLIP_LOCK:
        cache = _CLIP_STATE["text_cache"]
        if len(cache) >= 64:
            cache.clear()
        cache[key] = feats
    return feats
