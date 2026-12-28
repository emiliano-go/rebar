"""CLIP/SigLIP encoding helpers for the visual organ.

Loads the exported vision tower (ONNX Runtime, no torch), turns an image or text prompts into normalized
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
    _has_pil,
    _magick_bin,
    _probe_vision_tower,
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

def _load_tower() -> Optional[Any]:
    """The exported tower (model/vision_tower.py), or None when none is installed."""
    folder = _probe_vision_tower()
    if folder is None:
        return None
    with _CLIP_LOCK:
        if _CLIP_STATE.get("folder") != folder:
            from model.vision_tower import Tower

            _CLIP_STATE.update(folder=folder, tower=Tower(Path(folder)),
                               text_cache={}, img_cache={}, concept_bank=None)
        return _CLIP_STATE["tower"]


def pixel_array(image: ImagePayload, preproc: Dict[str, Any]) -> Any:
    """Decode an `ImagePayload` to normalized `[1, 3, H, W]` float32 (PIL or ImageMagick)."""
    import numpy as np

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
    return np.ascontiguousarray(normed.transpose(2, 0, 1)[None], np.float32)

def _crop_regions_to_pixel_batch(
    image: ImagePayload,
    boxes: Sequence[Tuple[int, int, int, int]],
    preproc: Dict[str, Any],

) -> Any:
    """Decode & resize multiple `(x0, y0, cw, ch)` crops into one `[N, 3, H, W]` tensor."""
    import numpy as np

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
    return np.ascontiguousarray(normed.transpose(0, 3, 1, 2), np.float32)

def _encode_image_features(image: ImagePayload) -> Tuple[Optional[str], Any, Optional[List[float]]]:
    """(backend, [1, D] unit features, rounded list), or Nones when no tower is installed.

    ``REBAR_VISION_CQ=force`` runs the image through the CQ tower (decoder-rs) instead.
    """
    import numpy as np

    tower = _load_tower()
    if tower is None:
        return None, None, None
    cache_key = (image.sha256, tower.backend)
    vec = _CLIP_STATE["img_cache"].get(cache_key)
    if vec is None:
        if os.environ.get("REBAR_VISION_CQ", "1").strip().lower() == "force":
            from organ.vision_cq_runtime import encode_image as _encode_image_cq

            vec = list(_encode_image_cq(image, tower.meta))
        else:
            feats = tower.image(pixel_array(image, tower.meta))
            vec = [round(float(x), 6) for x in feats[0]]
        with _CLIP_LOCK:
            cache = _CLIP_STATE["img_cache"]
            if len(cache) >= 16:
                cache.clear()
            cache[cache_key] = vec
    return tower.backend, np.asarray(vec, dtype=np.float32).reshape(1, -1), vec

def _encode_text_prompts(prompts: Sequence[str]) -> Optional[Any]:
    """Cached [N, D] unit text features, or None when no tower is installed."""
    tower = _load_tower()
    if tower is None:
        return None
    key = tuple(prompts)
    cached = _CLIP_STATE["text_cache"].get(key)
    if cached is not None:
        return cached
    feats = tower.text(list(prompts))
    with _CLIP_LOCK:
        cache = _CLIP_STATE["text_cache"]
        if len(cache) >= 64:
            cache.clear()
        cache[key] = feats
    return feats
