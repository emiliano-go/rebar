"""Lazy Python runtime for the pure-Rust SigLIP 2 vision encoder.

The image tower is loaded from `models/vision_cq/siglip2_vision_cq3_qat.rbcq`
and runs through `decoder-rs` with no PyTorch import. Text-prompt embeddings
still use the existing visual-organ path; this module is the image-tower port.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import ctypes
import io
import os
import threading
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_CQ_DIR = _ROOT / "models" / "vision_cq"
# The dense F32 export is the latest parity checkpoint and the default: the
# CQ3 QAT export measured a 0.8355 cosine gap and changed zero-shot decisions
# on real images, so it is only a fallback when the dense file is not installed.
DEFAULT_CQ = (_CQ_DIR / "siglip2_vision_cq3_dense.rbcq"
              if (_CQ_DIR / "siglip2_vision_cq3_dense.rbcq").is_file()
              else _CQ_DIR / "siglip2_vision_cq3_qat.rbcq")
DEFAULT_SO = _ROOT / "decoder-rs" / "target" / "release" / "librebar_decoder.so"

_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"checked": False, "lib": None, "ptr": None, "dim": 0}


def _cq_path() -> Path:
    override = os.environ.get("REBAR_VISION_CQ_PATH", "").strip()
    return Path(override) if override else DEFAULT_CQ


def _so_path() -> Path:
    override = os.environ.get("REBAR_DECODER_SO", "").strip()
    return Path(override) if override else DEFAULT_SO


def vision_cq_status() -> dict[str, Any]:
    cq = _cq_path()
    so = _so_path()
    return {
        "path": str(cq),
        "exists": cq.is_file(),
        "lib": str(so),
        "lib_exists": so.is_file(),
        "ready": cq.is_file() and so.is_file(),
        "loaded": bool(_STATE.get("ptr")),
        "dim": int(_STATE.get("dim") or 0),
        "zero_pytorch": True,
    }


def _ensure_loaded() -> bool:
    if _STATE.get("ptr"):
        return True
    if _STATE.get("checked"):
        return False
    with _LOCK:
        if _STATE.get("ptr"):
            return True
        _STATE["checked"] = True
        cq, so = _cq_path(), _so_path()
        if not (cq.is_file() and so.is_file()):
            return False
        try:
            lib = ctypes.CDLL(str(so))
            lib.rb_vision_load.argtypes = [ctypes.c_char_p]
            lib.rb_vision_load.restype = ctypes.c_void_p
            lib.rb_vision_free.argtypes = [ctypes.c_void_p]
            lib.rb_vision_free.restype = None
            lib.rb_vision_dim.argtypes = [ctypes.c_void_p]
            lib.rb_vision_dim.restype = ctypes.c_uint32
            lib.rb_vision_embed.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
            ]
            lib.rb_vision_embed.restype = ctypes.c_int32
            ptr = lib.rb_vision_load(str(cq).encode("utf-8"))
            if not ptr:
                return False
            dim = int(lib.rb_vision_dim(ptr))
            if dim <= 0:
                return False
            _STATE.update(lib=lib, ptr=ptr, dim=dim)
            return True
        except Exception:
            _fell_back()
            return False


def _normalize(v: Sequence[float]) -> list[float]:
    arr = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(arr))
    if n > 1e-8:
        arr = arr / n
    return [round(float(x), 6) for x in arr.tolist()]


def encode_pixels(pixels: Any) -> Optional[list[float]]:
    """Encode NCHW float pixels `[1, 3, 224, 224]` into a normalized embedding."""
    if not _ensure_loaded():
        return None
    arr = np.ascontiguousarray(np.asarray(pixels, dtype=np.float32).reshape(-1))
    if arr.size != 3 * 224 * 224:
        raise ValueError(f"vision pixel count {arr.size} != {3 * 224 * 224}")
    out = (ctypes.c_float * _STATE["dim"])()
    rc = _STATE["lib"].rb_vision_embed(
        _STATE["ptr"],
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        arr.size,
        out,
    )
    if rc != 0:
        return None
    return _normalize(out[: _STATE["dim"]])


def _image_pixels(image: Any, preproc: dict[str, Any]) -> np.ndarray:
    from PIL import Image

    w, h = int(preproc["width"]), int(preproc["height"])
    mean = np.asarray(preproc["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(preproc["std"], dtype=np.float32).reshape(1, 1, 3)
    rescale = float(preproc["rescale"])
    with Image.open(io.BytesIO(image.data)) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, rgba)
        rgb = im.convert("RGB").resize((w, h), resample=Image.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32) * rescale
    normed = (arr - mean) / std
    return np.ascontiguousarray(normed.transpose(2, 0, 1))


def encode_image(image: Any, preproc: Optional[dict[str, Any]] = None) -> Optional[list[float]]:
    """Encode a `visual_organ.ImagePayload` using the Rust CQ vision tower."""
    if not _ensure_loaded():
        return None
    if preproc is None:
        from organ.visual_organ import _read_preproc_config

        preproc = _read_preproc_config(str(_ROOT / ".cache" / "vision-encoder"), "siglip2")
    return encode_pixels(_image_pixels(image, preproc))


def close() -> None:
    with _LOCK:
        ptr = _STATE.get("ptr")
        lib = _STATE.get("lib")
        if ptr and lib:
            lib.rb_vision_free(ptr)
        _STATE.update(lib=None, ptr=None, dim=0, checked=False)
