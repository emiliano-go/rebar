"""Image input: header parsing, pixel statistics and payload loading.

Reads PNG/JPEG/GIF/WEBP/BMP headers in pure Python and computes color and
luminance statistics with Pillow or ImageMagick when either is available.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import base64
import hashlib
import io
import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from organ.visual_core import (
    MAX_IMAGE_BYTES,
    ImagePayload,
    PixelStats,
    _DATA_URI_RE,
    _has_pil,
    _magick_bin,
)

def _parse_image_header(data: bytes) -> Tuple[str, int, int]:
    """Pure-Python binary header parser for PNG, JPEG, GIF, WEBP, BMP."""
    n = len(data)
    if n < 12:
        raise ValueError("image payload is too small to be a valid image")

    # PNG: 8-byte signature + IHDR chunk (width, height at bytes 16..24)
    if data[:8] == b"\x89PNG\r\n\x1a\n" and n >= 24:
        w, h = struct.unpack(">II", data[16:24])
        if w > 0 and h > 0:
            return "png", int(w), int(h)
        raise ValueError("invalid PNG dimensions")

    # GIF: GIF87a / GIF89a
    if data[:6] in (b"GIF87a", b"GIF89a") and n >= 10:
        w, h = struct.unpack("<HH", data[6:10])
        if w > 0 and h > 0:
            return "gif", int(w), int(h)
        raise ValueError("invalid GIF dimensions")

    # BMP: BM header + DIB width/height at 18..26
    if data[:2] == b"BM" and n >= 26:
        w, h = struct.unpack("<ii", data[18:26])
        w, h = abs(w), abs(h)
        if w > 0 and h > 0:
            return "bmp", int(w), int(h)
        raise ValueError("invalid BMP dimensions")

    # WEBP: RIFF....WEBP
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and n >= 30:
        chunk = data[12:16]
        if chunk == b"VP8X" and n >= 30:
            w = 1 + int.from_bytes(data[24:27], "little")
            h = 1 + int.from_bytes(data[27:30], "little")
            return "webp", w, h
        if chunk == b"VP8 " and n >= 30:
            w = struct.unpack("<H", data[26:28])[0] & 0x3FFF
            h = struct.unpack("<H", data[28:30])[0] & 0x3FFF
            if w > 0 and h > 0:
                return "webp", int(w), int(h)
        if chunk == b"VP8L" and n >= 25:
            bits = struct.unpack("<I", data[21:25])[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return "webp", int(w), int(h)
        raise ValueError("unsupported WEBP header")

    # JPEG: SOI (FFD8) followed by SOF0..SOF3/SOF5..SOF7/SOF9..SOF11/SOF13..SOF15
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 4 <= n:
            if data[i] != 0xFF:
                i += 1
                continue
            while i < n and data[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", data[i:i + 2])[0]
            if seg_len < 2 or i + seg_len > n:
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                          0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF) and seg_len >= 7:
                h, w = struct.unpack(">HH", data[i + 3:i + 7])
                if w > 0 and h > 0:
                    return "jpeg", int(w), int(h)
            i += seg_len
        raise ValueError("could not locate JPEG SOF dimensions")

    raise ValueError("unsupported or unrecognized image format (expected PNG, JPEG, GIF, WEBP, or BMP)")

def _compute_pixel_stats(data: bytes, file_path: Optional[str] = None) -> Optional[PixelStats]:
    """Compute fast downsampled RGB mean, luminance, contrast std, and light/dark theme."""
    if _has_pil():
        try:
            from PIL import Image
            import numpy as np

            with Image.open(io.BytesIO(data)) as im:
                rgb = im.convert("RGB").resize((64, 64))
                arr = np.asarray(rgb, dtype=np.float32) / 255.0
                mr, mg, mb = float(arr[:, :, 0].mean()), float(arr[:, :, 1].mean()), float(arr[:, :, 2].mean())
                lum = 0.2126 * mr + 0.7152 * mg + 0.0722 * mb
                std = float(arr.std())
                theme = "light" if lum >= 0.65 else ("dark" if lum <= 0.35 else "midtone")
                return PixelStats((mr, mg, mb), lum, std, theme, "pillow")
        except Exception:
            _fell_back()
            pass

    magick = _magick_bin()
    if magick:
        tmp_path = None
        try:
            target = file_path
            if not target or not os.path.isfile(target):
                fd, tmp_path = tempfile.mkstemp(prefix="rebar_vis_", suffix=".img")
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                target = tmp_path
            cmd = [
                magick,
                target,
                "-sample", "64x64!",
                "-colorspace", "sRGB",
                "-format", "%[fx:mean.r] %[fx:mean.g] %[fx:mean.b] %[fx:standard_deviation]",
                "info:",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                parts = proc.stdout.strip().split()
                if len(parts) >= 4:
                    mr, mg, mb, std = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
                    lum = 0.2126 * mr + 0.7152 * mg + 0.0722 * mb
                    theme = "light" if lum >= 0.65 else ("dark" if lum <= 0.35 else "midtone")
                    return PixelStats((mr, mg, mb), lum, std, theme, "imagemagick")
        except Exception:
            _fell_back()
            pass
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
    return None

def load_image_input(source: Union[str, bytes, Dict[str, Any]]) -> ImagePayload:
    """Decode and validate an image from data URI, base64, local path, or raw bytes."""
    file_path: Optional[str] = None
    source_kind = "bytes"
    source_label = "inline"

    if isinstance(source, dict):
        if "image_url" in source:
            inner = source.get("image_url")
            source = inner.get("url") if isinstance(inner, dict) else inner
        elif "url" in source:
            source = source.get("url")
        elif "image_base64" in source:
            source = source.get("image_base64")
            source_kind = "base64"
        elif "path" in source:
            source = source.get("path")
        elif "image" in source:
            source = source.get("image")

    if isinstance(source, bytes):
        data = source
    elif isinstance(source, str):
        raw = source.strip()
        if not raw:
            raise ValueError("image source is empty")
        if raw.startswith(("http://", "https://")):
            raise ValueError(
                "remote image URLs are not fetched automatically; pass a base64 data URI or local file path"
            )
        m = _DATA_URI_RE.match(raw)
        if m:
            source_kind = "data_uri"
            source_label = f"data:image/{m.group(1).lower()}"
            b64_payload = re.sub(r"\s+", "", m.group(2))
            try:
                data = base64.b64decode(b64_payload, validate=True)
            except Exception as exc:
                raise ValueError(f"invalid base64 image data URI: {exc}") from exc
        elif raw.startswith("file://") or os.path.isabs(raw) or (
            len(raw) < 512 and os.path.isfile(raw)
        ):
            path_str = raw[7:] if raw.startswith("file://") else raw
            p = Path(path_str)
            if not p.is_file():
                raise ValueError(f"image file not found: {path_str}")
            sz = p.stat().st_size
            if sz > MAX_IMAGE_BYTES:
                raise ValueError(f"image exceeds MAX_IMAGE_BYTES ({sz} > {MAX_IMAGE_BYTES})")
            data = p.read_bytes()
            file_path = str(p)
            source_kind = "file"
            source_label = p.name
        else:
            # Try raw base64
            source_kind = "base64"
            source_label = "inline_base64"
            b64_payload = re.sub(r"\s+", "", raw)
            try:
                data = base64.b64decode(b64_payload, validate=True)
            except Exception as exc:
                raise ValueError(
                    "image must be a data:image/...;base64,... URI, valid base64, or existing local file path"
                ) from exc
    else:
        raise ValueError("image source must be a string, bytes, or object")

    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"image exceeds MAX_IMAGE_BYTES ({len(data)} > {MAX_IMAGE_BYTES})")

    fmt, width, height = _parse_image_header(data)
    sha256 = hashlib.sha256(data).hexdigest()
    pixel_stats = _compute_pixel_stats(data, file_path=file_path)
    return ImagePayload(
        data=data,
        fmt=fmt,
        width=width,
        height=height,
        byte_size=len(data),
        sha256=sha256,
        source_kind=source_kind,
        source_label=source_label,
        file_path=file_path,
        pixel_stats=pixel_stats,
    )
