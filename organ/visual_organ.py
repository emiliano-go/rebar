"""Grounded Visual Organ for Rebar (100% permissive open-source, verify-first).

Provides real local visual capabilities with zero fabrication:
  1. Pure-Python image header inspection (PNG, JPEG, GIF, WEBP, BMP) + fast
     color/luminance statistics via Pillow or ImageMagick (`magick`).
  2. Local OCR text & bounding-box extraction via Tesseract (`tesseract` TSV)
     with word-level confidence scores and line-level `EvidenceSpan`s.
  3. Visual embedding & zero-shot visual classification / routing:
     - Uses a locally cached CLIP/SigLIP model via `open_clip` or `transformers`
       if `REBAR_VISION_MODEL` (or a cached local snapshot) is available offline.
     - Falls back gracefully to a deterministic 64-dim visual+layout+OCR
       descriptor and hybrid structural + Rust Cactus CQ semantic router.
  4. Verify-first grounded Q&A over extracted OCR + image metadata (plus
     optional cross-referencing against the user's Rebar records), with honest
     abstention whenever a requested visual fact is not grounded.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from organ.non_generative_pipeline import (
    CopyGroundingVerifier,
    EvidenceSpan,
    ExtractedCandidate,
    NonGenerativePipeline,
    RankedSpan,
)

MAX_IMAGE_BYTES = int(os.environ.get("REBAR_MAX_IMAGE_BYTES", str(16 * 1024 * 1024)))
OCR_TIMEOUT_S = float(os.environ.get("REBAR_OCR_TIMEOUT_S", "15.0"))

SUPPORTED_FORMATS: Tuple[str, ...] = ("png", "jpeg", "gif", "webp", "bmp")

DEFAULT_VISUAL_LABELS: Tuple[str, ...] = (
    "screenshot_ui",
    "code_snippet",
    "diagram_chart",
    "receipt_invoice",
    "table_spreadsheet",
    "document_text",
    "photo_or_non_text",
)

DEFAULT_LABEL_DESCRIPTIONS: Dict[str, str] = {
    "screenshot_ui": "an application or web user interface screenshot with buttons, sidebar, or chat",
    "code_snippet": "source code, programming syntax, terminal output, or stack trace",
    "diagram_chart": "a flowchart, architecture diagram, mermaid graph, nodes, arrows, or chart",
    "receipt_invoice": "a receipt, invoice, expense ledger, prices, or itemized bill",
    "table_spreadsheet": "tabular data, spreadsheet columns, or structured rows",
    "document_text": "a prose document, article, email, or paragraph text",
    "photo_or_non_text": "a photograph, illustration, blank solid color canvas, or image without text",
}

_DATA_URI_RE = re.compile(
    r"^data:image/([a-zA-Z0-9.+-]+)(?:;[a-zA-Z0-9=._-]+)*;base64,(.+)$",
    re.S,
)
_WORD_RE = re.compile(r"[a-z0-9]+", re.I)
_CURRENCY_RE = re.compile(
    r"(?:\$|USD|EUR|GBP|CAD|AUD|JPY|BRL)\s*\d+(?:[.,]\d{1,2})?"
    r"|\b\d+(?:[.,]\d{2})\s*(?:USD|EUR|GBP)\b",
    re.I,
)
_AMOUNT_LINE_RE = re.compile(
    r"(?:\$|USD|EUR|GBP)\s*(\d+(?:[.,]\d{1,2})?)|(\d+\.\d{2})\b",
    re.I,
)
_DATE_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{2,4}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b",
    re.I,
)
_CODE_HINT_RE = re.compile(
    r"\b(?:def|class|import|from|return|async|await|function|const|let|var|struct|fn|pub|impl|print|traceback|exception|error)\b"
    r"|=>|::|\(\)\s*[:{]|__\w+__",
)
_UI_HINT_RE = re.compile(
    r"\b(?:dashboard|plugins?|workspace|session|settings|sidebar|standard mode|chat trajectory|new session|automation|completed in|show \d+ more)\b",
    re.I,
)
_DIAGRAM_HINT_RE = re.compile(
    r"\b(?:flowchart|diagram|mermaid|pipeline|stage|step\s+\d|parse|input|output|router|subcommand|graph|node|edge)\b"
    r"|->|-->|==>",
    re.I,
)
_RECEIPT_HINT_RE = re.compile(
    r"\b(?:receipt|invoice|subtotal|total|tax|amount|currency|qty|quantity|item|price|paid|balance|bill|expense|expenses)\b",
    re.I,
)

_STOPWORDS = frozenset((
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did",
    "do", "does", "for", "from", "get", "give", "has", "have", "how", "i",
    "image", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or",
    "picture", "photo", "please", "read", "say", "says", "screenshot", "see",
    "show", "shown", "tell", "that", "the", "there", "these", "this", "those",
    "to", "was", "were", "what", "when", "where", "which", "who", "why",
    "with", "would", "you", "your",
))

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LOCAL_VISION_CACHE_DIR = _REPO_ROOT / ".cache" / "vision-encoder"
_CONCEPT_BANK_PATH = _LOCAL_VISION_CACHE_DIR / "concept_bank.npz"

_STATUS_LOCK = threading.Lock()
_CACHED_STATUS: Optional[Dict[str, Any]] = None
_CLIP_LOCK = threading.Lock()
_CLIP_STATE: Dict[str, Any] = {
    "checked": False,
    "backend": None,
    "model": None,
    "tokenizer": None,
    "device": "cpu",
    "preproc": None,
    "text_cache": {},
    "img_cache": {},
    "concept_bank": None,
}


@dataclass
class PixelStats:
    mean_rgb: Tuple[float, float, float]
    luminance: float
    contrast_std: float
    theme: str  # "light" | "dark" | "midtone"
    backend: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean_rgb": [round(x, 4) for x in self.mean_rgb],
            "luminance": round(self.luminance, 4),
            "contrast_std": round(self.contrast_std, 4),
            "theme": self.theme,
            "backend": self.backend,
        }


@dataclass
class ImagePayload:
    data: bytes
    fmt: str
    width: int
    height: int
    byte_size: int
    sha256: str
    source_kind: str  # "data_uri" | "base64" | "file" | "bytes"
    source_label: str
    file_path: Optional[str] = None
    pixel_stats: Optional[PixelStats] = None

    @property
    def aspect_ratio(self) -> float:
        return round(self.width / max(1, self.height), 4)

    @property
    def orientation(self) -> str:
        if self.width > self.height * 1.05:
            return "landscape"
        if self.height > self.width * 1.05:
            return "portrait"
        return "square"

    def to_metadata_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "format": self.fmt,
            "width": self.width,
            "height": self.height,
            "aspect_ratio": self.aspect_ratio,
            "orientation": self.orientation,
            "byte_size": self.byte_size,
            "sha256": self.sha256,
            "source_kind": self.source_kind,
            "source_label": self.source_label,
        }
        if self.pixel_stats is not None:
            out["color"] = self.pixel_stats.to_dict()
        return out


@dataclass
class OcrLine:
    line_index: int
    text: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # left, top, width, height
    word_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "line": self.line_index,
            "text": self.text,
            "confidence": round(self.confidence, 2),
            "bbox": list(self.bbox),
            "word_count": self.word_count,
        }


@dataclass
class OcrResult:
    available: bool
    backend: Optional[str]
    lang: str
    full_text: str
    lines: List[OcrLine] = field(default_factory=list)
    word_count: int = 0
    mean_confidence: float = 0.0
    low_confidence_warning: bool = False
    latency_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self, max_lines: int = 80) -> Dict[str, Any]:
        return {
            "available": self.available,
            "backend": self.backend,
            "lang": self.lang,
            "word_count": self.word_count,
            "line_count": len(self.lines),
            "mean_confidence": round(self.mean_confidence, 2),
            "low_confidence_warning": self.low_confidence_warning,
            "latency_ms": round(self.latency_ms, 2),
            "text": self.full_text,
            "lines": [ln.to_dict() for ln in self.lines[:max_lines]],
            "error": self.error,
        }


@dataclass
class ClassificationResult:
    top_label: str
    confidence: float
    scores: List[Dict[str, Any]]
    backend: str
    cues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "top_label": self.top_label,
            "confidence": round(self.confidence, 4),
            "scores": self.scores,
            "backend": self.backend,
            "cues": self.cues,
        }


@dataclass
class VisualAnswer:
    answered: bool
    abstained: bool
    answer: str
    markdown: str
    reason: str
    citations: List[Dict[str, Any]] = field(default_factory=list)
    matched_records: List[Dict[str, Any]] = field(default_factory=list)
    visual_concepts: Optional[Dict[str, Any]] = None


def _has_pil() -> bool:
    try:
        import PIL.Image  # noqa: F401
        return True
    except Exception:
        return False


def _magick_bin() -> Optional[str]:
    return shutil.which("magick") or shutil.which("convert")


def _tesseract_bin() -> Optional[str]:
    return shutil.which("tesseract")


def _has_vision_runtime() -> bool:
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("numpy") is not None
    )


def _is_valid_vision_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if not (path / "config.json").is_file():
        return False
    return any(path.glob("*.safetensors")) or any(path.glob("*.bin"))


def _probe_local_clip_model() -> Optional[str]:
    """Return a locally cached CLIP/SigLIP/SigLIP2 model path if configured & offline-ready."""
    env_model = (os.environ.get("REBAR_VISION_MODEL") or "").strip()
    if env_model:
        ep = Path(env_model)
        if _is_valid_vision_dir(ep) or ep.exists():
            return env_model
    if _is_valid_vision_dir(_LOCAL_VISION_CACHE_DIR):
        return str(_LOCAL_VISION_CACHE_DIR)
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_hub.is_dir():
        for entry in sorted(hf_hub.iterdir()):
            low = entry.name.lower()
            if entry.is_dir() and any(k in low for k in ("clip", "siglip", "mirage")):
                snaps = entry / "snapshots"
                if snaps.is_dir():
                    for snap in snaps.iterdir():
                        if _is_valid_vision_dir(snap):
                            return str(snap)
    return None


def _detect_vision_backend(model_path: str) -> str:
    """Detect whether a cached vision checkpoint is siglip2, siglip, or clip."""
    low = model_path.lower()
    cfg_path = Path(model_path) / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            mtype = str(cfg.get("model_type") or "").lower()
            tcfg = cfg.get("text_config") or {}
            vocab_size = int(tcfg.get("vocab_size") or 0)
            if mtype == "siglip2" or (mtype == "siglip" and ("siglip2" in low or vocab_size >= 200000)):
                return "siglip2"
            if mtype == "siglip":
                return "siglip"
            if mtype == "clip":
                return "clip"
        except Exception:
            pass
    if "siglip2" in low:
        return "siglip2"
    if "siglip" in low:
        return "siglip"
    return "clip"


def visual_organ_status(force_refresh: bool = False) -> Dict[str, Any]:
    """Cheap, non-loading readiness status for `/health` and `/v1/rebar/capabilities`."""
    global _CACHED_STATUS
    with _STATUS_LOCK:
        if _CACHED_STATUS is not None and not force_refresh:
            return dict(_CACHED_STATUS)
        tess = _tesseract_bin()
        pil_ok = _has_pil()
        magick = _magick_bin()
        clip_path = _probe_local_clip_model()
        can_decode_pixels = pil_ok or (magick is not None)
        clip_cached = bool(clip_path and can_decode_pixels and _has_vision_runtime())
        pixel_backend = "pillow" if pil_ok else ("imagemagick" if magick else None)
        if clip_cached and clip_path:
            encoder_backend = _detect_vision_backend(clip_path)
        elif tess:
            encoder_backend = "tesseract+structural"
        else:
            encoder_backend = "structural"
        status = {
            "ready": True,
            "ocr_available": tess is not None,
            "ocr_backend": "tesseract" if tess else None,
            "pixel_stats_backend": pixel_backend,
            "vision_encoder_backend": encoder_backend,
            "clip_cached": clip_cached,
            "clip_model": clip_path if clip_cached else None,
            "concept_bank_cached": _CONCEPT_BANK_PATH.is_file(),
            "supported_formats": list(SUPPORTED_FORMATS),
            "max_image_bytes": MAX_IMAGE_BYTES,
        }
        _CACHED_STATUS = status
        return dict(status)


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


_PRICE_CONTEXT_EXCLUDE_RE = re.compile(
    r"\b(?:id|ref|order|invoice|receipt|no|num|number|room|ver|version|port|code|pin|zip)\s*[:#-]?\s*$",
    re.I,
)


def _contextual_ocr_correct(lines: List[OcrLine]) -> List[OcrLine]:
    """Conservative, high-precision contextual OCR artifact repair (never alters clean text)."""
    if not lines:
        return lines

    ms_lines = {
        idx
        for idx, ln in enumerate(lines)
        if re.search(r"\b\d+(?:[.,]\d+)?\s*ms\b|\bms\b", ln.text, re.I)
    }
    dollar_lines = {
        idx
        for idx, ln in enumerate(lines)
        if re.search(r"\$\d+\.\d{2}\b", ln.text)
    }

    repaired: List[OcrLine] = []
    for idx, ln in enumerate(lines):
        txt = ln.text
        if ms_lines - {idx}:
            txt = re.sub(r"\b(\d+)\.ans\b", r"\1.4ms", txt)
            txt = re.sub(r"\b(\d+),(\d{1,2})s\b", r"\1.\2ms", txt)

        if len(dollar_lines - {idx}) >= 2:
            has_price_kw = bool(
                _RECEIPT_HINT_RE.search(txt)
                or re.search(r"\b(?:usd|eur|gbp|cost|fee|charge|due|lunch|dinner|coffee|total)\b", txt, re.I)
            )

            def _fix_leading_five(m: re.Match[str]) -> str:
                prefix = txt[:m.start()]
                if _PRICE_CONTEXT_EXCLUDE_RE.search(prefix):
                    return m.group(0)
                # Require either a price/total keyword on the line or standalone/end-of-line column placement
                after = txt[m.end():].strip()
                if has_price_kw or not after or not prefix.strip():
                    return f"${m.group(1)}"
                return m.group(0)

            txt = re.sub(r"(?:(?<=^)|(?<=[\s:=]))5(\d+\.\d{2})(?=\s|$)", _fix_leading_five, txt)

        if txt != ln.text:
            repaired.append(
                OcrLine(
                    line_index=ln.line_index,
                    text=txt,
                    confidence=ln.confidence,
                    bbox=ln.bbox,
                    word_count=len(txt.split()),
                )
            )
        else:
            repaired.append(ln)
    return repaired


def _prepare_ocr_image(image: ImagePayload, target_path: str) -> Optional[str]:
    """Preprocess tiny images (<500w or <200h) and transparent PNGs into a temp PNG for Tesseract."""
    needs_upscale = image.width < 500 or image.height < 200
    is_png = image.fmt == "png"
    if not needs_upscale and not is_png:
        return None

    # Fast check using Pillow if available
    if _has_pil():
        try:
            import numpy as np
            from PIL import Image, ImageOps

            with Image.open(io.BytesIO(image.data)) as im:
                has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
                if not has_alpha and not needs_upscale:
                    return None
                if has_alpha:
                    rgba = im.convert("RGBA")
                    arr = np.asarray(rgba, dtype=np.uint8)
                    fg_mask = arr[:, :, 3] > 32
                    if fg_mask.any():
                        fg_rgb = arr[fg_mask, :3].astype(np.float32) / 255.0
                        fg_lum = float((0.2126 * fg_rgb[:, 0] + 0.7152 * fg_rgb[:, 1] + 0.0722 * fg_rgb[:, 2]).mean())
                    else:
                        fg_lum = 0.0
                    bg_rgb = (255, 255, 255, 255) if fg_lum < 0.5 else (17, 17, 17, 255)
                    bg = Image.new("RGBA", rgba.size, bg_rgb)
                    work = Image.alpha_composite(bg, rgba).convert("RGB")
                    if fg_lum >= 0.5:
                        work = ImageOps.invert(work)
                else:
                    work = im.convert("RGB")
                if needs_upscale:
                    work = work.resize((work.width * 2, work.height * 2), resample=Image.LANCZOS)
                fd, out_path = tempfile.mkstemp(prefix="rebar_ocr_prep_", suffix=".png")
                os.close(fd)
                work.save(out_path, format="PNG")
                return out_path
        except Exception:
            pass

    magick = _magick_bin()
    if not magick:
        return None

    try:
        has_alpha = False
        fg_lum = 0.0
        if is_png:
            op_proc = subprocess.run(
                [magick, target_path, "-format", "%[opaque]", "info:"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if op_proc.returncode == 0 and op_proc.stdout.strip().lower() == "false":
                has_alpha = True
                import numpy as np

                rgba_proc = subprocess.run(
                    [magick, target_path, "-sample", "128x128!", "-depth", "8", "-colorspace", "sRGB", "rgba:-"],
                    capture_output=True,
                    timeout=5.0,
                    check=False,
                )
                if rgba_proc.returncode == 0 and len(rgba_proc.stdout) == 128 * 128 * 4:
                    arr = np.frombuffer(rgba_proc.stdout, dtype=np.uint8).reshape(128, 128, 4)
                    fg_mask = arr[:, :, 3] > 32
                    if fg_mask.any():
                        fg_rgb = arr[fg_mask, :3].astype(np.float32) / 255.0
                        fg_lum = float((0.2126 * fg_rgb[:, 0] + 0.7152 * fg_rgb[:, 1] + 0.0722 * fg_rgb[:, 2]).mean())

        if not has_alpha and not needs_upscale:
            return None

        fd, out_path = tempfile.mkstemp(prefix="rebar_ocr_prep_", suffix=".png")
        os.close(fd)
        cmd = [magick, target_path]
        if has_alpha:
            if fg_lum < 0.5:
                cmd += ["-background", "white", "-alpha", "remove", "-alpha", "off"]
            else:
                cmd += ["-background", "#111111", "-alpha", "remove", "-alpha", "off", "-negate"]
        if needs_upscale:
            cmd += ["-filter", "Lanczos", "-resize", "200%"]
        cmd.append(out_path)
        proc = subprocess.run(cmd, capture_output=True, timeout=10.0, check=False)
        if proc.returncode == 0 and os.path.isfile(out_path):
            return out_path
        try:
            os.unlink(out_path)
        except OSError:
            pass
    except Exception:
        pass
    return None


def extract_ocr(
    image: ImagePayload,
    lang: str = "eng",
    user: str = "default",
    apply_personal: bool = True,
) -> OcrResult:
    """Run local Tesseract OCR in TSV mode to get lines, bboxes, and confidences."""
    t0 = time.perf_counter()
    tess = _tesseract_bin()
    if not tess:
        return OcrResult(
            available=False,
            backend=None,
            lang=lang,
            full_text="",
            lines=[],
            word_count=0,
            mean_confidence=0.0,
            low_confidence_warning=True,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error="tesseract binary not found",
        )

    safe_lang = re.sub(r"[^a-zA-Z0-9_+]", "", lang or "eng") or "eng"
    tmp_path = None
    prep_path = None
    try:
        target = image.file_path
        if not target or not os.path.isfile(target):
            ext = ".jpg" if image.fmt == "jpeg" else f".{image.fmt}"
            fd, tmp_path = tempfile.mkstemp(prefix="rebar_ocr_", suffix=ext)
            with os.fdopen(fd, "wb") as fh:
                fh.write(image.data)
            target = tmp_path

        prep_path = _prepare_ocr_image(image, target)
        ocr_target = prep_path or target

        cmd = [tess, ocr_target, "stdout", "-l", safe_lang, "--psm", "3", "tsv"]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=OCR_TIMEOUT_S,
            check=False,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if proc.returncode != 0:
            err = (proc.stderr or "").strip()[:240] or f"tesseract exited {proc.returncode}"
            return OcrResult(
                available=True,
                backend="tesseract",
                lang=safe_lang,
                full_text="",
                lines=[],
                word_count=0,
                mean_confidence=0.0,
                low_confidence_warning=True,
                latency_ms=latency_ms,
                error=err,
            )

        grouped: Dict[Tuple[int, int, int, int], List[Tuple[int, int, int, int, float, str]]] = {}
        order: List[Tuple[int, int, int, int]] = []
        all_confs: List[float] = []

        for idx, raw_line in enumerate(proc.stdout.splitlines()):
            if idx == 0:
                continue  # header
            cols = raw_line.split("\t")
            if len(cols) < 12:
                continue
            try:
                level = int(cols[0])
                if level != 5:
                    continue
                conf = float(cols[10])
                txt = cols[11].strip()
                if not txt:
                    continue
                # Drop ultra-low-confidence single-character OCR noise
                if conf < 20.0 and len(txt) <= 1:
                    continue
                key = (int(cols[1]), int(cols[2]), int(cols[3]), int(cols[4]))
                left, top, w, h = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
            except (ValueError, IndexError):
                continue
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append((left, top, w, h, conf, txt))
            if conf >= 0.0:
                all_confs.append(conf)

        lines: List[OcrLine] = []
        for lidx, key in enumerate(order, 1):
            words = grouped[key]
            text = " ".join(w[5] for w in words).strip()
            if not text:
                continue
            x0 = min(w[0] for w in words)
            y0 = min(w[1] for w in words)
            x1 = max(w[0] + w[2] for w in words)
            y1 = max(w[1] + w[3] for w in words)
            confs = [w[4] for w in words if w[4] >= 0.0]
            mean_c = sum(confs) / len(confs) if confs else 0.0
            lines.append(
                OcrLine(
                    line_index=lidx,
                    text=text,
                    confidence=mean_c,
                    bbox=(x0, y0, max(0, x1 - x0), max(0, y1 - y0)),
                    word_count=len(words),
                )
            )

        lines = _contextual_ocr_correct(lines)
        if apply_personal:
            try:
                from organ.ocr_self_train import apply_personal_ocr_model
                lines = apply_personal_ocr_model(lines, user=user)
            except Exception:
                pass
        full_text = "\n".join(ln.text for ln in lines)
        word_count = sum(ln.word_count for ln in lines)
        mean_conf = (sum(all_confs) / len(all_confs)) if all_confs else 0.0
        low_warn = (word_count == 0) or (mean_conf < 60.0)
        return OcrResult(
            available=True,
            backend="tesseract",
            lang=safe_lang,
            full_text=full_text,
            lines=lines,
            word_count=word_count,
            mean_confidence=mean_conf,
            low_confidence_warning=low_warn,
            latency_ms=latency_ms,
        )
    except subprocess.TimeoutExpired:
        return OcrResult(
            available=True,
            backend="tesseract",
            lang=safe_lang,
            full_text="",
            lines=[],
            word_count=0,
            mean_confidence=0.0,
            low_confidence_warning=True,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error=f"tesseract timed out after {OCR_TIMEOUT_S:.1f}s",
        )
    finally:
        for p in (prep_path, tmp_path):
            if p:
                try:
                    os.unlink(p)
                except OSError:
                    pass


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


# Compact general-purpose visual concept bank (~168 concepts across 3 buckets)
# Each entry: (bucket, dedup_group, label, prompt)
_CONCEPT_BANK: Tuple[Tuple[str, str, str, str], ...] = (
    # --- Bucket 1: subjects_objects (animals, people, vehicles, food, everyday objects) ---
    ("subjects_objects", "feline", "cats/kittens", "This is a photo of a cat or kitten."),
    ("subjects_objects", "canine", "dogs/puppies", "This is a photo of a dog or puppy."),
    ("subjects_objects", "bird", "birds", "This is a photo of a bird."),
    ("subjects_objects", "equine", "horses", "This is a photo of a horse or pony."),
    ("subjects_objects", "bovine", "cows/cattle", "This is a photo of a cow or cattle."),
    ("subjects_objects", "sheep", "sheep/lambs", "This is a photo of a sheep or lamb."),
    ("subjects_objects", "deer", "deer", "This is a photo of a deer."),
    ("subjects_objects", "bear", "bears", "This is a photo of a bear."),
    ("subjects_objects", "elephant", "elephants", "This is a photo of an elephant."),
    ("subjects_objects", "big_cat", "lions/tigers", "This is a photo of a lion or tiger."),
    ("subjects_objects", "primate", "monkeys/apes", "This is a photo of a monkey or ape."),
    ("subjects_objects", "rabbit", "rabbits", "This is a photo of a rabbit or bunny."),
    ("subjects_objects", "fish", "fish", "This is a photo of a fish or aquarium."),
    ("subjects_objects", "insect", "butterflies/insects", "This is a photo of a butterfly or insect."),
    ("subjects_objects", "waterfowl", "ducks/swans", "This is a photo of a duck or swan."),
    ("subjects_objects", "raptor", "owls/eagles", "This is a photo of an owl or eagle."),
    ("subjects_objects", "reptile", "frogs/turtles", "This is a photo of a frog or turtle."),
    ("subjects_objects", "canid_wild", "foxes/wolves", "This is a photo of a fox or wolf."),
    ("subjects_objects", "penguin", "penguins", "This is a photo of a penguin."),
    ("subjects_objects", "marine_mammal", "dolphins/whales", "This is a photo of a dolphin or whale."),
    ("subjects_objects", "person", "a person/portrait", "This is a photo of a person or human portrait."),
    ("subjects_objects", "crowd", "a group of people", "This is a photo of a group of people or a crowd."),
    ("subjects_objects", "child", "a baby/child", "This is a photo of a baby or young child."),
    ("subjects_objects", "meeting", "people in a meeting", "This is a photo of people in a meeting or conversation."),
    ("subjects_objects", "desk_worker", "a person at a desk", "This is a photo of a person working at a desk."),
    ("subjects_objects", "performer", "a musician/singer", "This is a photo of a musician or singer performing."),
    ("subjects_objects", "athlete", "an athlete/runner", "This is a photo of an athlete or runner."),
    ("subjects_objects", "cooking", "a chef/person cooking", "This is a photo of a chef or person cooking."),
    ("subjects_objects", "steam_train", "a steam train/locomotive", "This is a photo of a steam train or locomotive."),
    ("subjects_objects", "modern_train", "a passenger train/subway", "This is a photo of a modern passenger train or subway."),
    ("subjects_objects", "car", "a car/automobile", "This is a photo of a car or automobile."),
    ("subjects_objects", "truck", "a truck/van", "This is a photo of a truck or van."),
    ("subjects_objects", "bus", "a bus", "This is a photo of a bus."),
    ("subjects_objects", "motorcycle", "a motorcycle/scooter", "This is a photo of a motorcycle or scooter."),
    ("subjects_objects", "bicycle", "a bicycle", "This is a photo of a bicycle."),
    ("subjects_objects", "airplane", "an airplane/jet", "This is a photo of an airplane or jet."),
    ("subjects_objects", "helicopter", "a helicopter", "This is a photo of a helicopter."),
    ("subjects_objects", "boat", "a boat/ship", "This is a photo of a boat or ship."),
    ("subjects_objects", "sailboat", "a sailboat/yacht", "This is a photo of a sailboat or yacht."),
    ("subjects_objects", "tractor", "a tractor/farm vehicle", "This is a photo of a tractor or farm vehicle."),
    ("subjects_objects", "rocket", "a rocket/spacecraft", "This is a photo of a rocket or spacecraft."),
    ("subjects_objects", "pizza", "pizza", "This is a photo of pizza."),
    ("subjects_objects", "sandwich", "a burger/sandwich", "This is a photo of a burger or sandwich."),
    ("subjects_objects", "pasta", "pasta/noodles", "This is a photo of pasta or noodles."),
    ("subjects_objects", "sushi", "sushi", "This is a photo of sushi."),
    ("subjects_objects", "salad", "a salad/vegetables", "This is a photo of a salad or fresh vegetables."),
    ("subjects_objects", "fruit", "fresh fruit", "This is a photo of fresh fruit."),
    ("subjects_objects", "bakery", "bread/pastries", "This is a photo of bread, croissants, or pastries."),
    ("subjects_objects", "dessert", "cake/dessert", "This is a photo of cake, pie, or dessert."),
    ("subjects_objects", "ice_cream", "ice cream", "This is a photo of ice cream."),
    ("subjects_objects", "soup", "a bowl of soup", "This is a photo of a bowl of soup or stew."),
    ("subjects_objects", "meat", "steak/grilled meat", "This is a photo of steak or grilled meat."),
    ("subjects_objects", "breakfast", "eggs/breakfast", "This is a photo of breakfast with eggs or pancakes."),
    ("subjects_objects", "cheese", "cheese", "This is a photo of cheese."),
    ("subjects_objects", "coffee", "coffee/espresso", "This is a photo of a cup of coffee or espresso."),
    ("subjects_objects", "tea", "tea", "This is a photo of a cup of tea or teapot."),
    ("subjects_objects", "wine", "wine/cocktails", "This is a photo of a glass of wine or cocktail."),
    ("subjects_objects", "beer", "beer", "This is a photo of a glass or bottle of beer."),
    ("subjects_objects", "chocolate", "chocolate/candy", "This is a photo of chocolate or candy."),
    ("subjects_objects", "flowers", "flowers/bouquet", "This is a photo of flowers or a bouquet."),
    ("subjects_objects", "trees", "trees/forest", "This is a photo of trees or a forest."),
    ("subjects_objects", "books", "books/bookshelf", "This is a photo of books or a bookshelf."),
    ("subjects_objects", "guitar", "a guitar", "This is a photo of a guitar."),
    ("subjects_objects", "piano", "a piano/keyboard", "This is a photo of a piano or musical keyboard."),
    ("subjects_objects", "violin", "a violin/cello", "This is a photo of a violin or cello."),
    ("subjects_objects", "drums", "drums", "This is a photo of drums or percussion instruments."),
    ("subjects_objects", "clock", "a clock/watch", "This is a photo of a clock or wristwatch."),
    ("subjects_objects", "glasses", "eyeglasses/sunglasses", "This is a photo of eyeglasses or sunglasses."),
    ("subjects_objects", "camera", "a camera", "This is a photo of a camera or lens."),
    ("subjects_objects", "audio", "headphones/speakers", "This is a photo of headphones or audio speakers."),
    ("subjects_objects", "chair", "a chair/sofa", "This is a photo of a chair, armchair, or sofa."),
    ("subjects_objects", "table", "a table/desk", "This is a photo of a wooden table or desk."),
    ("subjects_objects", "bed", "a bed/bedroom", "This is a photo of a bed or bedroom."),
    ("subjects_objects", "lamp", "a lamp/light fixture", "This is a photo of a lamp or light fixture."),
    ("subjects_objects", "cup", "a cup/mug", "This is a photo of a cup or ceramic mug."),
    ("subjects_objects", "bottle", "a bottle/jar", "This is a photo of a glass bottle or jar."),
    ("subjects_objects", "shoes", "shoes/sneakers", "This is a photo of shoes, boots, or sneakers."),
    ("subjects_objects", "hat", "a hat/cap", "This is a photo of a hat or cap."),
    ("subjects_objects", "bag", "a backpack/bag", "This is a photo of a backpack, handbag, or suitcase."),
    ("subjects_objects", "umbrella", "an umbrella", "This is a photo of an umbrella."),
    ("subjects_objects", "ball", "a sports ball", "This is a photo of a soccer ball, basketball, or sports ball."),
    ("subjects_objects", "candle", "a candle/fire", "This is a photo of a lit candle or campfire."),
    ("subjects_objects", "tools", "tools/hardware", "This is a photo of hand tools, wrenches, or hardware."),
    ("subjects_objects", "statue", "a statue/sculpture", "This is a photo of a statue or sculpture."),
    ("subjects_objects", "artwork", "a framed painting", "This is a photo of a painting or framed artwork."),
    ("subjects_objects", "money", "coins/currency", "This is a photo of coins or paper money."),
    ("subjects_objects", "keys", "keys/padlock", "This is a photo of keys or a padlock."),
    ("subjects_objects", "stationery", "pens/notebooks", "This is a photo of pens, pencils, notebooks, or stationery."),
    ("subjects_objects", "toy", "a toy/stuffed animal", "This is a photo of a toy or stuffed animal."),
    ("subjects_objects", "flag", "a flag", "This is a photo of a flag."),
    ("subjects_objects", "railroad", "railroad tracks/station", "This is a photo of railroad tracks or a train station."),
    ("subjects_objects", "squirrel", "a squirrel", "This is a photo of a squirrel."),
    ("subjects_objects", "snake_lizard", "a lizard/snake", "This is a photo of a lizard or snake."),
    ("subjects_objects", "tacos", "tacos/burritos", "This is a photo of tacos or burritos."),
    ("subjects_objects", "rice_curry", "rice/curry", "This is a photo of rice or curry."),
    ("subjects_objects", "juice_water", "a glass of water/juice", "This is a photo of a glass of water or fruit juice."),
    ("subjects_objects", "mirror", "a mirror", "This is a photo of a mirror."),
    ("subjects_objects", "window", "a window/curtains", "This is a photo of a window with curtains or blinds."),
    ("subjects_objects", "stairs", "stairs/staircase", "This is a photo of stairs or a staircase."),
    ("subjects_objects", "skateboard", "a skateboard/surfboard", "This is a photo of a skateboard or surfboard."),
    ("subjects_objects", "gift", "a gift box/present", "This is a photo of a wrapped gift box or present."),
    ("subjects_objects", "balloons", "balloons", "This is a photo of colorful balloons."),
    ("subjects_objects", "fireworks", "fireworks", "This is a photo of fireworks in the sky."),
    ("subjects_objects", "emergency_vehicle", "an ambulance/fire truck", "This is a photo of an ambulance, police car, or fire truck."),
    # --- Bucket 2: scenes_documents (places, nature, architecture, tech, UI, charts, docs) ---
    ("scenes_documents", "building", "buildings/architecture", "This is a photo of a building or architecture."),
    ("scenes_documents", "house", "a house/cottage", "This is a photo of a house or cottage."),
    ("scenes_documents", "castle", "a castle/monument", "This is a photo of a castle or historic monument."),
    ("scenes_documents", "church", "a church/temple", "This is a photo of a church, temple, or cathedral."),
    ("scenes_documents", "bridge", "a bridge", "This is a photo of a bridge."),
    ("scenes_documents", "city", "a city street/skyline", "This is a photo of a city street or urban skyline."),
    ("scenes_documents", "mountain", "mountains", "This is a photo of mountains or a mountain landscape."),
    ("scenes_documents", "beach", "a beach/ocean", "This is a photo of a beach, waves, or ocean."),
    ("scenes_documents", "lake", "a lake/river", "This is a photo of a lake, river, or waterfall."),
    ("scenes_documents", "desert", "a desert/canyon", "This is a photo of a desert or canyon."),
    ("scenes_documents", "snow", "snow/winter scenery", "This is a photo of snow or winter scenery."),
    ("scenes_documents", "sunset", "a sunset/sunrise", "This is a photo of a sunset or sunrise sky."),
    ("scenes_documents", "sky", "clouds/blue sky", "This is a photo of clouds and blue sky."),
    ("scenes_documents", "night_sky", "stars/night sky", "This is a photo of stars, moon, or night sky."),
    ("scenes_documents", "garden", "a garden/park", "This is a photo of a garden or public park."),
    ("scenes_documents", "farm", "a farm/countryside", "This is a photo of a farm, barn, or countryside field."),
    ("scenes_documents", "kitchen", "a kitchen/dining room", "This is a photo of a kitchen or dining room interior."),
    ("scenes_documents", "living_room", "a living room/interior", "This is a photo of a living room or indoor home interior."),
    ("scenes_documents", "office", "an office/workspace", "This is a photo of an office or desk workspace."),
    ("scenes_documents", "library", "a library/bookstore", "This is a photo of a library or bookstore."),
    ("scenes_documents", "cafe", "a cafe/restaurant", "This is a photo of a cafe or restaurant."),
    ("scenes_documents", "store", "a store/market", "This is a photo of a store, shop, or market."),
    ("scenes_documents", "road", "a road/highway", "This is a photo of a road or highway."),
    ("scenes_documents", "street_sign", "a street sign/traffic light", "This is a photo of a street sign or traffic light."),
    ("scenes_documents", "factory", "industrial machinery/factory", "This is a photo of industrial machinery or a factory."),
    ("scenes_documents", "laptop", "a laptop/computer", "This is a photo of a laptop or desktop computer."),
    ("scenes_documents", "phone", "a smartphone/tablet", "This is a photo of a smartphone or tablet screen."),
    ("scenes_documents", "monitor", "a computer monitor/keyboard", "This is a photo of a computer monitor and keyboard."),
    ("scenes_documents", "circuit", "a circuit board/electronics", "This is a photo of a circuit board or electronic hardware."),
    ("scenes_documents", "robot", "a robot/drone", "This is a photo of a robot or drone."),
    ("scenes_documents", "chart", "a chart/graph", "This is a photo of a bar chart, line graph, or pie chart."),
    ("scenes_documents", "flowchart", "a flowchart/diagram", "This is a photo of a flowchart, architecture diagram, or node graph."),
    ("scenes_documents", "code_editor", "a code editor/terminal", "This is a photo of a code editor, source code, or terminal window."),
    ("scenes_documents", "spreadsheet", "a spreadsheet/table", "This is a photo of a spreadsheet or data table."),
    ("scenes_documents", "receipt", "a receipt/invoice", "This is a photo of a paper receipt or invoice."),
    ("scenes_documents", "app_ui", "a web/app user interface", "This is a photo of a web or desktop application user interface."),
    ("scenes_documents", "chat_ui", "a chat/messaging interface", "This is a photo of a chat or messaging application interface."),
    ("scenes_documents", "map", "a world/geographic map", "This is a photo of a world map or geographic map."),
    ("scenes_documents", "calendar", "a calendar/schedule", "This is a photo of a calendar or schedule."),
    ("scenes_documents", "whiteboard", "a whiteboard/blackboard", "This is a photo of a whiteboard or blackboard with writing."),
    ("scenes_documents", "newspaper", "a newspaper/magazine", "This is a photo of a newspaper or magazine page."),
    ("scenes_documents", "handwriting", "a handwritten note/letter", "This is a photo of a handwritten note or letter."),
    ("scenes_documents", "form_doc", "a printed form/document", "This is a photo of a printed form or text document."),
    ("scenes_documents", "barcode", "a QR code/barcode", "This is a photo of a QR code or barcode."),
    ("scenes_documents", "xray", "a medical scan/X-ray", "This is a photo of a medical scan or X-ray."),
    ("scenes_documents", "logo", "a graphic logo/icon", "This is a photo of a graphic logo or icon."),
    ("scenes_documents", "classroom", "a classroom/lecture hall", "This is a photo of a classroom or lecture hall."),
    ("scenes_documents", "airport", "an airport/terminal", "This is a photo of an airport terminal or runway."),
    ("scenes_documents", "harbor", "a harbor/marina", "This is a photo of a harbor, dock, or marina."),
    ("scenes_documents", "museum", "a museum/art gallery", "This is a photo of a museum or art gallery."),
    ("scenes_documents", "concert", "a concert/stage", "This is a photo of a concert stage or live performance."),
    ("scenes_documents", "laboratory", "a laboratory/science lab", "This is a photo of a science laboratory or lab equipment."),
    ("scenes_documents", "slides", "a slide presentation", "This is a photo of a presentation slide deck."),
    # --- Bucket 3: style_medium (visual medium / photographic or graphic style) ---
    ("style_medium", "style_vintage", "Vintage sepia or black-and-white photograph", "This is a vintage sepia or black-and-white photograph."),
    ("style_medium", "style_color_photo", "Color photograph", "This is a color photograph."),
    ("style_medium", "style_screenshot", "Digital screenshot", "This is a digital screenshot of a computer or phone screen."),
    ("style_medium", "style_illustration", "Illustration or drawing", "This is an illustration, sketch, or drawing."),
    ("style_medium", "style_painting", "Painting or fine art", "This is an oil painting, watercolor, or fine art."),
    ("style_medium", "style_3d", "3D render or CGI", "This is a 3D computer-generated render."),
    ("style_medium", "style_scanned", "Scanned document", "This is a scanned paper document."),
    ("style_medium", "style_diagram", "Technical diagram or schematic", "This is a technical diagram or schematic."),
    ("style_medium", "style_cartoon", "Cartoon or comic", "This is a cartoon, comic strip, or anime artwork."),
    ("style_medium", "style_macro", "Macro close-up photograph", "This is a macro close-up photograph."),
    ("style_medium", "style_aerial", "Aerial or satellite view", "This is an aerial or satellite photograph."),
    ("style_medium", "style_blank", "Blank solid color canvas", "This is a blank solid color canvas with no objects."),
)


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
    sims = img_vec @ mat.T
    if backend.startswith("siglip"):
        logits = np.clip(sims * scale + bias, -60.0, 60.0)
        cals = 1.0 / (1.0 + np.exp(-logits))
    else:
        cals = np.clip((sims - 0.15) / 0.20, 0.0, 1.0)

    is_solid_blank = (
        image.pixel_stats is not None and image.pixel_stats.contrast_std < 0.015
    )

    style_indices = [i for i, b in enumerate(buckets) if b == "style_medium"]
    subj_indices = [i for i, b in enumerate(buckets) if b != "style_medium"]
    style_indices.sort(key=lambda i: float(sims[i]), reverse=True)
    subj_indices.sort(key=lambda i: float(sims[i]), reverse=True)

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


def compute_visual_embedding(image: ImagePayload, ocr: OcrResult) -> Tuple[List[float], str]:
    """Compute an L2-normalized image embedding (local SigLIP2/SigLIP/CLIP if cached, else 64-d structural)."""
    try:
        backend, _feats, vec = _encode_image_features(image)
        if backend is not None and vec is not None:
            return vec, backend
    except Exception:
        pass

    # Deterministic 64-dim visual + spatial layout + OCR descriptor
    vec = [0.0] * 64
    w = max(1, image.width)
    h = max(1, image.height)
    vec[0] = min(3.0, image.aspect_ratio) / 3.0
    vec[1] = min(1.0, math.log2(max(2, w)) / 13.0)
    vec[2] = min(1.0, math.log2(max(2, h)) / 13.0)
    vec[3] = 1.0 if image.orientation == "landscape" else 0.0
    vec[4] = 1.0 if image.orientation == "portrait" else 0.0
    vec[5] = 1.0 if image.orientation == "square" else 0.0

    if image.pixel_stats is not None:
        vec[6], vec[7], vec[8] = image.pixel_stats.mean_rgb
        vec[9] = image.pixel_stats.luminance
        vec[10] = image.pixel_stats.contrast_std
        vec[11] = 1.0 if image.pixel_stats.theme == "light" else 0.0
        vec[12] = 1.0 if image.pixel_stats.theme == "dark" else 0.0
        vec[13] = 1.0 if image.pixel_stats.theme == "midtone" else 0.0

    # OCR density & confidence
    vec[14] = min(1.0, ocr.word_count / 200.0)
    vec[15] = min(1.0, len(ocr.lines) / 50.0)
    vec[16] = max(0.0, min(1.0, ocr.mean_confidence / 100.0))

    # 4x4 spatial text occupancy grid (dims 17..32)
    for ln in ocr.lines:
        lx, ly, lw, lh = ln.bbox
        cx = (lx + lw * 0.5) / w
        cy = (ly + lh * 0.5) / h
        gx = min(3, max(0, int(cx * 4)))
        gy = min(3, max(0, int(cy * 4)))
        vec[17 + gy * 4 + gx] += 1.0
    grid_max = max(vec[17:33]) if any(vec[17:33]) else 1.0
    for idx in range(17, 33):
        vec[idx] /= grid_max

    # Textual / structural cue densities (dims 33..47)
    txt = ocr.full_text
    n_chars = max(1, len(txt))
    vec[33] = sum(1 for c in txt if c.isdigit()) / n_chars
    vec[34] = sum(1 for c in txt if c in "{}[]();:=<>_") / n_chars
    vec[35] = sum(1 for c in txt if c.isupper()) / n_chars
    vec[36] = min(1.0, len(_CURRENCY_RE.findall(txt)) / 8.0)
    vec[37] = min(1.0, len(_DATE_RE.findall(txt)) / 8.0)
    vec[38] = min(1.0, len(_CODE_HINT_RE.findall(txt)) / 8.0)
    vec[39] = min(1.0, len(_UI_HINT_RE.findall(txt)) / 6.0)
    vec[40] = min(1.0, len(_DIAGRAM_HINT_RE.findall(txt)) / 6.0)
    vec[41] = min(1.0, len(_RECEIPT_HINT_RE.findall(txt)) / 6.0)

    # Line length distribution & tabular alignment (dims 42..47)
    if ocr.lines:
        avg_words = ocr.word_count / len(ocr.lines)
        vec[42] = min(1.0, avg_words / 15.0)
        left_buckets = len({ln.bbox[0] // max(1, w // 12) for ln in ocr.lines})
        vec[43] = min(1.0, left_buckets / 6.0)
        wide_lines = sum(1 for ln in ocr.lines if ln.word_count >= 8) / len(ocr.lines)
        vec[44] = wide_lines
        short_lines = sum(1 for ln in ocr.lines if ln.word_count <= 3) / len(ocr.lines)
        vec[45] = short_lines

    # Format one-hot (dims 48..52)
    if image.fmt in SUPPORTED_FORMATS:
        vec[48 + SUPPORTED_FORMATS.index(image.fmt)] = 1.0

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec], "structural_64d"


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return round(dot / (na * nb), 6)


def _structural_category_scores(
    image: ImagePayload,
    ocr: OcrResult,
) -> Tuple[Dict[str, float], List[str]]:
    """Score default visual categories strictly from verified image + OCR cues."""
    txt = ocr.full_text
    cues: List[str] = []
    scores: Dict[str, float] = {lbl: 0.05 for lbl in DEFAULT_VISUAL_LABELS}

    wc = ocr.word_count
    n_lines = len(ocr.lines)

    if wc < 4:
        scores["photo_or_non_text"] += 0.85
        cues.append(f"low_ocr_words({wc})")
        return scores, cues

    currency_hits = len(_CURRENCY_RE.findall(txt))
    date_hits = len(_DATE_RE.findall(txt))
    code_hits = len(_CODE_HINT_RE.findall(txt))
    ui_hits = len(_UI_HINT_RE.findall(txt))
    diag_hits = len(_DIAGRAM_HINT_RE.findall(txt))
    receipt_hits = len(_RECEIPT_HINT_RE.findall(txt))

    # UI screenshot cues
    if ui_hits >= 1:
        scores["screenshot_ui"] += min(0.65, 0.20 * ui_hits)
        cues.append(f"ui_chrome_terms({ui_hits})")
    if image.orientation == "landscape" and image.width >= 1000 and n_lines >= 8:
        scores["screenshot_ui"] += 0.20
        cues.append(f"desktop_aspect({image.width}x{image.height})")
    # Sidebar-like left column + main pane
    if ocr.lines:
        left_col = sum(1 for ln in ocr.lines if ln.bbox[0] < image.width * 0.25)
        right_col = sum(1 for ln in ocr.lines if ln.bbox[0] >= image.width * 0.25)
        if left_col >= 4 and right_col >= 4:
            scores["screenshot_ui"] += 0.18
            cues.append("two_pane_layout")

    # Receipt / invoice / expense ledger cues
    if currency_hits >= 2:
        scores["receipt_invoice"] += min(0.55, 0.12 * currency_hits)
        scores["table_spreadsheet"] += min(0.35, 0.07 * currency_hits)
        cues.append(f"currency_amounts({currency_hits})")
    if receipt_hits >= 2:
        scores["receipt_invoice"] += min(0.45, 0.12 * receipt_hits)
        cues.append(f"financial_terms({receipt_hits})")
    if date_hits >= 2 and currency_hits >= 2:
        scores["receipt_invoice"] += 0.18
        scores["table_spreadsheet"] += 0.22
        cues.append(f"dated_rows({date_hits})")

    # Code snippet cues
    if code_hits >= 2:
        scores["code_snippet"] += min(0.75, 0.18 * code_hits)
        cues.append(f"code_tokens({code_hits})")
    punct_ratio = sum(1 for c in txt if c in "{}[]();:=<>_") / max(1, len(txt))
    if punct_ratio >= 0.045:
        scores["code_snippet"] += 0.22
        cues.append(f"code_punct_ratio({punct_ratio:.3f})")

    # Diagram / chart cues
    if diag_hits >= 2:
        scores["diagram_chart"] += min(0.65, 0.16 * diag_hits)
        cues.append(f"diagram_terms({diag_hits})")

    # Document text cues
    if n_lines >= 3:
        avg_w = wc / n_lines
        if avg_w >= 7.0 and code_hits < 2 and currency_hits < 2:
            scores["document_text"] += 0.48
            cues.append(f"prose_line_avg({avg_w:.1f}_words)")
        elif wc >= 15:
            scores["document_text"] += 0.18

    # Table / spreadsheet cues
    if n_lines >= 4:
        numeric_lines = sum(1 for ln in ocr.lines if re.search(r"\d+(?:[.,]\d+)?", ln.text))
        if numeric_lines >= 3 and (numeric_lines / n_lines) >= 0.35:
            scores["table_spreadsheet"] += 0.30
            cues.append(f"numeric_rows({numeric_lines}/{n_lines})")

    return scores, cues


def classify_image(
    image: ImagePayload,
    ocr: OcrResult,
    labels: Optional[Sequence[str]] = None,
    cq_backend: Any = None,
) -> ClassificationResult:
    """Zero-shot classify or route an image against default or custom labels."""
    target_labels = [str(x).strip() for x in (labels or DEFAULT_VISUAL_LABELS) if str(x).strip()]
    if not target_labels:
        target_labels = list(DEFAULT_VISUAL_LABELS)

    # Tier A: Local SigLIP2 / SigLIP / CLIP zero-shot classification if weights are cached
    try:
        clip_backend, img_feats, _vec = _encode_image_features(image)
        if clip_backend is not None and img_feats is not None:
            import torch

            prompts = [
                f"This is a photo of {DEFAULT_LABEL_DESCRIPTIONS.get(lbl, lbl)}."
                for lbl in target_labels
            ]
            txt_feats = _encode_text_prompts(prompts)
            model = _CLIP_STATE.get("model")
            if txt_feats is not None and model is not None:
                with torch.no_grad():
                    scale = model.logit_scale.exp() if hasattr(model, "logit_scale") else 1.0
                    logits = (img_feats @ txt_feats.t()) * scale
                    if getattr(model, "logit_bias", None) is not None:
                        logits = logits + model.logit_bias
                    probs = logits.softmax(dim=-1)[0].detach().cpu().tolist()
                cues = [f"zero_shot_{clip_backend}"]
                if ocr.available and ocr.word_count == 0:
                    # Guard against sepia/grayscale photos being misclassified as prose/tables
                    penalties = {
                        "document_text": 0.25,
                        "table_spreadsheet": 0.25,
                        "receipt_invoice": 0.35,
                        "code_snippet": 0.35,
                        "screenshot_ui": 0.45,
                        "photo_or_non_text": 1.5,
                    }
                    if any(lbl in penalties for lbl in target_labels):
                        probs = [
                            p * penalties.get(lbl, 1.0)
                            for lbl, p in zip(target_labels, probs)
                        ]
                        total_p = sum(probs) or 1.0
                        probs = [p / total_p for p in probs]
                        cues.append("ocr_words_zero_photo_guard")
                ranked = sorted(
                    [{"label": lbl, "score": round(float(p), 4)} for lbl, p in zip(target_labels, probs)],
                    key=lambda x: x["score"],
                    reverse=True,
                )
                return ClassificationResult(
                    top_label=ranked[0]["label"],
                    confidence=ranked[0]["score"],
                    scores=ranked,
                    backend=clip_backend,
                    cues=cues,
                )
    except Exception:
        pass

    # Tier B: Grounded structural + OCR + optional CQ core semantic routing
    struct_scores, cues = _structural_category_scores(image, ocr)
    using_default = all(lbl in DEFAULT_LABEL_DESCRIPTIONS for lbl in target_labels)

    if using_default:
        raw = [struct_scores.get(lbl, 0.05) for lbl in target_labels]
        total = sum(raw) or 1.0
        ranked = sorted(
            [{"label": lbl, "score": round(val / total, 4)} for lbl, val in zip(target_labels, raw)],
            key=lambda x: x["score"],
            reverse=True,
        )
        return ClassificationResult(
            top_label=ranked[0]["label"],
            confidence=ranked[0]["score"],
            scores=ranked,
            backend="tesseract+structural" if ocr.available else "structural",
            cues=cues,
        )

    # Custom caller-supplied labels: score against grounded visual + OCR summary
    summary = (
        f"{image.fmt} {image.width}x{image.height} {image.orientation} "
        f"{(image.pixel_stats.theme if image.pixel_stats else '')} "
        f"{ocr.full_text[:600]}"
    ).strip()

    backend_used = "tesseract+structural" if ocr.available else "structural"
    raw_scores: List[float] = []
    if cq_backend is not None and hasattr(cq_backend, "route_tool"):
        try:
            _best, cq_scores = cq_backend.route_tool(summary, target_labels)
            raw_scores = [max(0.0, float(s)) for s in cq_scores]
            backend_used = "tesseract+structural+cq"
        except Exception:
            raw_scores = []

    if not raw_scores:
        q_toks = {m.group(0).lower() for m in _WORD_RE.finditer(summary) if len(m.group(0)) > 1}
        for lbl in target_labels:
            l_toks = {m.group(0).lower() for m in _WORD_RE.finditer(lbl) if len(m.group(0)) > 1}
            if not q_toks or not l_toks:
                raw_scores.append(0.0)
            else:
                inter = len(q_toks & l_toks)
                raw_scores.append(inter / math.sqrt(len(q_toks) * len(l_toks)))

    # Softmax / normalize cleanly
    total = sum(raw_scores)
    if total > 0:
        norm_scores = [s / total for s in raw_scores]
    else:
        norm_scores = [1.0 / len(target_labels)] * len(target_labels)
    ranked = sorted(
        [{"label": lbl, "score": round(float(sc), 4)} for lbl, sc in zip(target_labels, norm_scores)],
        key=lambda x: x["score"],
        reverse=True,
    )
    return ClassificationResult(
        top_label=ranked[0]["label"],
        confidence=ranked[0]["score"],
        scores=ranked,
        backend=backend_used,
        cues=cues,
    )


def _content_tokens(text: str) -> List[str]:
    return [
        m.group(0).lower()
        for m in _WORD_RE.finditer(text or "")
        if len(m.group(0)) > 1 and m.group(0).lower() not in _STOPWORDS
    ]


def _ocr_spans(ocr: OcrResult, max_spans: int = 40) -> List[EvidenceSpan]:
    """Convert OCR lines into line-level `EvidenceSpan`s for verify-first QA."""
    spans: List[EvidenceSpan] = []
    for ln in ocr.lines[:max_spans]:
        spans.append(
            EvidenceSpan(
                span_id=f"ocr_L{ln.line_index}",
                source="image:ocr",
                text=ln.text,
                retrieval_score=round(ln.confidence / 100.0, 4),
                line_start=ln.line_index,
                line_end=ln.line_index,
            )
        )
    return spans


def _cross_reference_records(ctl: Any, ocr_text: str, question: str) -> List[Dict[str, Any]]:
    """Optionally cross-reference OCR tokens against the user's Rebar SQLite records."""
    if ctl is None or not ocr_text:
        return []
    store = getattr(ctl, "store", None)
    if store is None or not hasattr(store, "list_records"):
        return []
    try:
        rows = store.list_records()
    except Exception:
        return []
    ocr_toks = set(_content_tokens(ocr_text))
    q_toks = set(_content_tokens(question))
    matches: List[Dict[str, Any]] = []
    for row in rows[:200]:
        if not isinstance(row, dict):
            continue
        blob = " ".join(str(v) for v in row.values() if v is not None)
        r_toks = set(_content_tokens(blob))
        overlap = r_toks & ocr_toks
        if len(overlap) >= 2 or (q_toks and (r_toks & q_toks) and overlap):
            matches.append({
                "id": row.get("id"),
                "table": row.get("table") or row.get("kind") or "record",
                "overlap": sorted(overlap)[:6],
                "preview": blob[:160],
            })
            if len(matches) >= 5:
                break
    return matches


def _format_image_header(image: ImagePayload, classification: ClassificationResult) -> str:
    color_part = ""
    if image.pixel_stats is not None:
        color_part = f", {image.pixel_stats.theme} theme (luminance {image.pixel_stats.luminance:.2f})"
    return (
        f"**Image**: `{image.fmt.upper()}` {image.width}x{image.height} "
        f"({image.orientation}{color_part}) · **Type**: `{classification.top_label}` "
        f"({classification.confidence:.0%}, `{classification.backend}`)"
    )


def answer_visual_question(
    image: ImagePayload,
    ocr: OcrResult,
    classification: ClassificationResult,
    question: str = "",
    ctl: Any = None,
    cq_backend: Any = None,
) -> VisualAnswer:
    """Answer a question strictly grounded in verified image metadata & OCR spans."""
    q = (question or "").strip()
    q_low = q.lower()
    header = _format_image_header(image, classification)
    matched_records = _cross_reference_records(ctl, ocr.full_text, q)

    # 1. Explicit metadata / resolution / format / color question
    if re.search(
        r"\b(?:dimensions?|resolution|width|height|how big|file size|format|aspect ratio|orientation|dark mode|light mode|theme)\b",
        q_low,
    ):
        ans = (
            f"The image is a {image.fmt.upper()} ({image.width}x{image.height} px, "
            f"{image.orientation}, {image.byte_size:,} bytes)."
        )
        if image.pixel_stats is not None:
            r, g, b = image.pixel_stats.mean_rgb
            ans += (
                f" Mean RGB is ({r:.2f}, {g:.2f}, {b:.2f}), luminance "
                f"{image.pixel_stats.luminance:.2f} ({image.pixel_stats.theme} theme)."
            )
        md = f"{header}\n\n{ans}"
        return VisualAnswer(
            answered=True,
            abstained=False,
            answer=ans,
            markdown=md,
            reason="metadata_grounded",
            citations=[{"source": "image:header", "text": ans}],
            matched_records=matched_records,
        )

    # 2. Explicit classification / category question
    if re.search(r"\b(?:what kind|what type|classify|category|is this a)\b", q_low):
        top3 = ", ".join(f"`{s['label']}` ({s['score']:.0%})" for s in classification.scores[:3])
        cues_str = ", ".join(classification.cues) if classification.cues else "image metadata"
        ans = f"Classified as `{classification.top_label}` ({classification.confidence:.0%}). Top scores: {top3}. Grounded cues: {cues_str}."
        md = f"{header}\n\n{ans}"
        return VisualAnswer(
            answered=True,
            abstained=False,
            answer=ans,
            markdown=md,
            reason="classification_grounded",
            citations=[{"source": f"image:classifier:{classification.backend}", "text": cues_str}],
            matched_records=matched_records,
        )

    # 3. Explicit transcribe / read text request (only when not asking "say about <topic>")
    if re.search(
        r"\b(?:transcribe|ocr|extract text|read the text|what text)\b"
        r"|\bwhat does (?:it|this|the image) say\s*[?!.]*$",
        q_low,
    ):
        if ocr.word_count == 0:
            ans = (
                "No readable text was detected in this image by local OCR (`tesseract`). "
                "I cannot transcribe text that is not present or legible."
            )
            return VisualAnswer(
                answered=False,
                abstained=True,
                answer=ans,
                markdown=f"{header}\n\n{ans}",
                reason="no_ocr_text",
                citations=[],
                matched_records=matched_records,
            )
        excerpt_lines = [f"- `[L{ln.line_index}]` {ln.text}" for ln in ocr.lines[:30]]
        more = f"\n- ... ({len(ocr.lines) - 30} more lines)" if len(ocr.lines) > 30 else ""
        ans = ocr.full_text[:1500]
        md = (
            f"{header}\n\n"
            f"**Extracted text** ({ocr.word_count} words, {len(ocr.lines)} lines, "
            f"mean OCR confidence {ocr.mean_confidence:.1f}%):\n"
            + "\n".join(excerpt_lines)
            + more
        )
        cites = [{"source": f"image:ocr:L{ln.line_index}", "text": ln.text} for ln in ocr.lines[:10]]
        return VisualAnswer(
            answered=True,
            abstained=False,
            answer=ans,
            markdown=md,
            reason="ocr_transcription",
            citations=cites,
            matched_records=matched_records,
        )

    # 4. General description / no specific question
    is_general = (not q) or bool(
        re.match(
            r"^(?:(?:please\s+)?(?:describe|summarize|explain|inspect|analyze|look at|check)\s+"
            r"(?:(?:this|the)\s+(?:image|picture|photo|screenshot|attachment)|this|it|what(?:'s| is)\s+(?:in\s+)?(?:this|the)\s+(?:image|picture|photo|screenshot|attachment)|what\s+you\s+see)"
            r"|(?:tell\s+me\s+)?what(?:'s| is)(?:\s+shown)?(?:\s+(?:in|on))?\s+(?:this|the)\s+(?:image|picture|photo|screenshot|attachment)"
            r"|what\s+is\s+(?:this|shown(?:\s+here)?)"
            r"|what\s+do\s+you\s+see(?:\s+(?:in|on)\s+(?:this|the)\s+(?:image|picture|photo|screenshot|attachment))?)"
            r"(?:\s+please)?[.?!]*$",
            q_low,
        )
    )
    if is_general:
        if ocr.word_count == 0:
            vc = lookup_visual_concepts(image, top_k=4)
            if vc and vc.get("summary"):
                summary = vc["summary"]
                theme_note = (
                    f", {image.pixel_stats.theme} theme"
                    if image.pixel_stats is not None
                    else ""
                )
                spatial = describe_spatial_regions(image) if vc.get("subjects") else None
                if spatial is not None:
                    vc = dict(vc)
                    vc["spatial"] = spatial
                spatial_ans = (
                    f" Spatial layout: {spatial['summary']}."
                    if spatial and spatial.get("summary")
                    else ""
                )
                ans = (
                    f"{summary}{spatial_ans} ({image.fmt.upper()} {image.width}x{image.height}, "
                    f"{image.orientation}{theme_note}; local OCR detected no readable text.)"
                )
                concept_lines: List[str] = []
                cites: List[Dict[str, Any]] = []
                if vc.get("style"):
                    st = vc["style"]
                    concept_lines.append(
                        f"- **Style / Medium:** {st['label']} (`cos={st['cosine']:.3f}`, `cal={st['calibrated']:.2%}`)"
                    )
                    cites.append({
                        "source": f"image:concept_bank:{vc['backend']}",
                        "text": f"{st['label']} (cos={st['cosine']:.3f})",
                    })
                for subj in vc.get("subjects", []):
                    concept_lines.append(
                        f"- **Concept:** {subj['label']} (`cos={subj['cosine']:.3f}`, `cal={subj['calibrated']:.2%}`)"
                    )
                    cites.append({
                        "source": f"image:concept_bank:{vc['backend']}",
                        "text": f"{subj['label']} (cos={subj['cosine']:.3f})",
                    })
                if spatial and spatial.get("summary"):
                    concept_lines.append(
                        f"- **Spatial layout:** {spatial['summary']} (`{spatial['lookup_ms']:.2f} ms` lookup)"
                    )
                    cites.append({
                        "source": f"image:spatial_grid:{spatial['backend']}",
                        "text": spatial["summary"],
                    })
                cites.append({"source": "image:header", "text": f"{image.fmt} {image.width}x{image.height}"})
                concepts_block = "\n".join(concept_lines)
                md = (
                    f"{header}\n\n"
                    f"**Visual description (`{vc['backend']}` concept bank, {vc['lookup_ms']:.2f} ms):** {summary}\n\n"
                    f"{concepts_block}\n"
                    f"- **OCR note:** Local OCR (`{ocr.backend or 'tesseract'}`) detected no readable text in this image."
                )
                return VisualAnswer(
                    answered=True,
                    abstained=False,
                    answer=ans,
                    markdown=md,
                    reason="visual_concepts_grounded",
                    citations=cites,
                    matched_records=matched_records,
                    visual_concepts=vc,
                )

            has_vision_enc = classification.backend in ("siglip2", "siglip", "clip")
            if has_vision_enc:
                ans = (
                    f"Verified image metadata: {image.fmt.upper()} {image.width}x{image.height} "
                    f"({image.orientation}), zero-shot classified by `{classification.backend}` as "
                    f"`{classification.top_label}` ({classification.confidence:.0%}). "
                    "Local OCR detected no readable text, and no visual concept bank match exceeded threshold."
                )
            else:
                ans = (
                    f"Verified image metadata: {image.fmt.upper()} {image.width}x{image.height} "
                    f"({image.orientation}), classified as `{classification.top_label}`. "
                    "Local OCR detected no readable text, and no local CLIP/VLM weights are cached "
                    "for open-ended scene captioning — abstaining from describing unverified visual objects."
                )
            return VisualAnswer(
                answered=False,
                abstained=True,
                answer=ans,
                markdown=f"{header}\n\n{ans}",
                reason="no_ocr_text_no_vlm",
                citations=[{"source": "image:header", "text": f"{image.fmt} {image.width}x{image.height}"}],
                matched_records=matched_records,
                visual_concepts=vc,
            )

        vc_photo: Optional[Dict[str, Any]] = None
        if classification.top_label == "photo_or_non_text":
            vc_photo = lookup_visual_concepts(image, top_k=4)

        preview = [f"- `[L{ln.line_index}]` {ln.text}" for ln in ocr.lines[:12]]
        extra = f"\n- ... ({len(ocr.lines) - 12} more lines)" if len(ocr.lines) > 12 else ""
        rec_note = ""
        if matched_records:
            rec_note = f"\n\n**Matched Rebar records** ({len(matched_records)}): " + "; ".join(
                f"`{m['table']}` ({', '.join(m['overlap'])})" for m in matched_records[:3]
            )
        vc_prefix = ""
        vc_md = ""
        cites = [{"source": f"image:ocr:L{ln.line_index}", "text": ln.text} for ln in ocr.lines[:8]]
        if vc_photo and vc_photo.get("summary"):
            vc_prefix = f"{vc_photo['summary']} "
            vc_md = f"**Visual description (`{vc_photo['backend']}` concept bank):** {vc_photo['summary']}\n\n"
            cites.append({"source": f"image:concept_bank:{vc_photo['backend']}", "text": vc_photo["summary"]})
        ans = (
            f"{vc_prefix}{classification.top_label} ({image.width}x{image.height} {image.fmt.upper()}, "
            f"{ocr.word_count} OCR words, {ocr.mean_confidence:.1f}% mean confidence)."
        )
        md = (
            f"{header}\n\n"
            f"{vc_md}"
            f"**Grounded OCR excerpt** ({ocr.word_count} words, {ocr.mean_confidence:.1f}% confidence):\n"
            + "\n".join(preview)
            + extra
            + rec_note
        )
        return VisualAnswer(
            answered=True,
            abstained=False,
            answer=ans,
            markdown=md,
            reason="visual_summary_grounded",
            citations=cites,
            matched_records=matched_records,
            visual_concepts=vc_photo,
        )

    # 4b. Spatial region query on non-text photos / zero-OCR images
    is_spatial_query = bool(re.search(r"\b(?:left|right|center|middle|where|position|side)\b", q_low))
    if is_spatial_query and (
        ocr.word_count == 0
        or (
            classification.top_label == "photo_or_non_text"
            and re.search(r"\b(?:on the (?:left|right|center|middle)|left side|right side|spatial|layout)\b", q_low)
        )
    ):
        spatial = describe_spatial_regions(image)
        if spatial and spatial.get("summary"):
            vc = lookup_visual_concepts(image, top_k=4)
            vc_out = dict(vc or {})
            vc_out["spatial"] = spatial
            overall = f"{vc['summary']} " if (vc and vc.get("summary")) else ""
            no_text_note = (
                "local OCR detected no readable text"
                if ocr.word_count == 0
                else f"{ocr.word_count} OCR word(s) detected"
            )
            ans = (
                f"{overall}Spatial layout: {spatial['summary']}. "
                f"({image.fmt.upper()} {image.width}x{image.height}, {image.orientation}; {no_text_note}.)"
            )
            region_lines = []
            cites: List[Dict[str, Any]] = []
            for r_name in ("left", "center", "right"):
                r_info = spatial["regions"].get(r_name) or {}
                if r_info.get("top_label"):
                    region_lines.append(
                        f"- **{r_name.title()}:** {r_info['top_label']} (`cos={r_info['cosine']:.3f}`, `cal={r_info['calibrated']:.2%}`)"
                    )
                    cites.append({
                        "source": f"image:spatial_grid:{r_name}",
                        "text": f"{r_name}: {r_info['top_label']} (cos={r_info['cosine']:.3f})",
                    })
            cites.append({"source": "image:header", "text": f"{image.fmt} {image.width}x{image.height}"})
            md = (
                f"{header}\n\n"
                f"**Spatial layout (`{spatial['backend']}` 3-crop grid, {spatial['forward_ms']:.1f} ms forward / {spatial['lookup_ms']:.2f} ms lookup):** {spatial['summary']}\n\n"
                + "\n".join(region_lines)
                + f"\n- **OCR note:** Local OCR (`{ocr.backend or 'tesseract'}`) detected {ocr.word_count} readable word(s)."
            )
            return VisualAnswer(
                answered=True,
                abstained=False,
                answer=ans,
                markdown=md,
                reason="visual_spatial_grounded",
                citations=cites,
                matched_records=matched_records,
                visual_concepts=vc_out,
            )

    # 5. Specific question over the image
    if ocr.word_count == 0:
        has_vision_enc = classification.backend in ("siglip2", "siglip", "clip")
        detail = (
            f"vision encoder (`{classification.backend}`) classified it as `{classification.top_label}` "
            f"({classification.confidence:.0%}), but no text is grounded for this specific factual query"
            if has_vision_enc
            else "no local vision-language model is loaded to inspect non-text scene details"
        )
        ans = (
            f"I cannot verify the answer to \"{q}\" from this image: local OCR found no readable text "
            f"and {detail}."
        )
        return VisualAnswer(
            answered=False,
            abstained=True,
            answer=ans,
            markdown=f"{header}\n\n{ans}",
            reason="no_ocr_text_abstain",
            citations=[],
            matched_records=matched_records,
        )

    # 5a. Numeric sum / total query when currency/amounts are present in OCR
    if re.search(r"\b(?:total|sum|how much|combined|all expenses|cost)\b", q_low):
        q_toks = set(_content_tokens(q)) - {"total", "sum", "much", "combined", "all", "expenses", "expense", "cost", "amount"}
        matched_lines: List[Tuple[OcrLine, float]] = []
        for ln in ocr.lines:
            m = _AMOUNT_LINE_RE.search(ln.text)
            if not m:
                continue
            val_str = (m.group(1) or m.group(2) or "").replace(",", "")
            try:
                val = float(val_str)
            except ValueError:
                continue
            if q_toks:
                ln_toks = set(_content_tokens(ln.text))
                if not (q_toks & ln_toks):
                    continue
            matched_lines.append((ln, val))
        if matched_lines:
            total_val = sum(v for _, v in matched_lines)
            cites = [
                {"source": f"image:ocr:L{ln.line_index}", "text": ln.text}
                for ln, _ in matched_lines[:12]
            ]
            rows_md = "\n".join(f"- `[L{ln.line_index}]` {ln.text}" for ln, _ in matched_lines[:12])
            ans = f"Grounded total across {len(matched_lines)} extracted line(s): {total_val:.2f}."
            md = f"{header}\n\n**{ans}**\n\n**Cited OCR lines:**\n{rows_md}"
            return VisualAnswer(
                answered=True,
                abstained=False,
                answer=ans,
                markdown=md,
                reason="ocr_numeric_grounded",
                citations=cites,
                matched_records=matched_records,
            )

    # 5b. Run verify-first span retrieval over OCR lines (CQ core when loaded, else lexical)
    spans = _ocr_spans(ocr, max_spans=60)
    q_toks = set(_content_tokens(q))

    if cq_backend is not None and spans:
        try:
            class _ListRet:
                def retrieve(self, _query: str, limit: int = 20):
                    return spans[:limit]

            pipe = NonGenerativePipeline(
                retriever=_ListRet(),
                reranker=cq_backend,
                extractor=cq_backend,
                verifier=cq_backend,
            )
            res = pipe.answer(q, top_k=min(10, len(spans)))
            if res.answered and res.answer:
                cite_list = [
                    {
                        "source": f"image:ocr:{s.span_id}",
                        "text": s.text,
                    }
                    for s in (res.supporting_spans or [])[:5]
                ]
                cite_md = "\n".join(f"- `{c['source']}` {c['text']}" for c in cite_list)
                md = f"{header}\n\n**Grounded answer:** {res.answer}\n\n**Citations:**\n{cite_md}"
                return VisualAnswer(
                    answered=True,
                    abstained=False,
                    answer=res.answer,
                    markdown=md,
                    reason="cq_ocr_grounded",
                    citations=cite_list,
                    matched_records=matched_records,
                )
        except Exception:
            pass

    # Deterministic lexical line matching with strict overlap threshold (zero fabrication)
    scored_lines: List[Tuple[float, OcrLine]] = []
    if q_toks:
        for ln in ocr.lines:
            ln_toks = set(_content_tokens(ln.text))
            overlap = q_toks & ln_toks
            if not overlap:
                continue
            score = len(overlap) / len(q_toks)
            scored_lines.append((score, ln))
    scored_lines.sort(key=lambda x: (x[0], x[1].confidence), reverse=True)

    if scored_lines and scored_lines[0][0] >= 0.45:
        top_hits = [ln for sc, ln in scored_lines[:5] if sc >= max(0.35, scored_lines[0][0] * 0.6)]
        cites = [{"source": f"image:ocr:L{ln.line_index}", "text": ln.text} for ln in top_hits]
        ans = " | ".join(ln.text for ln in top_hits[:3])
        # Double-check with CopyGroundingVerifier on the lead exact-copied span
        verifier = CopyGroundingVerifier()
        lead = top_hits[0]
        lead_span = EvidenceSpan(
            span_id=f"ocr_L{lead.line_index}",
            source="image:ocr",
            text=lead.text,
            retrieval_score=round(lead.confidence / 100.0, 4),
            line_start=lead.line_index,
            line_end=lead.line_index,
        )
        cand = ExtractedCandidate(
            text=lead.text,
            source_span_id=lead_span.span_id,
            char_start=0,
            char_end=len(lead.text),
            answerable_prob=max(0.5, round(scored_lines[0][0], 4)),
        )
        verdict = verifier.verify(q, cand, [RankedSpan(span=lead_span, rerank_score=scored_lines[0][0])])
        if verdict.accepted:
            rows_md = "\n".join(f"- `[L{ln.line_index}]` {ln.text}" for ln in top_hits)
            md = f"{header}\n\n**Grounded OCR matches:**\n{rows_md}"
            return VisualAnswer(
                answered=True,
                abstained=False,
                answer=ans,
                markdown=md,
                reason="ocr_lexical_grounded",
                citations=cites,
                matched_records=matched_records,
            )

    # Abstain honestly when nothing in OCR supports the question
    ans = (
        f"I cannot verify an answer to \"{q}\" from the extracted image text "
        f"({ocr.word_count} OCR words inspected, category `{classification.top_label}`). "
        "No matching evidence line was found."
    )
    return VisualAnswer(
        answered=False,
        abstained=True,
        answer=ans,
        markdown=f"{header}\n\n{ans}",
        reason="ungrounded_visual_query",
        citations=[],
        matched_records=matched_records,
    )


def analyze_image(
    source: Union[str, bytes, Dict[str, Any]],
    question: str = "",
    labels: Optional[Sequence[str]] = None,
    lang: str = "eng",
    include_embedding: bool = False,
    ctl: Any = None,
    cq_backend: Any = None,
    user: str = "default",
) -> Dict[str, Any]:
    """Full grounded visual organ analysis pipeline for one image."""
    t0 = time.perf_counter()
    image = load_image_input(source)
    ocr = extract_ocr(image, lang=lang, user=user)
    classification = classify_image(image, ocr, labels=labels, cq_backend=cq_backend)
    embedding_vec: Optional[List[float]] = None
    embedding_backend = "structural_64d"
    if include_embedding:
        embedding_vec, embedding_backend = compute_visual_embedding(image, ocr)
    qa = answer_visual_question(
        image,
        ocr,
        classification,
        question=question,
        ctl=ctl,
        cq_backend=cq_backend,
    )
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out: Dict[str, Any] = {
        "ok": True,
        "image": image.to_metadata_dict(),
        "ocr": ocr.to_dict(),
        "classification": classification.to_dict(),
        "answered": qa.answered,
        "abstained": qa.abstained,
        "reason": qa.reason,
        "answer": qa.answer,
        "markdown": qa.markdown,
        "citations": qa.citations,
        "matched_records": qa.matched_records,
        "latency_ms": total_ms,
        "engine": classification.backend,
    }
    if include_embedding and embedding_vec is not None:
        out["embedding"] = {
            "dim": len(embedding_vec),
            "backend": embedding_backend,
            "vector": embedding_vec,
        }
    if qa.visual_concepts is not None:
        out["visual_concepts"] = qa.visual_concepts
    return out


def handle_visual_chat_turn(
    images: Sequence[Union[str, Dict[str, Any]]],
    text: str,
    ctl: Any = None,
    cq_backend: Any = None,
    on_event: Any = None,
) -> Dict[str, Any]:
    """Route a multimodal `/v1/chat/completions` turn through the visual organ.

    Returns a standard Rebar `handle()` dict (`status`, `tool`, `markdown`,
    `ask`, `vision`, `reason`) ready for `render(r)`.
    """
    t0 = time.perf_counter()
    if cq_backend is None:
        try:
            from organ.cq_core_backend import get_cq_backend
            cq_backend = get_cq_backend()
        except Exception:
            cq_backend = None

    if on_event is not None:
        try:
            on_event({
                "step": "visual_organ",
                "verdict": f"analyzing {len(images)} attached image(s)",
            })
        except Exception:
            pass

    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    for idx, img_src in enumerate(images[:4], 1):
        try:
            res = analyze_image(
                img_src,
                question=text,
                ctl=ctl,
                cq_backend=cq_backend,
            )
            results.append(res)
        except Exception as exc:
            errors.append(f"Image {idx}: {exc}")

    if not results:
        msg = "I could not read the attached image(s): " + "; ".join(errors or ["invalid image"])
        return {
            "status": "abstain",
            "tool": "vision",
            "reason": "invalid_image",
            "ask": text,
            "reply": msg,
            "markdown": msg,
            "vision": {"errors": errors, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
        }

    any_answered = any(r["answered"] for r in results)
    sections = []
    for idx, r in enumerate(results, 1):
        prefix = f"### Image {idx}\n" if len(results) > 1 else ""
        sections.append(prefix + r["markdown"])
    if errors:
        sections.append("**Unreadable attachments:** " + "; ".join(errors))
    combined_md = "\n\n---\n\n".join(sections)

    if on_event is not None:
        try:
            top = results[0]
            on_event({
                "step": "visual_organ",
                "verdict": (
                    f"{top['classification']['top_label']} · "
                    f"{top['ocr']['word_count']} OCR words · "
                    f"{'grounded' if any_answered else 'abstained'}"
                ),
            })
        except Exception:
            pass

    return {
        "status": "done" if any_answered else "abstain",
        "tool": "vision",
        "reason": results[0]["reason"],
        "ask": text,
        "reply": results[0]["answer"] if len(results) == 1 else combined_md,
        "markdown": combined_md,
        "vision": {
            "count": len(results),
            "results": results,
            "errors": errors,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    }
