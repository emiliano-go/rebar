"""Shared state, types, constants and environment probes of the visual organ.

Split out of ``visual_organ.py`` so every other visual module can import the
same objects without a cycle: dataclasses, regexes, the CLIP cache and the
backend probes live here and the facade re-exports them.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import json
import os
import re
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    r"(?:\$|USD|EUR|GBP|CAD|AUD|JPY|BRL)\s*(?:\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:[.,]\d{1,2})?)(?!\d)"
    r"|\b\d+(?:[.,]\d{2})\s*(?:USD|EUR|GBP)\b",
    re.I,
)

_AMOUNT_LINE_RE = re.compile(
    r"(?:\$|USD|EUR|GBP)\s*((?:\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:[.,]\d{1,2})?)(?!\d))|(\d+\.\d{2})\b",
    re.I,
)

_DATE_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{2,4}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\b\d{1,2}[-.]\d{1,2}[-.]\d{2,4}\b",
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
    "folder": None,
    "tower": None,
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
class OcrWord:
    """One Tesseract word with its own box.

    Lines keep the reading order of the page, but a table row is laid out as
    several cells on one baseline and the line box cannot say where one cell
    ends. The word boxes are what the grid reader clusters into columns.
    """
    text: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # left, top, width, height
    line_index: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "confidence": round(self.confidence, 2),
            "bbox": list(self.bbox),
            "line": self.line_index,
        }

@dataclass
class OcrResult:
    available: bool
    backend: Optional[str]
    lang: str
    full_text: str
    lines: List[OcrLine] = field(default_factory=list)
    words: List["OcrWord"] = field(default_factory=list)
    alt_lines: List[OcrLine] = field(default_factory=list)
    alt_words: List["OcrWord"] = field(default_factory=list)
    word_count: int = 0
    mean_confidence: float = 0.0
    low_confidence_warning: bool = False
    latency_ms: float = 0.0
    error: Optional[str] = None
    #: OCR pixels per image pixel: boxes are those of the image OCR read.
    scale: float = 1.0

    def to_dict(self, max_lines: int = 80) -> Dict[str, Any]:
        return {
            "available": self.available,
            "backend": self.backend,
            "lang": self.lang,
            "word_count": self.word_count,
            "line_count": len(self.lines),
            "word_box_count": len(self.words),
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
    total: Optional[str] = None         # the amount an answer about money rests on

def _has_pil() -> bool:
    try:
        import PIL.Image  # noqa: F401
        return True
    except Exception:
        _fell_back()
        return False

def _magick_bin() -> Optional[str]:
    return shutil.which("magick") or shutil.which("convert")

def _tesseract_bin() -> Optional[str]:
    return shutil.which("tesseract")

def _vision_tower_folder() -> Path:
    """REBAR_VISION_MODEL, else <ONNX models>/vision_tower."""
    from model.rust_encoder import ONNX_ROOT

    env = (os.environ.get("REBAR_VISION_MODEL") or "").strip()
    return Path(env) if env else ONNX_ROOT / "vision_tower"

def _probe_vision_tower() -> str:
    """The exported tower folder. Raises when it holds no export."""
    folder = _vision_tower_folder()
    if not (folder / "meta.json").is_file():
        raise FileNotFoundError(f"no vision tower export in {folder}; "
                                "the converter left with PyTorch (git history: scripts/export_vision_tower.py)")
    return str(folder)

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
            _fell_back()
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
        folder = _vision_tower_folder()
        clip_path = str(folder) if (folder / "meta.json").is_file() else None
        can_decode_pixels = pil_ok or (magick is not None)
        clip_cached = bool(clip_path and can_decode_pixels)
        pixel_backend = "pillow" if pil_ok else ("imagemagick" if magick else None)
        if clip_cached and clip_path:
            meta = json.loads((Path(clip_path) / "meta.json").read_text(encoding="utf-8"))
            encoder_backend = str(meta["backend"])
        else:
            encoder_backend = "missing"
        status = {
            "ready": clip_cached,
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


def _content_tokens(text: str) -> List[str]:
    return [
        m.group(0).lower()
        for m in _WORD_RE.finditer(text or "")
        if len(m.group(0)) > 1 and m.group(0).lower() not in _STOPWORDS
    ]


def _trim_span(span: str) -> str:
    """A span without the OCR punctuation that is layout, not answer."""
    return (span or "").strip(" \t.,;:|-_/\\'\"()[]{}")


_TOTAL_LINE = re.compile(r"(?<!sub )(?<!sub-)\b(?:grand\s+total|total|amount\s+due|balance\s+due)\b", re.I)


def amount_of(line: str) -> Optional[str]:
    """The amount a line of a bill names, or None."""
    m = _AMOUNT_LINE_RE.search(line)
    return ((m.group(1) or m.group(2) or "").replace(",", "") or None) if m else None


def printed_total(lines: Sequence[str]) -> Optional[Tuple[str, str]]:
    """(the amount, its line) where a bill states its own total: the last such line counts."""
    return next(((amount, line) for line in reversed(lines)
                 if _TOTAL_LINE.search(line) and (amount := amount_of(line))), None)
