"""Rust chart-geometry bridge for the visual organ.

The geometry itself (preprocess, axis/tick detection, colour clustering, bar/
line/pie recovery, calibration and numeric reasoning) lives in
``organ-rs/src/chartgeom.rs`` and is reached through one C entry point,
``rb_chart_analyze``. This module is only the boundary: it decodes the image
to RGB, packs the Tesseract word boxes as JSON, calls the shared library and
turns the JSON result into the answer tuple the chart reader expects.

The old OCR-text pairing in :mod:`organ.visual_chart` stays the fallback: a
missing shared library, a decode failure or a geometry result with no
grounded answer all fall through to it. Nothing here is model-based and
nothing is dataset-specific.

Flag: ``REBAR_CHART_GEOM=0`` turns the geometry reader off (default on); the
reader falls back to the existing OCR chart path when the Rust library or
image analysis is unavailable.
Library: ``REBAR_ORGAN_RS_LIB`` overrides the path, else the release/debug
build of ``librebar_organ`` in this checkout is used. Build it with
``cd organ-rs && cargo build --release``, which writes
``organ-rs/target/release/librebar_organ.so`` (the first path searched when
``REBAR_ORGAN_RS_LIB`` is unset).
"""
from __future__ import annotations

import ctypes
import io
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from organ.visual_core import ImagePayload, OcrResult, OcrWord

_LIB: Any = None
_LIB_TRIED = False

_FALSE = ("0", "false", "off", "no", "")


def chart_geometry_enabled() -> bool:
    """Whether the Rust geometry chart reader is enabled for this process."""
    return os.environ.get("REBAR_CHART_GEOM", "1").strip().lower() not in _FALSE


_CHART_Q = ("chart", "graph", "plot", "axis", "legend", "series", "bar",
            "line", "pie", "column", "scatter", "histogram", "diagram")
_CHART_VALUE_Q = ("value", "percentage", "percent", "ratio", "median",
                  "average", "mean", "difference", "total", "sum",
                  "highest", "lowest", "maximum", "minimum", "largest",
                  "smallest", "colour", "color")
_NOT_CHART_TOP = ("form", "invoice", "receipt", "id_card")
_NUM = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9")


def looks_like_chart(question: str, ocr: OcrResult, classification: Any = None) -> bool:
    """Whether the geometry reader is worth running on this page.

    A chart question, a page classified as a chart/diagram, or an OCR layout
    dense with numbers (axis ticks plus data labels) all qualify. The reader
    itself still has to ground an answer, so a false positive costs latency,
    not correctness.
    """
    q = (question or "").lower()
    if any(w in q for w in _CHART_Q):
        return True
    top = str(getattr(classification, "top_label", "") or "")
    if top in ("diagram_chart",):
        return True
    # A classified form/invoice/receipt is not a chart even when it is
    # number-dense: a receipt total must never become a geometry guess. A
    # "table_spreadsheet" or "document_text" label does not disqualify a
    # plotted page (ChartQA pages are often classified that way), so the
    # layout test below still runs for them.
    if top and any(k in top.lower() for k in _NOT_CHART_TOP):
        return False
    words = list(getattr(ocr, "words", None) or [])
    if len(words) < 5:
        return False
    # A chart page is label-dense, not prose-dense: short OCR, a high share of
    # numeric tokens. Document pages (forms, reports) run long and wordy, and
    # geometry has no business overriding their text reader.
    # "How much value of X increased from A to B?" is a table/grid delta
    # question, not a chart reading: the grid reader owns it.
    if re.search(r"\b(?:increased?|decreased?|change[sd]?)\b.*\bfrom\b", q):
        return False
    toks = [t for w in words for t in (w.text or "").replace("-", " ").split()]
    nums = sum(1 for t in toks if any(ch.isdigit() for ch in t))
    nratio = nums / max(1, len(toks))
    if len(words) <= 110 and nratio >= 0.06:
        # A numeric question on a short number-dense page is chart-shaped
        # even without the literal word "chart": "What is the unfavourable
        # value in 2014?", "What is the difference between Incidence and
        # Prevalence?".
        if any(w in q for w in _CHART_VALUE_Q):
            return True
    return len(words) <= 110 and nratio >= 0.12


def _lib_candidates() -> Iterable[str]:
    env = os.environ.get("REBAR_ORGAN_RS_LIB")
    if env:
        yield env
    root = Path(__file__).resolve().parents[1]
    for profile in ("release", "debug"):
        for name in ("librebar_organ.so", "librebar_organ.dylib", "rebar_organ.dll"):
            yield str(root / "organ-rs" / "target" / profile / name)


def _load_lib() -> Any:
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    for cand in _lib_candidates():
        if not os.path.isfile(cand):
            continue
        try:
            lib = ctypes.CDLL(cand)
            u8p = ctypes.POINTER(ctypes.c_uint8)
            lib.rb_chart_analyze.argtypes = [
                u8p, ctypes.c_size_t, ctypes.c_size_t,
                u8p, ctypes.c_size_t, u8p, ctypes.c_size_t,
                ctypes.POINTER(u8p), ctypes.POINTER(ctypes.c_size_t),
            ]
            lib.rb_chart_analyze.restype = ctypes.c_int
            lib.rb_free_u8.argtypes = [u8p, ctypes.c_size_t]
            lib.rb_free_u8.restype = None
            _LIB = lib
            return _LIB
        except (OSError, AttributeError):
            continue
    return None


def rust_available() -> bool:
    """Whether the chart-geometry entry point can be loaded."""
    return _load_lib() is not None


def _rgb(image: ImagePayload) -> Optional[Tuple[int, int, bytes]]:
    try:
        from PIL import Image

        with Image.open(io.BytesIO(image.data)) as im:
            im.load()
            if im.mode != "RGB":
                im = im.convert("RGB")
            return im.size[0], im.size[1], im.tobytes()
    except Exception:
        return None


def _ocr_coord_scale(image: ImagePayload) -> float:
    """OCR boxes are in the coordinate space Tesseract saw.

    ``organ.visual_ocr._prepare_ocr_image`` upscales small pages 2x before
    OCR (width < 500 or height < 200), so their word boxes are twice the
    image's. The geometry works in image pixels and needs them mapped back.
    """
    return 2.0 if (image.width < 500 or image.height < 200) else 1.0


def _word_dicts(image: ImagePayload, ocr: OcrResult) -> List[Dict[str, Any]]:
    scale = _ocr_coord_scale(image)
    words: List[Dict[str, Any]] = []
    for w in ocr.words:
        words.append({"text": w.text,
                      "bbox": [v / scale for v in w.bbox],
                      "conf": w.confidence})
    if not words:
        # A line box is a usable token when word boxes are absent: the text
        # may hold several words, which the pairing side splits itself.
        for ln in ocr.lines:
            if ln.text.strip():
                words.append({"text": ln.text,
                              "bbox": [v / scale for v in ln.bbox],
                              "conf": ln.confidence})
    return words


def analyze_chart_image(image: ImagePayload, ocr: OcrResult,
                        question: str = "") -> Optional[Dict[str, Any]]:
    """Run the Rust geometry organ on one image, or None when unavailable."""
    lib = _load_lib()
    if lib is None or not chart_geometry_enabled():
        return None
    decoded = _rgb(image)
    if decoded is None:
        return None
    width, height, rgb = decoded
    if width < 16 or height < 16 or width * height > 40_000_000:
        return None
    words = json.dumps(_word_dicts(image, ocr), ensure_ascii=False).encode("utf-8")
    qbytes = (question or "").encode("utf-8")
    u8 = ctypes.c_uint8
    rgb_buf = (u8 * len(rgb)).from_buffer_copy(rgb)
    words_buf = (u8 * len(words)).from_buffer_copy(words) if words else None
    q_buf = (u8 * len(qbytes)).from_buffer_copy(qbytes) if qbytes else None
    out = ctypes.POINTER(u8)()
    out_len = ctypes.c_size_t(0)
    rc = lib.rb_chart_analyze(
        rgb_buf, width, height,
        words_buf, len(words),
        q_buf, len(qbytes),
        ctypes.byref(out), ctypes.byref(out_len),
    )
    if rc != 0:
        return None
    try:
        raw = ctypes.string_at(out, out_len.value)
    finally:
        lib.rb_free_u8(out, out_len.value)
    try:
        result = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return result if isinstance(result, dict) else None


def answer_from_geometry_result(
        result: Optional[Dict[str, Any]]) -> Optional[Tuple[str, str, List[Dict[str, Any]]]]:
    """Turn one geometry result dict into the (answer, reason, citations) tuple."""
    if not result or not result.get("ok"):
        return None
    answer = result.get("answer")
    if not isinstance(answer, dict):
        return None
    text = str(answer.get("text") or "").strip()
    if not text:
        return None
    citations = answer.get("citations")
    return (
        text,
        str(answer.get("reason") or "chart_geometry"),
        list(citations) if isinstance(citations, list) else [],
    )


def answer_chart_geometry(image: ImagePayload, ocr: OcrResult,
                          question: str,
                          result: Optional[Dict[str, Any]] = None
                          ) -> Optional[Tuple[str, str, List[Dict[str, Any]]]]:
    """(answer, reason, citations) from chart geometry, or None.

    Returns None whenever the geometry did not ground an answer, so the
    caller falls back to OCR-text pairing instead of guessing.
    """
    if result is None:
        result = analyze_chart_image(image, ocr, question)
    return answer_from_geometry_result(result)


def geometry_points(result: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The grounded marks of a result, for tests and diagnostics."""
    if not result:
        return []
    pts = result.get("points")
    return list(pts) if isinstance(pts, list) else []


def geometry_summary(result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """A compact digest of one geometry result (what was seen)."""
    if not result:
        return {"ok": False}
    return {
        "ok": bool(result.get("ok")),
        "chart_type": result.get("chart_type"),
        "points": len(result.get("points") or []),
        "calibration_ok": bool((result.get("calibration") or {}).get("ok")),
        "legend": [e.get("label") for e in (result.get("legend") or [])],
        "answer": (result.get("answer") or {}).get("text"),
        "elapsed_ms": result.get("elapsed_ms"),
    }
