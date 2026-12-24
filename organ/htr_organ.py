"""Handwritten OCR head: TrOCR-small in Rust, merged with the Tesseract organ.

The Rust `rebar-htr` binary does line detection, deskew, ONNX inference
(tract), Unigram decoding, beam search, confidence scoring and page merge.
This module is the organ's Python edge:

1. run the existing Tesseract OCR first (fast, strong on print);
2. pick the lines Tesseract is unsure about (low confidence, empty text);
3. crop those lines, batch them through the Rust HTR head in one process;
4. merge per line (HTR wins only when it is more confident) and rebuild the
   page in reading order.

When Tesseract read nothing at all, the Rust page mode runs the full page
(line detection included) instead. Everything is optional: with no binary or
model on disk the caller gets plain Tesseract output.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional

from organ.visual_core import (
    ImagePayload,
    OcrLine,
    OcrResult,
    OcrWord,
    _has_pil,
)

# Tesseract confidence (0-100) below which a line is sent to the HTR head.
LOW_TESS_CONFIDENCE = 55.0
# HTR confidence (0-1) needed before its text replaces Tesseract on a line.
MIN_HTR_CONFIDENCE = 0.40
# Page mode is only worth its cost when Tesseract read almost nothing.
PAGE_MODE_WORD_FLOOR = 8
PAGE_MODE_CONF_FLOOR = 35.0
DEFAULT_TIMEOUT_S = 600.0
# Full-page detection + recognition is the expensive path; a large empty
# receipt can take minutes.  It only runs for an almost-empty page and is
# bounded so one page cannot dominate an evaluation run.
PAGE_MODE_TIMEOUT_S = float(os.environ.get("REBAR_HTR_PAGE_TIMEOUT_S", "30.0"))
# At most this many low-confidence lines are offered to the line batch; the
# lowest-confidence lines win, which bounds per-page latency on long receipts.
MAX_HTR_LINES = int(os.environ.get("REBAR_HTR_MAX_LINES", "16"))


def htr_bin() -> Optional[str]:
    """Path to the Rust HTR binary, or None."""
    env = os.environ.get("REBAR_HTR_BIN")
    if env and os.path.isfile(env) and os.access(env, os.X_OK):
        return env
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for cand in (
        os.path.join(root, "models", "htr", "rebar-htr"),
        os.path.join(root, "htr-rs", "target", "release", "rebar-htr"),
        os.path.join(root, "htr-rs", "target", "debug", "rebar-htr"),
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return shutil.which("rebar-htr")


def htr_model_dir() -> Optional[str]:
    """Directory with the ONNX export + tokenizer, or None."""
    env = os.environ.get("REBAR_HTR_MODEL_DIR")
    if env and os.path.isdir(env):
        return env
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for cand in (
        os.path.join(root, "models", "htr", "trocr-small-handwritten"),
        os.path.join(root, "htr-rs", "models", "trocr-small-handwritten"),
    ):
        if os.path.isdir(cand):
            return cand
    return None


def htr_available() -> bool:
    return bool(htr_bin()) and bool(htr_model_dir())


def _run_json(args: List[str], timeout: float = DEFAULT_TIMEOUT_S) -> Optional[Dict[str, Any]]:
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    try:
        return json.loads(proc.stdout)
    except ValueError:
        return None


def _write_image(image: ImagePayload, path: str) -> None:
    with open(path, "wb") as fh:
        fh.write(image.data)


def recognize_line(image: ImagePayload) -> Optional[Dict[str, Any]]:
    """Run the HTR head on one cropped line image."""
    binary = htr_bin()
    model = htr_model_dir()
    if not binary or not model:
        return None
    fd, path = tempfile.mkstemp(prefix="rebar_htr_line_", suffix=f".{image.fmt}")
    os.close(fd)
    try:
        _write_image(image, path)
        return _run_json([binary, "line", "--image", path, "--model-dir", model, "--json"])
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def recognize_page(image: ImagePayload, crops_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Run full-page HTR (detection + recognition) on an image."""
    binary = htr_bin()
    model = htr_model_dir()
    if not binary or not model:
        return None
    fd, path = tempfile.mkstemp(prefix="rebar_htr_page_", suffix=f".{image.fmt}")
    os.close(fd)
    try:
        _write_image(image, path)
        args = [binary, "page", "--image", path, "--model-dir", model, "--json"]
        if crops_dir:
            args += ["--crops-dir", crops_dir]
        return _run_json(args, timeout=PAGE_MODE_TIMEOUT_S)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _crop_lines(image: ImagePayload, lines: List[OcrLine], out_dir: str,
                pad: int = 4) -> List[str]:
    """Crop OCR line boxes to PNG files; returns the written paths."""
    from PIL import Image

    src = Image.open(os.path.join(out_dir, "_page.png")).convert("L")
    paths: List[str] = []
    for idx, ln in enumerate(lines):
        x, y, w, h = ln.bbox
        left = max(0, x - pad)
        top = max(0, y - pad)
        right = min(src.width, x + w + pad)
        bottom = min(src.height, y + h + pad)
        if right <= left or bottom <= top:
            continue
        path = os.path.join(out_dir, f"line_{idx:04d}.png")
        src.crop((left, top, right, bottom)).save(path)
        paths.append(path)
    return paths


def _merge_line(base: OcrLine, htr: Dict[str, Any]) -> OcrLine:
    """Choose the better text for one line. Tesseract confidence is 0-100,
    HTR confidence is 0-1; compare them on the 0-1 scale."""
    htr_text = (htr.get("text") or "").strip()
    htr_conf = float(htr.get("confidence") or 0.0)
    tess_conf = max(0.0, min(1.0, base.confidence / 100.0))
    if not htr_text:
        return base
    use_htr = htr_conf >= MIN_HTR_CONFIDENCE and htr_conf > tess_conf + 0.05
    if not use_htr:
        return base
    return OcrLine(
        line_index=base.line_index,
        text=htr_text,
        confidence=htr_conf * 100.0,
        bbox=base.bbox,
        word_count=len(htr_text.split()),
    )


def merge_htr_lines(base: OcrResult, htr_by_index: Dict[int, Dict[str, Any]]) -> OcrResult:
    """Per-line merge of HTR results into a Tesseract page result."""
    lines: List[OcrLine] = []
    for ln in base.lines:
        htr = htr_by_index.get(ln.line_index)
        lines.append(_merge_line(ln, htr) if htr else ln)
    lines.sort(key=lambda l: (l.bbox[1], l.bbox[0]))
    for i, ln in enumerate(lines):
        ln.line_index = i + 1
    full_text = "\n".join(ln.text for ln in lines)
    mean_conf = (sum(ln.confidence for ln in lines) / len(lines)) if lines else 0.0
    return OcrResult(
        available=True,
        backend=f"{base.backend}+htr" if base.backend else "htr",
        lang=base.lang,
        full_text=full_text,
        lines=lines,
        words=base.words,
        alt_lines=base.alt_lines,
        alt_words=base.alt_words,
        word_count=sum(ln.word_count for ln in lines),
        mean_confidence=mean_conf,
        low_confidence_warning=bool(lines) and mean_conf < 60.0,
        latency_ms=base.latency_ms,
        error=base.error,
    )


def _iou(a: tuple, b: tuple) -> float:
    """IoU of two (left, top, width, height) boxes."""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ax1, ay1, bx1, by1 = ax0 + aw, ay0 + ah, bx0 + bw, by0 + bh
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match_htr_to_base(base_lines: List[OcrLine], htr_lines: List[Dict[str, Any]],
                      min_iou: float = 0.2) -> Dict[int, Dict[str, Any]]:
    """Pair detected HTR lines with Tesseract lines by box overlap.

    Index order alone is unsafe: the HTR detector may find more or fewer
    lines than Tesseract, and one extra line would shift every later
    replacement onto the wrong row.
    """
    pairs = []
    for bi, base in enumerate(base_lines):
        for hi, htr in enumerate(htr_lines):
            bbox = htr.get("bbox") or [0, 0, 0, 0]
            score = _iou(tuple(base.bbox), tuple(bbox[:4]))
            if score >= min_iou:
                pairs.append((score, bi, hi))
    pairs.sort(reverse=True)
    used_base, used_htr = set(), set()
    out: Dict[int, Dict[str, Any]] = {}
    for _score, bi, hi in pairs:
        if bi in used_base or hi in used_htr:
            continue
        used_base.add(bi)
        used_htr.add(hi)
        htr = htr_lines[hi]
        out[base_lines[bi].line_index] = {
            "text": htr.get("text") or "",
            "confidence": float(htr.get("confidence") or 0.0),
        }
    return out


def _page_result_from_htr(htr: Dict[str, Any], lang: str = "eng") -> OcrResult:
    lines: List[OcrLine] = []
    for i, ln in enumerate(htr.get("lines") or []):
        bbox = ln.get("bbox") or [0, 0, 0, 0]
        text = (ln.get("text") or "").strip()
        lines.append(OcrLine(
            line_index=i + 1,
            text=text,
            confidence=float(ln.get("confidence") or 0.0) * 100.0,
            bbox=(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])),
            word_count=len(text.split()),
        ))
    mean_conf = (sum(l.confidence for l in lines) / len(lines)) if lines else 0.0
    return OcrResult(
        available=True,
        backend="htr",
        lang=lang,
        full_text="\n".join(l.text for l in lines),
        lines=lines,
        word_count=sum(l.word_count for l in lines),
        mean_confidence=mean_conf,
        low_confidence_warning=bool(lines) and mean_conf < 60.0,
        latency_ms=float(htr.get("latency_ms") or 0.0),
    )


def extract_ocr_htr(
    image: ImagePayload,
    lang: str = "eng",
    user: str = "default",
    apply_personal: bool = True,
    force_page: bool = False,
) -> OcrResult:
    """Tesseract first, HTR on the lines it is unsure about (or the whole page
    when it read nothing). Falls back to plain Tesseract when the HTR head is
    not installed."""
    from organ.visual_ocr import extract_ocr

    base = extract_ocr(image, lang=lang, user=user, apply_personal=apply_personal)
    return enhance_ocr_with_htr(image, base, lang=lang, force_page=force_page)


def enhance_ocr_with_htr(
    image: ImagePayload,
    base: OcrResult,
    lang: str = "eng",
    force_page: bool = False,
    line_mode: bool = True,
    allow_page: bool = True,
) -> OcrResult:
    """Enhance an existing Tesseract result with the HTR head.

    ``line_mode=False`` keeps the conservative default: page mode runs only
    when Tesseract read almost nothing, and reliable page text is never
    replaced line-by-line by a benchmark-specific handwritten read.
    """
    if not htr_available() or not _has_pil():
        return base

    if line_mode:
        # Page mode is for a page Tesseract read almost nothing on.  Its old
        # mean-confidence trigger also sent long, low-confidence receipts
        # through full-page detection (~120 s) without improving answers;
        # those pages use the bounded line batch instead.  Short colour
        # photographs (scene text) are excluded by the caller.
        need_page = force_page or (
            allow_page and base.word_count < PAGE_MODE_WORD_FLOOR)
    else:
        # Conservative default: a page with a few confident Tesseract words is
        # already readable text, not an empty handwritten scan. Page mode on
        # such pages cost ~40 s each and changed no DocVQA answers.
        need_page = force_page or allow_page and (
            base.word_count == 0
            or base.mean_confidence < PAGE_MODE_CONF_FLOOR
        )
    if need_page:
        page = recognize_page(image)
        if page and page.get("lines"):
            # Keep Tesseract text when it exists and is confident; the page
            # result is the fallback for a page Tesseract could not read.
            if base.word_count == 0:
                return _page_result_from_htr(page, lang)
            merged = merge_htr_lines(
                base, match_htr_to_base(base.lines, page.get("lines") or []))
            return merged

    if not line_mode:
        return base

    low = [ln for ln in base.lines
           if ln.confidence < LOW_TESS_CONFIDENCE or len(ln.text.strip()) < 2]
    if not low:
        return base
    if len(low) > MAX_HTR_LINES:
        low = sorted(low, key=lambda ln: ln.confidence)[:MAX_HTR_LINES]
        low.sort(key=lambda ln: ln.line_index)
    binary = htr_bin()
    model = htr_model_dir()
    tmp = tempfile.mkdtemp(prefix="rebar_htr_batch_")
    try:
        page_path = os.path.join(tmp, "_page.png")
        _write_image(image, page_path)
        crops = _crop_lines(image, low, tmp)
        if not crops:
            return base
        manifest = os.path.join(tmp, "manifest.jsonl")
        out = os.path.join(tmp, "out.jsonl")
        with open(manifest, "w", encoding="utf-8") as fh:
            for path in crops:
                fh.write(json.dumps({"image": path}) + "\n")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [binary, "batch", "--manifest", manifest, "--out", out, "--model-dir", model],
            capture_output=True, text=True, timeout=DEFAULT_TIMEOUT_S, check=False)
        elapsed = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0 or not os.path.isfile(out):
            return base
        rows = [json.loads(l) for l in open(out, encoding="utf-8") if l.strip()]
        by_index: Dict[int, Dict[str, Any]] = {}
        for ln, row in zip(low, rows):
            # Batch rows use the CLI's htr_* field names; the merge speaks the
            # page-result shape (text/confidence).
            by_index[ln.line_index] = {
                "text": row.get("htr_text") or "",
                "confidence": float(row.get("htr_confidence") or 0.0),
            }
        merged = merge_htr_lines(base, by_index)
        merged.latency_ms = float(base.latency_ms or 0.0) + elapsed
        return merged
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return base
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
