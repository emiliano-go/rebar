"""Local OCR pipeline for the visual organ.

Preprocesses an image for Tesseract, runs it with a timeout, parses word-level
TSV into lines with confidence scores, and context-corrects receipt text.
"""
from __future__ import annotations

import io
import os
import re
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Tuple

from organ.visual_core import (
    OCR_TIMEOUT_S,
    ImagePayload,
    OcrLine,
    OcrResult,
    _RECEIPT_HINT_RE,
    _has_pil,
    _magick_bin,
    _tesseract_bin,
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
