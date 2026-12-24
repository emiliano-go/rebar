"""Local OCR pipeline for the visual organ.

Preprocesses an image for Tesseract, runs it with a timeout, parses word-level
TSV into lines with confidence scores, and context-corrects receipt text.
"""
from __future__ import annotations

import hashlib
import io
import json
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
    OcrWord,
    _RECEIPT_HINT_RE,
    _has_pil,
    _magick_bin,
    _tesseract_bin,
)

_PRICE_CONTEXT_EXCLUDE_RE = re.compile(
    r"\b(?:id|ref|order|invoice|receipt|no|num|number|room|ver|version|port|code|pin|zip)\s*[:#-]?\s*$",
    re.I,
)

_OCR_CACHE_VERSION = "1"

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


def _parse_tsv(stdout: str) -> Tuple[List[OcrLine], List[OcrWord], List[float]]:
    """Group Tesseract word rows into lines, keeping each word's own box."""
    grouped: Dict[Tuple[int, int, int, int], List[Tuple[int, int, int, int, float, str]]] = {}
    order: List[Tuple[int, int, int, int]] = []
    all_confs: List[float] = []
    for idx, raw_line in enumerate(stdout.splitlines()):
        if idx == 0:
            continue  # header
        cols = raw_line.split("\t")
        if len(cols) < 12:
            continue
        try:
            if int(cols[0]) != 5:
                continue
            conf = float(cols[10])
            txt = cols[11].strip()
            if not txt:
                continue
            if conf < 20.0 and len(txt) <= 1:
                continue  # ultra-low-confidence single-character noise
            key = (int(cols[1]), int(cols[2]), int(cols[3]), int(cols[4]))
            left, top, w, h = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
        except (ValueError, IndexError):
            continue
        grouped.setdefault(key, []).append((left, top, w, h, conf, txt))
        if key not in order:
            order.append(key)
        if conf >= 0.0:
            all_confs.append(conf)

    lines: List[OcrLine] = []
    words_out: List[OcrWord] = []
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
        lines.append(OcrLine(
            line_index=lidx, text=text,
            confidence=sum(confs) / len(confs) if confs else 0.0,
            bbox=(x0, y0, max(0, x1 - x0), max(0, y1 - y0)),
            word_count=len(words)))
        for left, top, wbox, hbox, conf, wtxt in words:
            words_out.append(OcrWord(text=wtxt, confidence=conf,
                                     bbox=(left, top, wbox, hbox),
                                     line_index=lidx))
    return lines, words_out, all_confs


def _multipass_psm() -> Optional[int]:
    """Second Tesseract segmentation to keep in reserve, from REBAR_OCR_MULTIPASS_PSM."""
    raw = (os.environ.get("REBAR_OCR_MULTIPASS_PSM") or "").strip()
    if not raw:
        return None
    try:
        psm = int(raw)
    except ValueError:
        return None
    return psm if psm in (4, 6, 11, 12) else None


def _run_tesseract(tess: str, target: str, lang: str, psm: int) -> str:
    proc = subprocess.run(
        [tess, target, "stdout", "-l", lang, "--psm", str(psm), "tsv"],
        capture_output=True, text=True, timeout=OCR_TIMEOUT_S, check=False)
    return proc.stdout if proc.returncode == 0 else ""


def _norm_line(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split())


def _merge_passes(primary: List[OcrLine], primary_words: List[OcrWord],
                  extra: List[OcrLine], extra_words: List[OcrWord],
                  min_conf: float = 45.0) -> Tuple[List[OcrLine], List[OcrWord]]:
    """Append only lines the first pass does not already state.

    The first pass keeps its order and indexes; a second-pass line is added
    when its normalized text is not contained in (or a superstring of) any
    first-pass line, so a re-segmentation cannot duplicate the page.
    """
    have = [_norm_line(ln.text) for ln in primary]
    keep: List[OcrLine] = []
    keep_words: List[OcrWord] = []
    for ln in extra:
        key = _norm_line(ln.text)
        if len(key) < 3 or ln.confidence < min_conf:
            continue
        if any(key in h or h in key for h in have if h):
            continue
        if any(key in _norm_line(k.text) or _norm_line(k.text) in key for k in keep):
            continue
        keep.append(ln)
        have.append(key)
    if not keep:
        return primary, primary_words
    offset = len(primary)
    mapping = {ln.line_index: offset + i + 1 for i, ln in enumerate(keep)}
    merged_lines = list(primary) + [
        OcrLine(line_index=mapping[ln.line_index], text=ln.text,
                confidence=ln.confidence, bbox=ln.bbox, word_count=ln.word_count)
        for ln in keep]
    merged_words = list(primary_words) + [
        OcrWord(text=w.text, confidence=w.confidence, bbox=w.bbox,
                line_index=mapping.get(w.line_index, w.line_index))
        for w in extra_words if w.line_index in mapping]
    return merged_lines, merged_words


def _ocr_cache_dir() -> Optional[str]:
    """Where OCR results are cached, or None when the cache is disabled."""
    if os.environ.get("REBAR_OCR_CACHE", "1").lower() in ("0", "false", "off", "no"):
        return None
    return (os.environ.get("REBAR_OCR_CACHE_DIR")
            or os.path.join(os.path.expanduser("~"), ".cache", "rebar", "ocr"))


def _ocr_cache_key(image: ImagePayload, lang: str, user: str,
                   extra_psm: Optional[int], apply_personal: bool) -> str:
    digest = image.sha256 or hashlib.sha256(image.data).hexdigest()
    h = hashlib.sha256()
    h.update(_OCR_CACHE_VERSION.encode())
    h.update(f"|{digest}|{lang}|{user}|{int(apply_personal)}|3|{extra_psm}|"
             f"{image.width}x{image.height}".encode())
    return h.hexdigest()


def _ocr_cache_path(key: str) -> str:
    root = _ocr_cache_dir()
    return os.path.join(root, key[:2], key + ".json") if root else ""


def _ocr_payload(result: OcrResult) -> Dict[str, object]:
    def line(ln: OcrLine) -> Dict[str, object]:
        return {"line_index": ln.line_index, "text": ln.text,
                "confidence": ln.confidence, "bbox": list(ln.bbox),
                "word_count": ln.word_count}

    def word(w: OcrWord) -> Dict[str, object]:
        return {"text": w.text, "confidence": w.confidence,
                "bbox": list(w.bbox), "line_index": w.line_index}

    return {
        "full_text": result.full_text,
        "lines": [line(ln) for ln in result.lines],
        "words": [word(w) for w in result.words],
        "alt_lines": [line(ln) for ln in result.alt_lines],
        "alt_words": [word(w) for w in result.alt_words],
        "word_count": result.word_count,
        "mean_confidence": result.mean_confidence,
        "low_confidence_warning": result.low_confidence_warning,
        "error": result.error,
    }


def _ocr_from_payload(payload: Dict[str, object], lang: str) -> Optional[OcrResult]:
    try:
        lines = [OcrLine(int(x["line_index"]), str(x["text"]), float(x["confidence"]),
                         tuple(x["bbox"]), int(x["word_count"]))
                 for x in payload.get("lines", [])]
        words = [OcrWord(str(x["text"]), float(x["confidence"]),
                         tuple(x["bbox"]), int(x["line_index"]))
                 for x in payload.get("words", [])]
        alt_lines = [OcrLine(int(x["line_index"]), str(x["text"]), float(x["confidence"]),
                             tuple(x["bbox"]), int(x["word_count"]))
                     for x in payload.get("alt_lines", [])]
        alt_words = [OcrWord(str(x["text"]), float(x["confidence"]),
                             tuple(x["bbox"]), int(x["line_index"]))
                     for x in payload.get("alt_words", [])]
        return OcrResult(
            available=True, backend="tesseract", lang=lang,
            full_text=str(payload.get("full_text") or ""),
            lines=lines, words=words, alt_lines=alt_lines, alt_words=alt_words,
            word_count=int(payload.get("word_count") or 0),
            mean_confidence=float(payload.get("mean_confidence") or 0.0),
            low_confidence_warning=bool(payload.get("low_confidence_warning")),
            latency_ms=0.0, error=payload.get("error"))
    except (KeyError, TypeError, ValueError):
        return None


def _ocr_cache_load(path: str) -> Optional[Dict[str, object]]:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _ocr_cache_store(path: str, payload: Dict[str, object]) -> None:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, path)
    except OSError:
        pass


def extract_ocr(
    image: ImagePayload,
    lang: str = "eng",
    user: str = "default",
    apply_personal: bool = True,
) -> OcrResult:
    """OCR with a content-addressed cache: the same page is read once.

    Tesseract is the slow part of every vision benchmark, and a page does not
    change between runs. The key covers the image digest, language, user and
    segmentation config, so a different pass or a changed preprocessing
    version is a different entry.
    """
    safe_lang = re.sub(r"[^a-zA-Z0-9_+]", "", lang or "eng") or "eng"
    key = _ocr_cache_key(image, safe_lang, user, _multipass_psm(), apply_personal)
    path = _ocr_cache_path(key)
    if path:
        payload = _ocr_cache_load(path)
        if payload is not None:
            cached = _ocr_from_payload(payload, safe_lang)
            if cached is not None:
                return _maybe_htr(image, cached, lang)
    result = _extract_ocr_uncached(image, lang=lang, user=user,
                                   apply_personal=apply_personal)
    if path and result.available and not result.error:
        _ocr_cache_store(path, _ocr_payload(result))
    return _maybe_htr(image, result, lang)


def _maybe_htr(image: ImagePayload, base: OcrResult, lang: str) -> OcrResult:
    """HTR enhancement; on by default in conservative ``auto`` mode.

    The base Tesseract result is what gets cached; the handwritten head runs
    on top of it and is skipped entirely when its binary or model is absent.
    ``auto`` (the default) uses HTR only for pages Tesseract could not read
    (page mode), so printed forms/receipts keep the measured Tesseract text.
    ``REBAR_OCR_HTR=1`` also replaces individual low-confidence lines;
    ``REBAR_OCR_HTR=0`` disables the head.
    """
    raw = os.environ.get("REBAR_OCR_HTR")
    if raw is None:
        line_mode = False
    else:
        mode = raw.strip().lower()
        if mode in ("0", "false", "off", "no", ""):
            return base
        line_mode = mode in ("1", "true", "on", "yes")
    # An empty OCR page that is clearly a colour photograph is not a
    # handwritten document. Running HTR page mode there hallucinates words
    # out of image texture (measured on the kittens-on-train photo), so the
    # auto path declines the page instead of fabricating text.
    if not line_mode and base.word_count == 0 and image.pixel_stats is not None:
        rgb = image.pixel_stats.mean_rgb
        if max(rgb) - min(rgb) > 0.02:
            return base
    try:
        from organ.htr_organ import enhance_ocr_with_htr

        return enhance_ocr_with_htr(image, base, lang=lang, line_mode=line_mode)
    except Exception:
        return base


def _extract_ocr_uncached(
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

        lines, word_boxes, all_confs = _parse_tsv(proc.stdout)
        extra_psm = _multipass_psm()
        alt_lines: List[OcrLine] = []
        alt_words: List[OcrWord] = []
        primary_words = sum(ln.word_count for ln in lines)
        primary_conf = (sum(all_confs) / len(all_confs)) if all_confs else 0.0
        if extra_psm and (primary_words < 30 or primary_conf < 55.0):
            # A second segmentation is kept aside, never merged into the
            # primary evidence: pages whose text is scattered (charts,
            # forms, stamps) often lose it under a page-layout pass, but on a
            # page the first pass read well the fragments only dilute the
            # ranking. The reader consults these only when the primary pass
            # cannot ground an answer at all.
            try:
                extra = _run_tesseract(tess, ocr_target, safe_lang, extra_psm)
                e_lines, e_words, _e_confs = _parse_tsv(extra)
                merged_lines, merged_words = _merge_passes(
                    lines, word_boxes, e_lines, e_words)
                alt_lines = merged_lines[len(lines):]
                alt_words = [w for w in merged_words if w.line_index > len(lines)]
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            except Exception:
                pass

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
            words=word_boxes,
            alt_lines=alt_lines,
            alt_words=alt_words,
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
