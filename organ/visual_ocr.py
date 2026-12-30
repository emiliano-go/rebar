"""Local OCR pipeline for the visual organ.

Preprocesses an image for Tesseract, runs it with a timeout, parses word-level
TSV into lines with confidence scores, and context-corrects receipt text.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

from core_py import attest
from organ.visual_image import _parse_image_header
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

_OCR_CACHE_VERSION = "4"

# Default extra Tesseract segmentations for the printed-OCR ensemble.  PSM 3
# is the primary layout pass; 6 reads a uniform block and 11 reads sparse
# text, which recovers signs, stamps and receipt columns the layout pass
# drops.  REBAR_OCR_MULTIPASS_PSM overrides this with a comma-separated list
# (or 0/off to disable the extra passes).
_DEFAULT_EXTRA_PSMS = (6, 11)

_OCR_CONFUSION_MAP = {
    "0": ("o",), "1": ("l", "i"), "2": ("z",), "4": ("a",),
    "5": ("s",), "6": ("g",), "7": ("t",), "8": ("b",), "9": ("g",),
}
_OCR_DIGRAPH_MAP = {
    "rn": "m", "vv": "w", "cl": "d", "ii": "u", "nn": "m",
}

_OCR_LEXICON_CACHE: Optional[frozenset] = None


def _ocr_lexicon() -> frozenset:
    """General English lexicon used by confidence-gated post-correction."""
    global _OCR_LEXICON_CACHE
    if _OCR_LEXICON_CACHE is not None:
        return _OCR_LEXICON_CACHE
    path = (os.environ.get("REBAR_OCR_LEXICON")
            or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "ocr_lexicon.txt"))
    words = set()
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                w = line.strip().lower()
                if w.isalpha() and len(w) >= 3:
                    words.add(w)
    except OSError:
        pass
    _OCR_LEXICON_CACHE = frozenset(words)
    return _OCR_LEXICON_CACHE


def _match_case(original: str, replacement: str) -> str:
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _lexicon_candidate(word: str, lexicon: frozenset) -> Optional[str]:
    """A single, unambiguous dictionary word reachable by one OCR confusion."""
    if len(word) < 4 or not word.isalnum() or word.isdigit() or word in lexicon:
        return None
    candidates = set()
    for i, ch in enumerate(word):
        for sub in _OCR_CONFUSION_MAP.get(ch, ()):
            cand = word[:i] + sub + word[i + 1:]
            if cand in lexicon:
                candidates.add(cand)
    for src, dst in _OCR_DIGRAPH_MAP.items():
        start = 0
        while True:
            idx = word.find(src, start)
            if idx < 0:
                break
            cand = word[:idx] + dst + word[idx + len(src):]
            if cand in lexicon:
                candidates.add(cand)
            start = idx + 1
    return next(iter(candidates)) if len(candidates) == 1 else None


def _lexicon_post_correct(lines: List[OcrLine], max_conf: float = 80.0) -> List[OcrLine]:
    """Repair low-confidence non-words using a general lexicon.

    Only an unambiguous one-confusion dictionary candidate is accepted, and
    only on lines Tesseract itself is unsure about, so clean text and proper
    names are left alone.
    """
    if not lines:
        return lines
    lexicon = _ocr_lexicon()
    if not lexicon:
        return lines
    repaired: List[OcrLine] = []
    token_re = re.compile(r"[A-Za-z0-9]+")
    for ln in lines:
        if ln.confidence >= max_conf:
            repaired.append(ln)
            continue
        def repl(m: re.Match[str]) -> str:
            token = m.group(0)
            cand = _lexicon_candidate(token.lower(), lexicon)
            return _match_case(token, cand) if cand else token
        txt = token_re.sub(repl, ln.text)
        if txt != ln.text:
            repaired.append(OcrLine(
                line_index=ln.line_index, text=txt, confidence=ln.confidence,
                bbox=ln.bbox, word_count=len(txt.split())))
        else:
            repaired.append(ln)
    return repaired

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
            _fell_back()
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
        _fell_back()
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


def _multipass_psms() -> Tuple[int, ...]:
    """Extra Tesseract segmentations for the printed-OCR ensemble.

    Defaults to PSM 6 and 11; ``REBAR_OCR_MULTIPASS_PSM`` overrides with one
    or more comma-separated modes, and 0/off disables the extra passes.
    """
    raw = os.environ.get("REBAR_OCR_MULTIPASS_PSM")
    if raw is None:
        return _DEFAULT_EXTRA_PSMS
    raw = raw.strip()
    if raw.lower() in ("", "0", "off", "false", "no", "none"):
        return ()
    out: List[int] = []
    for part in raw.split(","):
        try:
            psm = int(part.strip())
        except ValueError:
            continue
        if psm in (4, 6, 11, 12) and psm not in out:
            out.append(psm)
    return tuple(out)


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


def _box_match_score(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """How strongly two line boxes denote the same physical line."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    iou = inter / union if union > 0 else 0.0
    contain = inter / min(aw * ah, bw * bh)
    return max(iou, 0.85 * contain)


def _fuse_ocr_passes(
    primary_lines: List[OcrLine],
    primary_words: List[OcrWord],
    extra_passes: List[Tuple[List[OcrLine], List[OcrWord]]],
    min_conf: float = 40.0,
) -> Tuple[List[OcrLine], List[OcrWord]]:
    """Line-level ensemble of several Tesseract passes.

    Each primary line collects one candidate per pass matched by box overlap.
    The text with the strongest support wins: agreement between two passes
    outranks a lone higher-confidence reading, and a single extra pass may
    replace the primary only when it is clearly more confident.  Lines only
    an extra pass saw are appended when they do not overlap existing text.
    """
    if not extra_passes:
        return primary_lines, primary_words
    # Index each extra pass's words by line so a replaced line keeps boxes.
    pass_words: List[Dict[int, List[OcrWord]]] = []
    for _lines, words in extra_passes:
        by_line: Dict[int, List[OcrWord]] = {}
        for w in words:
            by_line.setdefault(w.line_index, []).append(w)
        pass_words.append(by_line)

    chosen_lines: List[OcrLine] = []
    chosen_words: List[OcrWord] = []
    chosen_norms: List[str] = []
    extra_used: List[set] = [set() for _ in extra_passes]

    for pln in primary_lines:
        votes: Dict[str, List[Tuple[OcrLine, int, List[OcrWord]]]] = {}
        pnorm = _norm_line(pln.text)
        votes.setdefault(pnorm, []).append((pln, -1, []))
        for ei, (elines, _ewords) in enumerate(extra_passes):
            best = None
            best_score = 0.0
            for eidx, eln in enumerate(elines):
                if eidx in extra_used[ei]:
                    continue
                score = _box_match_score(pln.bbox, eln.bbox)
                if score > best_score:
                    best, best_score = eidx, score
            if best is None or best_score < 0.35:
                continue
            eln = elines[best]
            if eln.confidence < min_conf or not _norm_line(eln.text):
                continue
            extra_used[ei].add(best)
            en = _norm_line(eln.text)
            votes.setdefault(en, []).append(
                (eln, ei, pass_words[ei].get(eln.line_index, [])))
        def score(v: List[Tuple[OcrLine, int, List[OcrWord]]]) -> float:
            return max(x[0].confidence for x in v) + 8.0 * (len(v) - 1)
        winner_norm = max(votes, key=lambda n: score(votes[n]))
        winner = max(votes[winner_norm], key=lambda x: x[0].confidence)
        if winner_norm != pnorm:
            # Never overwrite a confident primary on consensus alone: the
            # layout pass is strongest on clean print, and two lesser passes
            # can agree on the same misreading.  The challenger must be
            # clearly stronger, or the primary must be genuinely unsure.
            challenger = score(votes[winner_norm])
            if pln.confidence >= 55.0 or challenger < pln.confidence + 5.0:
                winner_norm = pnorm
        if winner_norm == pnorm:
            chosen_lines.append(pln)
            chosen_words.extend(w for w in primary_words if w.line_index == pln.line_index)
            chosen_norms.append(pnorm)
        else:
            wln, ei, wwords = winner
            chosen_lines.append(OcrLine(
                line_index=pln.line_index, text=wln.text,
                confidence=max(pln.confidence, wln.confidence),
                bbox=pln.bbox, word_count=len(wln.text.split())))
            if ei >= 0:
                chosen_words.extend(OcrWord(text=w.text, confidence=w.confidence,
                                            bbox=w.bbox, line_index=pln.line_index)
                                    for w in wwords)
            chosen_norms.append(winner_norm)

    # Novel lines: only from an extra pass, above the confidence floor, not
    # already stated by a chosen line, and not geometrically on a known row.
    novel: List[Tuple[OcrLine, List[OcrWord]]] = []
    for ei, (elines, _ewords) in enumerate(extra_passes):
        for eidx, eln in enumerate(elines):
            if eidx in extra_used[ei] or eln.confidence < max(min_conf, 65.0):
                continue
            key = _norm_line(eln.text)
            if len(key) < 3:
                continue
            if any(key in h or h in key for h in chosen_norms if h):
                continue
            if any(_box_match_score(eln.bbox, cl.bbox) >= 0.35 for cl in chosen_lines):
                continue
            if any(key in _norm_line(n[0].text) or _norm_line(n[0].text) in key
                   for n in novel):
                continue
            novel.append((eln, pass_words[ei].get(eln.line_index, [])))
    novel.sort(key=lambda x: (x[0].bbox[1], x[0].bbox[0]))
    offset = len(chosen_lines)
    for i, (eln, ewords) in enumerate(novel):
        chosen_lines.append(OcrLine(
            line_index=offset + i + 1, text=eln.text, confidence=eln.confidence,
            bbox=eln.bbox, word_count=eln.word_count))
        chosen_words.extend(OcrWord(text=w.text, confidence=w.confidence,
                                    bbox=w.bbox, line_index=offset + i + 1)
                            for w in ewords)
    for i, ln in enumerate(chosen_lines, 1):
        ln.line_index = i
    # Reindex words to the final line order; primary words were matched by
    # their original line number, so rebuild through the chosen order.
    if len(chosen_lines) == len(primary_lines) and offset == len(primary_lines):
        return chosen_lines, chosen_words
    # Build index map from old primary line numbers to final positions.
    old_to_new: Dict[int, int] = {}
    for pln, cln in zip(primary_lines, chosen_lines[:len(primary_lines)]):
        old_to_new[pln.line_index] = cln.line_index
    fixed: List[OcrWord] = []
    for w in chosen_words:
        fixed.append(OcrWord(text=w.text, confidence=w.confidence, bbox=w.bbox,
                             line_index=old_to_new.get(w.line_index, w.line_index)))
    return chosen_lines, fixed


def _prepare_contrast_image(image: ImagePayload) -> Optional[str]:
    """A grayscale, contrast-stretched, small-image-upscaled copy for rescue passes."""
    if not _has_pil():
        return None
    try:
        from PIL import Image, ImageOps
        with Image.open(io.BytesIO(image.data)) as im:
            work = im.convert("L")
            if work.width < 800 or work.height < 400:
                work = work.resize((work.width * 2, work.height * 2), resample=Image.LANCZOS)
            work = ImageOps.autocontrast(work)
            fd, out_path = tempfile.mkstemp(prefix="rebar_ocr_ensemble_", suffix=".png")
            os.close(fd)
            work.save(out_path, format="PNG")
            return out_path
    except Exception:
        _fell_back()
        return None


def _ocr_cache_dir() -> Optional[str]:
    """Where OCR results are cached, or None when the cache is disabled."""
    if os.environ.get("REBAR_OCR_CACHE", "1").lower() in ("0", "false", "off", "no"):
        return None
    return (os.environ.get("REBAR_OCR_CACHE_DIR")
            or os.path.join(os.path.expanduser("~"), ".cache", "rebar", "ocr"))


def _ocr_cache_key(image: ImagePayload, lang: str, user: str,
                   extra_psms: Tuple[int, ...], apply_personal: bool) -> str:
    digest = image.sha256 or hashlib.sha256(image.data).hexdigest()
    h = hashlib.sha256()
    h.update(_OCR_CACHE_VERSION.encode())
    h.update(f"|{digest}|{lang}|{user}|{int(apply_personal)}|3|{extra_psms}|"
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
        "scale": result.scale,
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
            latency_ms=0.0, error=payload.get("error"),
            scale=float(payload["scale"]))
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


def extract_ocr(image: ImagePayload, lang: str = "eng", user: str = "default",
                apply_personal: bool = True) -> OcrResult:
    """What is written in the picture: the text a reply may quote."""
    got = _read_ocr(image, lang, user, apply_personal)
    attest.read("document", [got.full_text, *(line.text for line in got.lines), *(word.text for word in got.words)])
    return got


def _read_ocr(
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
    key = _ocr_cache_key(image, safe_lang, user, _multipass_psms(), apply_personal)
    path = _ocr_cache_path(key)
    if path:
        payload = _ocr_cache_load(path)
        if payload is not None:
            cached = _ocr_from_payload(payload, safe_lang)
            if cached is not None:      # what is kept is the first reader's result: the rest runs on it
                return _personal(image, _maybe_htr(image, cached, lang), user, apply_personal)
    result = _extract_ocr_uncached(image, lang=lang, user=user,
                                   apply_personal=apply_personal)
    if path and result.available and not result.error:
        _ocr_cache_store(path, _ocr_payload(result))
    return _personal(image, _maybe_htr(image, result, lang), user, apply_personal)


def _personal(image: ImagePayload, read: OcrResult, user: str, wanted: bool) -> OcrResult:
    """The words the general readers were unsure of, read again by the model of this person's own
    handwriting, when they have one. A failure of that model is an error, not a page without it."""
    from organ import handwriting

    name = handwriting.person(user)
    if not wanted or not read.lines or not handwriting.has_model(name):
        return read
    joined = handwriting.read(
        image, name, general_reader=lambda _page: [{"line_index": ln.line_index, "text": ln.text, "confidence": ln.confidence, "bbox": ln.bbox}
                                                   for ln in read.lines])
    changed = [i for i, new in enumerate(joined) if any(w.source == "personal" for w in new.words)]
    if not changed:
        return read
    lines = [replace(ln, text=joined[i].text, confidence=100.0 * joined[i].confidence, word_count=len(joined[i].words)) if i in changed else ln
             for i, ln in enumerate(read.lines)]
    return replace(read, backend="%s+personal" % read.backend, lines=lines, full_text="\n".join(ln.text for ln in lines),
                   word_count=sum(ln.word_count for ln in lines))


def _maybe_htr(image: ImagePayload, base: OcrResult, lang: str) -> OcrResult:
    """HTR enhancement; on by default in conservative ``auto`` mode.

    The base Tesseract result is what gets cached; the handwritten head runs
    on top of it and is skipped entirely when its binary or model is absent.
    ``auto`` (the default) runs HTR on pages Tesseract could not read and
    offers individual low-confidence lines to it as another candidate;
    ``REBAR_OCR_HTR=0`` disables the head.
    """
    raw = os.environ.get("REBAR_OCR_HTR")
    if raw is None:
        # Auto (the default) now also offers low-confidence lines to the HTR
        # head, not only empty pages: a printed line Tesseract misreads is
        # exactly the case another recognizer can rescue.  The merge policy
        # accepts HTR only when it is more confident than Tesseract.
        line_mode = True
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
        _fell_back("HTR head failed; keeping the Tesseract result")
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
        scale = 1.0
        if prep_path:
            with open(prep_path, "rb") as fh:
                scale = _parse_image_header(fh.read())[1] / float(image.width)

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
        extra_psms = _multipass_psms()
        alt_lines: List[OcrLine] = []
        alt_words: List[OcrWord] = []
        primary_words = sum(ln.word_count for ln in lines)
        primary_conf = (sum(all_confs) / len(all_confs)) if all_confs else 0.0
        # The printed-OCR ensemble is a rescue for pages the layout pass
        # barely read: only a low-confidence or nearly empty page pays for
        # PSM 6/11 and the contrast pass, and the primary text is never
        # replaced once it is confident.
        if extra_psms and (primary_words < 8 or primary_conf < 50.0):
            extra_passes: List[Tuple[List[OcrLine], List[OcrWord]]] = []
            for psm in extra_psms:
                try:
                    extra = _run_tesseract(tess, ocr_target, safe_lang, psm)
                    e_lines, e_words, _e_confs = _parse_tsv(extra)
                    if e_lines:
                        extra_passes.append((e_lines, e_words))
                except Exception:
                    _fell_back()
                    pass
            contrast = None
            if primary_conf < 50.0 or primary_words < 8:
                contrast = _prepare_contrast_image(image)
                if contrast:
                    try:
                        extra = _run_tesseract(tess, contrast, safe_lang, 6)
                        e_lines, e_words, _e_confs = _parse_tsv(extra)
                        if e_lines:
                            extra_passes.append((e_lines, e_words))
                    except Exception:
                        _fell_back()
                        pass
            try:
                lines, word_boxes = _fuse_ocr_passes(
                    lines, word_boxes, extra_passes)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            except Exception:
                _fell_back()
                pass
            finally:
                if contrast:
                    try:
                        os.unlink(contrast)
                    except OSError:
                        pass

        lines = _contextual_ocr_correct(lines)
        lines = _lexicon_post_correct(lines)
        if apply_personal:
            try:
                from organ.ocr_self_train import apply_personal_ocr_model
                lines = apply_personal_ocr_model(lines, user=user)
            except Exception:
                _fell_back()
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
            scale=scale,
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
