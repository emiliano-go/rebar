"""OCR for scans and photos of notes, with flags instead of substitutions.

Engines, in order of use:
  1. Tesseract (TSV output) gives lines, words and word confidences.
  2. For a line Tesseract is unsure about (or empty), the Rust HTR head
     (`rebar-htr line`, TrOCR-small handwritten) reads a crop of that line.
     Its raw output is used. The lexicon correction inside `rebar-htr line`
     is NOT used, because it substitutes words silently.
  3. If Tesseract finds almost no text, `rebar-htr page` reads the whole page.

Nothing is substituted. Every word that is not confirmed is returned as
a flagged word, and the renderer typesets flagged words in red and underlines
them. A flagged word is one the engines disagree on or are unsure about: its
text is the best reading, and the reader is asked to check it.
"""
from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

TESS = "tesseract"
WORD_FLAG_CONF = 75.0      # Tesseract word confidence (0-100) below which a word is flagged
LINE_HTR_CONF = 55.0       # line mean confidence below which the HTR head reads the line
HTR_TRUST = 0.80           # HTR line confidence (0-1) needed to trust its words unflagged
HTR_TIMEOUT_S = 120
PAGE_TIMEOUT_S = float(os.environ.get("REBAR_LATEX_PAGE_TIMEOUT_S", "120"))
PAGE_WORD_FLOOR = 6        # below this many Tesseract words, the page-mode HTR runs


@dataclass
class OcrWord:
    text: str
    conf: float            # 0-100
    flagged: bool = False


@dataclass
class OcrLine:
    text: str
    words: List[OcrWord]
    source: str            # "tesseract" | "htr-line" | "htr-page"
    block: int = 0
    conf: float = 0.0
    alternative: Optional[str] = None   # the other reading, when the engines differ
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass
class OcrPage:
    lines: List[OcrLine] = field(default_factory=list)
    engines: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return sum(len(l.words) for l in self.lines)

    @property
    def flagged(self) -> List[dict]:
        out = []
        for i, l in enumerate(self.lines):
            for w in l.words:
                if w.flagged:
                    out.append({"line": i, "word": w.text, "conf": round(w.conf, 1), "source": l.source})
        return out


def tesseract_available() -> bool:
    from shutil import which
    return which(TESS) is not None


def htr_bin() -> Optional[str]:
    from organ.htr_organ import htr_bin as _b
    return _b()


def htr_model_dir() -> Optional[str]:
    from organ.htr_organ import htr_model_dir as _m
    return _m()


def tesseract_lines(path: str, psm: int = 6) -> List[OcrLine]:
    """Lines from Tesseract TSV. Word confidences are kept per word."""
    p = subprocess.run([TESS, path, "stdout", "--psm", str(psm), "tsv"],
                       capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError("tesseract failed: " + p.stderr[:300])
    rows = csv.DictReader(io.StringIO(p.stdout), delimiter="\t", quoting=csv.QUOTE_NONE)
    groups: Dict[Tuple[int, int, int, int], List[dict]] = {}
    order: List[Tuple[int, int, int, int]] = []
    for r in rows:
        if r.get("level") != "5" or not (r.get("text") or "").strip():
            continue
        try:
            conf = float(r["conf"])
        except (KeyError, ValueError):
            continue
        if conf < 0:
            continue
        key = (int(r["block_num"]), int(r["par_num"]), int(r["line_num"]), 0)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append({"text": r["text"].strip(), "conf": conf,
                            "l": int(r["left"]), "t": int(r["top"]),
                            "w": int(r["width"]), "h": int(r["height"])})
    lines: List[OcrLine] = []
    for key in order:
        ws = groups[key]
        words = [OcrWord(w["text"], w["conf"]) for w in ws]
        l = min(w["l"] for w in ws)
        t = min(w["t"] for w in ws)
        rgt = max(w["l"] + w["w"] for w in ws)
        b = max(w["t"] + w["h"] for w in ws)
        mean = sum(w["conf"] for w in ws) / len(ws)
        lines.append(OcrLine(" ".join(w.text for w in words), words, "tesseract",
                             block=key[0], conf=mean, bbox=(l, t, rgt, b)))
    return lines


def _crop(path: str, bbox: Tuple[int, int, int, int], pad: int = 6) -> str:
    from PIL import Image
    im = Image.open(path).convert("L")
    l, t, r, b = bbox
    box = (max(0, l - pad), max(0, t - pad), min(im.width, r + pad), min(im.height, b + pad))
    fd, out = tempfile.mkstemp(prefix="latex_ocr_line_", suffix=".png",
                               dir=os.environ.get("TMPDIR") or None)
    os.close(fd)
    im.crop(box).save(out)
    return out


def htr_line(image_path: str) -> Optional[Tuple[str, float]]:
    """Raw HTR reading of one line image: (text, confidence 0-1) or None."""
    binary, model = htr_bin(), htr_model_dir()
    if not binary or not model:
        return None
    try:
        p = subprocess.run([binary, "line", "--image", image_path, "--model-dir", model, "--json"],
                           capture_output=True, text=True, timeout=HTR_TIMEOUT_S)
        if p.returncode != 0:
            return None
        obj = json.loads(p.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    raw = obj.get("raw_text")
    if raw is None:
        return None
    return raw.strip(), float(obj.get("confidence", 0.0))


def htr_page_lines(path: str) -> Optional[List[str]]:
    """Whole-page HTR reading (detection and recognition), raw text per line."""
    binary, model = htr_bin(), htr_model_dir()
    if not binary or not model:
        return None
    try:
        p = subprocess.run([binary, "page", "--image", path, "--model-dir", model, "--json", "--no-correct"],
                           capture_output=True, text=True, timeout=PAGE_TIMEOUT_S)
        if p.returncode != 0:
            return None
        obj = json.loads(p.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    text = obj.get("full_text")
    if not isinstance(text, str):
        return None
    return [l.strip() for l in text.splitlines() if l.strip()]


def _words_from(text: str, conf: float, source: str) -> List[OcrWord]:
    return [OcrWord(w, conf, flagged=True) for w in text.split()]


def ocr_image(path: str, psm: int = 6, use_htr: bool = True) -> OcrPage:
    """OCR one image. Returns lines with flagged words. Never substitutes a
    word silently: when a line is replaced by a handwriting reading, every
    word of that reading is flagged unless the reading is trusted."""
    page = OcrPage()
    if not tesseract_available():
        page.notes.append("tesseract is not installed")
        return page
    page.engines.append("tesseract")
    lines = tesseract_lines(path, psm=psm)
    use_htr = use_htr and htr_bin() is not None and htr_model_dir() is not None
    if use_htr and len(sum((l.words for l in lines), [])) < PAGE_WORD_FLOOR:
        whole = htr_page_lines(path)
        if whole:
            page.engines.append("htr-page")
            page.notes.append("page mode: Tesseract read almost nothing")
            for t in whole:
                page.lines.append(OcrLine(t, _words_from(t, 0.0, "htr-page"), "htr-page"))
            return page
    cropped_any = False
    for ln in lines:
        if not use_htr or ln.conf >= LINE_HTR_CONF:
            page.lines.append(ln)
            continue
        crop = _crop(path, ln.bbox)
        try:
            got = htr_line(crop)
        finally:
            try:
                os.unlink(crop)
            except OSError:
                pass
        if not got:
            page.lines.append(ln)
            continue
        cropped_any = True
        htr_text, htr_conf = got
        if not htr_text or htr_text == ln.text:
            ln.words = [OcrWord(w.text, w.conf, flagged=w.conf < WORD_FLAG_CONF) for w in ln.words]
            page.lines.append(ln)
            continue
        if htr_conf > ln.conf / 100.0:
            trusted = htr_conf >= HTR_TRUST
            words = [OcrWord(w, htr_conf * 100.0, flagged=not trusted) for w in htr_text.split()]
            new = OcrLine(htr_text, words, "htr-line", block=ln.block, conf=htr_conf * 100.0,
                          alternative=ln.text, bbox=ln.bbox)
            page.lines.append(new)
        else:
            ln.alternative = htr_text
            ln.words = [OcrWord(w.text, w.conf, flagged=w.conf < WORD_FLAG_CONF) for w in ln.words]
            page.lines.append(ln)
    if cropped_any:
        page.engines.append("htr-line")
    for ln in page.lines:
        if ln.source == "tesseract":
            for w in ln.words:
                w.flagged = w.conf < WORD_FLAG_CONF
    return page
