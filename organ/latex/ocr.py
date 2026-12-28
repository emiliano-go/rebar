"""OCR for scans and photos of notes. Flags, never substitutions.

Engines:
  1. Tesseract (TSV) gives lines, words and word confidences.
  2. Lines Tesseract is unsure about (mean confidence below LINE_HTR_CONF) are
     cropped and read in one batch by the Rust HTR head (`rebar-htr batch`,
     TrOCR-small handwritten). Its raw reading is used (`--no-correct`: the
     lexicon correction inside rebar-htr silently replaces words).
  3. If Tesseract finds almost no words, `rebar-htr page` reads the whole page
     and every word is flagged, because nothing confirms it.

Flag rule for a word read by HTR: unflagged only when the word also appears in
Tesseract's reading of the same line (and the HTR confidence reaches HTR_TRUST).
Otherwise the word is flagged. Calibrated on recorded IAM readings in
bench_loop.calibrate_handwriting (tune half, test half).

Flag rule for a Tesseract word: flagged when its confidence is below
WORD_FLAG_CONF.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

TESS = "tesseract"
WORD_FLAG_CONF = 75.0      # Tesseract word confidence (0-100) below which a word is flagged
LINE_HTR_CONF = 55.0       # Tesseract line mean confidence below which the HTR head reads the line
HTR_TRUST = 0.0            # HTR line confidence (0-1) needed, besides agreement, to leave a word unflagged.
                           # Calibrated (bench_loop.calibrate_handwriting): the lowest level meeting the
                           # 1% wrong-unflagged target on the tuning half is 0.0, so agreement alone decides.
HTR_BATCH_TIMEOUT_S = 600
PAGE_TIMEOUT_S = float(os.environ.get("REBAR_LATEX_PAGE_TIMEOUT_S", "120"))
PAGE_WORD_FLOOR = 6        # below this many Tesseract words, whole-page HTR runs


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
    alternative: Optional[str] = None   # the other engine's reading of the line, if different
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
    return shutil.which(TESS) is not None


def htr_bin() -> Optional[str]:
    from organ.htr_organ import htr_bin as _b
    return _b()


def htr_model_dir() -> Optional[str]:
    from organ.htr_organ import htr_model_dir as _m
    return _m()


def htr_ready() -> bool:
    return bool(htr_bin()) and bool(htr_model_dir())


def norm_token(w: str) -> str:
    return re.sub(r"[^\w]", "", w.lower())


def tesseract_lines(path: str, psm: int = 6) -> List[OcrLine]:
    """Lines from Tesseract TSV, with per-word confidences."""
    p = subprocess.run([TESS, path, "stdout", "--psm", str(psm), "tsv"],
                       capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError("tesseract failed: " + p.stderr[:300])
    rows = csv.DictReader(io.StringIO(p.stdout), delimiter="\t", quoting=csv.QUOTE_NONE)
    groups: Dict[Tuple[int, int, int], List[dict]] = {}
    order: List[Tuple[int, int, int]] = []
    for r in rows:
        if r.get("level") != "5" or not (r.get("text") or "").strip():
            continue
        try:
            conf = float(r["conf"])
        except (KeyError, ValueError):
            continue
        if conf < 0:
            continue
        key = (int(r["block_num"]), int(r["par_num"]), int(r["line_num"]))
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
        bbox = (min(w["l"] for w in ws), min(w["t"] for w in ws),
                max(w["l"] + w["w"] for w in ws), max(w["t"] + w["h"] for w in ws))
        mean = sum(w["conf"] for w in ws) / len(ws)
        lines.append(OcrLine(" ".join(w.text for w in words), words, "tesseract",
                             block=key[0], conf=mean, bbox=bbox))
    return lines


def _crop(image, bbox: Tuple[int, int, int, int], out_path: str, pad: int = 6) -> None:
    l, t, r, b = bbox
    box = (max(0, l - pad), max(0, t - pad), min(image.width, r + pad), min(image.height, b + pad))
    image.crop(box).save(out_path)


def htr_batch(image_paths: List[str]) -> Dict[str, Tuple[str, float]]:
    """Raw HTR readings for many line images in one rebar-htr process.
    Returns {path: (raw_text, confidence in 0-1)}; missing entries failed."""
    binary, model = htr_bin(), htr_model_dir()
    if not binary or not model or not image_paths:
        return {}
    work = tempfile.mkdtemp(prefix="latex_htr_")
    try:
        manifest = os.path.join(work, "in.jsonl")
        out = os.path.join(work, "out.jsonl")
        with open(manifest, "w", encoding="utf-8") as f:
            for p in image_paths:
                f.write(json.dumps({"image": p}) + "\n")
        subprocess.run([binary, "batch", "--manifest", manifest, "--out", out,
                        "--model-dir", model, "--no-correct"],
                       capture_output=True, text=True, timeout=HTR_BATCH_TIMEOUT_S)
        res: Dict[str, Tuple[str, float]] = {}
        if os.path.exists(out):
            with open(out, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if "htr_raw" in obj:
                        res[obj["image"]] = (str(obj["htr_raw"]).strip(),
                                             float(obj.get("htr_confidence", 0.0)))
        return res
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def htr_page(path: str) -> Optional[List[str]]:
    """Whole-page HTR reading. Returns text lines, or None when unavailable or failed."""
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


def _agreement_words(htr_text: str, tess_text: str, conf01: float) -> List[OcrWord]:
    tess_set = {norm_token(t) for t in tess_text.split() if norm_token(t)}
    words = []
    for w in htr_text.split():
        nt = norm_token(w)
        if not nt:
            words.append(OcrWord(w, conf01 * 100.0, flagged=True))
            continue
        confirmed = nt in tess_set and conf01 >= HTR_TRUST
        words.append(OcrWord(w, conf01 * 100.0, flagged=not confirmed))
    return words


def ocr_image(path: str, psm: int = 6, use_htr: bool = True) -> OcrPage:
    """OCR one image. Returns lines whose words carry flags. Nothing is replaced
    silently: a line read by HTR keeps Tesseract's reading as `alternative`."""
    page = OcrPage()
    if not tesseract_available():
        page.notes.append("tesseract is not installed; no OCR text")
        return page
    page.engines.append("tesseract")
    lines = tesseract_lines(path, psm=psm)
    use_htr = use_htr and htr_ready() and not os.environ.get("REBAR_LATEX_NO_HTR")
    if use_htr and sum(len(l.words) for l in lines) < PAGE_WORD_FLOOR:
        whole = htr_page(path)
        if whole:
            page.engines.append("htr-page")
            page.notes.append("whole-page HTR used: Tesseract read almost nothing; every word flagged")
            for t in whole:
                page.lines.append(OcrLine(t, [OcrWord(w, 0.0, True) for w in t.split()], "htr-page"))
            return page
        if whole is None:
            page.notes.append("whole-page HTR unavailable or timed out; Tesseract text only")
    candidates = [i for i, ln in enumerate(lines) if use_htr and ln.conf < LINE_HTR_CONF]
    readings: Dict[str, Tuple[str, float]] = {}
    if candidates:
        from PIL import Image
        work = tempfile.mkdtemp(prefix="latex_ocr_")
        try:
            img = Image.open(path).convert("L")
            crops = []
            for i in candidates:
                cp = os.path.join(work, f"line_{i:04d}.png")
                _crop(img, lines[i].bbox, cp)
                crops.append(cp)
            readings = htr_batch(crops)
            # Keyed by path inside the batch; map back to the line index.
            readings = {os.path.basename(k): v for k, v in readings.items()}
        finally:
            shutil.rmtree(work, ignore_errors=True)
        page.engines.append("htr-line")
        if not readings:
            page.notes.append("HTR line reading unavailable; Tesseract text kept, weak lines flagged")
    for i, ln in enumerate(lines):
        if i in candidates:
            got = readings.get(f"line_{i:04d}.png")
            if got and got[0]:
                htr_text, htr_conf = got
                ln_new = OcrLine(htr_text, _agreement_words(htr_text, ln.text, htr_conf),
                                 "htr-line", block=ln.block, conf=htr_conf * 100.0,
                                 alternative=ln.text, bbox=ln.bbox)
                page.lines.append(ln_new)
                continue
        for w in ln.words:
            w.flagged = w.conf < WORD_FLAG_CONF
        page.lines.append(ln)
    return page
