"""Corpus benchmark: compile rate and text fidelity.

Input kinds
- md / txt / csv: source files, parsed and compiled directly.
- pdf: PDFs rendered by this renderer, text recovered with pdftotext, then re-converted.
- scan: source text rendered to a PNG with noise, OCR'd with tesseract, then converted.
- hand: IAM handwriting line images, recognised with TrOCR, then converted.

Reported per kind: compile rate, render CER (PDF text vs document-model text),
and for pdf/scan/hand the upstream CER (recovered/OCR text vs source).
"""
from __future__ import annotations

import glob
import json
import os
import random
import subprocess
import sys
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .cli import convert
from .escape import plain_text
from .metrics import cer, normalize, pdf_text

SRC = "/data/agent-work/latex/samples/src"
OUT = "/data/agent-work/latex/samples/out"
IAM = "/data/agent-work/htr-eval/iam_lines"


def _font(size: int = 28):
    for p in ["/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    raise RuntimeError("no TTF font found for scan rendering")


def _text_png(text: str, path: str, seed: int) -> None:
    rnd = random.Random(seed)
    font = _font(26)
    lines = []
    for para in text.split("\n"):
        words, cur = para.split(), ""
        for w in words:
            cand = (cur + " " + w).strip()
            if font.getlength(cand) > 1400:
                lines.append(cur); cur = w
            else:
                cur = cand
        lines.append(cur)
    h = 60 + 40 * len(lines)
    img = Image.new("L", (1500, max(h, 200)), 255)
    d = ImageDraw.Draw(img)
    for i, l in enumerate(lines):
        d.text((50, 40 + 40 * i), l, fill=0, font=font)
    img = img.rotate(rnd.uniform(-0.6, 0.6), fillcolor=255, expand=False)
    img = img.filter(ImageFilter.GaussianBlur(0.7))
    px = img.load()
    for _ in range(img.width * img.height // 60):
        x, y = rnd.randrange(img.width), rnd.randrange(img.height)
        px[x, y] = rnd.choice([0, 255, 200])
    img.save(path)


def _tesseract(png: str) -> str:
    p = subprocess.run(["tesseract", png, "stdout", "--psm", "6"], capture_output=True, text=True, timeout=120)
    return p.stdout


def _md_text(path: str) -> str:
    return open(path, encoding="utf-8").read()


def _result(name, kind, rep, src_ref, upstream=None):
    return {"name": name, "kind": kind, "ok": rep["ok"], "errors": rep["errors"][:2],
            "render_cer": rep.get("render_cer"), "upstream_cer": upstream,
            "overfull": rep["overfull"], "missing_chars": rep["missing_chars"]}


def run(out_dir: str = OUT, hand_n: int = 6, scan_n: int = 4) -> List[dict]:
    os.makedirs(out_dir, exist_ok=True)
    results: List[dict] = []
    srcs = sorted(glob.glob(os.path.join(SRC, "*.md")) + glob.glob(os.path.join(SRC, "*.txt"))
                  + glob.glob(os.path.join(SRC, "*.csv")))
    for path in srcs:
        stem = os.path.splitext(os.path.basename(path))[0]
        kind = {".md": "md", ".txt": "txt", ".csv": "csv"}[os.path.splitext(path)[1]]
        rep = convert(_md_text(path), kind, out_dir, stem, title=None)
        ref = rep.get("reference", "")
        results.append(_result(stem, kind, rep, ref))
    # PDF round trip: render markdown sources to PDF, recover text, re-convert.
    for stem in ["md01_notes", "md04_table", "md10_mixed", "md02_math"]:
        rep = convert(_md_text(os.path.join(SRC, stem + ".md")), "md", out_dir, stem)
        if not rep["ok"]:
            results.append(_result(stem, "pdf", rep, "")); continue
        rec = pdf_text(rep["pdf"])
        src_plain = plain_text(_md_text(os.path.join(SRC, stem + ".md")))
        rep2 = convert(rec, "txt", out_dir, stem + "_from_pdf")
        results.append(_result(stem + "_from_pdf", "pdf", rep2, rep2["reference"],
                               upstream=cer(src_plain, rec)))
    # Scanned: render text, OCR, convert.
    scan_src = ["txt01_letter", "txt02_minutes", "txt03_ocrnotes", "txt05_accents"][:scan_n]
    for k, stem in enumerate(scan_src):
        text = _md_text(os.path.join(SRC, stem + ".txt"))
        png = os.path.join(out_dir, stem + "_scan.png")
        _text_png(text, png, seed=k)
        ocr = _tesseract(png)
        rep = convert(ocr, "txt", out_dir, stem + "_scan")
        results.append(_result(stem + "_scan", "scan", rep, rep["reference"],
                               upstream=cer(text, ocr)))
    # Handwritten: IAM lines recognised by TrOCR.
    from .htr import TrOCRLines
    rows = [json.loads(l) for l in open(os.path.join(IAM, "corrected.jsonl"))][:hand_n]
    m = TrOCRLines()
    hyps = m.recognize([Image.open(os.path.join(IAM, "iam_%05d.png" % i)) for i in range(len(rows))])
    for i, (row, hyp) in enumerate(zip(rows, hyps)):
        rep = convert(hyp, "txt", out_dir, "hand_%02d" % i)
        results.append(_result("hand_%02d" % i, "hand", rep, rep["reference"], upstream=cer(row["gold"], hyp)))
    return results


def summarize(results: List[dict]) -> dict:
    by = {}
    for r in results:
        by.setdefault(r["kind"], []).append(r)
    out = {}
    for k, rs in by.items():
        ok = [r for r in rs if r["ok"]]
        rc = [r["render_cer"] for r in ok if r["render_cer"] is not None]
        up = [r["upstream_cer"] for r in rs if r["upstream_cer"] is not None]
        out[k] = {"n": len(rs), "compiled": len(ok),
                  "compile_rate": round(len(ok) / len(rs), 3),
                  "mean_render_cer": round(sum(rc) / len(rc), 4) if rc else None,
                  "mean_upstream_cer": round(sum(up) / len(up), 4) if up else None}
    out["total"] = {"n": len(results), "compiled": sum(r["ok"] for r in results)}
    return out


if __name__ == "__main__":
    res = run()
    print(json.dumps({"summary": summarize(res), "results": res}, indent=1, ensure_ascii=False))
