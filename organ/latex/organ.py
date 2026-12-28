"""Entry point for the big loop: `run(request, files)`.

    run(request: str | None, files: list[str] | None = None,
        outdir: str | None = None) -> dict

Returns a dict:
    status   "done"    every attempted file produced a .tex that compiled
             "failed"  at least one attempted file did not compile, or raised
             "missing" no file or request gave usable content (absent files,
                       blank OCR, no source text in the request)
    text     one-line summary for the loop
    produced list of absolute paths written (.tex always; .pdf when compiled)
    compile_log  TeX log text of the failing or last compile(s)
    items    one record per input: source, status, tex, pdf, flagged words,
             repairs, reason, errors, fidelity figures

A .tex file is only reported as produced when it compiled. OCR never replaces a
word: unconfirmed words are typeset in red and listed under "Words to check".
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
import unicodedata
from typing import Dict, List, Optional

from .compile import compile_tex
from .escape import UNC_CLOSE, UNC_OPEN
from .model import Document, Heading, Lines, ListBlock, Paragraph
from .parse import parse_csv, parse_markdown, parse_text
from .render import plain_reference, render_document

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = os.path.join(REPO_ROOT, ".rebar", "latex_out")
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
MAX_PDF_PAGES = 20
_TEX_ERR_LINE = re.compile(r"^\S+\.tex:(\d+): (.*)$")


def _safe_stem(path: str, taken: set) -> str:
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(path))[0]).strip("_") or "doc"
    stem, k = base, 2
    while stem in taken:
        stem = f"{base}_{k}"
        k += 1
    taken.add(stem)
    return stem


def _fidelity(source: str, pdf_text: str) -> dict:
    """Characters of the raw source that do not appear in the typeset PDF text.
    Compares the NFC source with the PDF, so x^2 -> x2 shows up here."""
    src = unicodedata.normalize("NFC", source)
    out = unicodedata.normalize("NFC", pdf_text)
    missing = sorted({c for c in src if ord(c) > 127 and not c.isspace() and c not in out})
    return {"nonascii_missing_from_pdf": missing}


def _lines_block(lines: List[str]) -> Lines:
    return Lines([l for l in lines if l.strip()])


def _ocr_document(path: str) -> tuple:
    """(Document, flagged list, notes) for one image."""
    from .ocr import ocr_image
    page = ocr_image(path)
    doc = Document()
    flagged: List[dict] = []
    notes = list(page.notes) + ["engines: " + ", ".join(page.engines)] if page.engines else list(page.notes)
    if page.word_count == 0:
        return doc, flagged, notes
    current_block = None
    buf: List[str] = []

    def flush():
        if buf:
            doc.blocks.append(_lines_block(buf[:]))
            buf.clear()

    for i, ln in enumerate(page.lines):
        if current_block is not None and ln.block != current_block:
            flush()
        current_block = ln.block
        pieces = []
        for w in ln.words:
            if w.flagged:
                pieces.append(UNC_OPEN + w.text + UNC_CLOSE)
            else:
                pieces.append(w.text)
        buf.append(" ".join(pieces))
        for w in ln.words:
            if w.flagged:
                flagged.append({"line": i + 1, "word": w.text, "source": ln.source,
                                "conf": round(w.conf, 1)})
    flush()
    if flagged:
        doc.blocks.append(Heading(2, "Words to check"))
        doc.blocks.append(ListBlock(False, [f"line {f['line']}: {f['word']}" for f in flagged]))
    return doc, flagged, notes


def _pdf_document(path: str, work: str) -> tuple:
    """Text layer first. Pages with no text layer are rasterised and OCR'd."""
    text = subprocess.run(["pdftotext", "-enc", "UTF-8", path, "-"],
                          capture_output=True, text=True, timeout=120).stdout
    if text.strip():
        doc = parse_text(text)
        return doc, [], ["text layer used"]
    pdf_pages = min(MAX_PDF_PAGES, _pdf_pages(path))
    prefix = os.path.join(work, "page")
    subprocess.run(["pdftoppm", "-r", "300", "-l", str(pdf_pages), "-png", path, prefix],
                   capture_output=True, timeout=600, check=False)
    doc = Document()
    flagged: List[dict] = []
    notes = ["no text layer: OCR of %d page(s)" % pdf_pages]
    for name in sorted(os.listdir(work)):
        if not name.startswith("page") or not name.endswith(".png"):
            continue
        sub, fl, nt = _ocr_document(os.path.join(work, name))
        notes.extend(nt)
        if sub.blocks:
            doc.blocks.extend(sub.blocks)
        flagged.extend(fl)
    return doc, flagged, notes


def _pdf_pages(path: str) -> int:
    out = subprocess.run(["pdfinfo", path], capture_output=True, text=True, timeout=60).stdout
    m = re.search(r"^Pages:\s+(\d+)", out, re.M)
    return int(m.group(1)) if m else 1


def _tidy(tex: str) -> str:
    lines = [l.rstrip() for l in tex.split("\n")]
    out: List[str] = []
    blank = 0
    for l in lines:
        if not l.strip():
            blank += 1
            if blank > 1:
                continue
        else:
            blank = 0
        out.append(l)
    return "\n".join(out).strip("\n") + "\n"


_REPAIRS = [
    re.compile(r"Misplaced alignment tab character &|Extra alignment tab"),
    re.compile(r"Missing \$ inserted"),
    re.compile(r"Missing # inserted|Illegal parameter number|macro parameter character #"),
]


def _repair_line(line: str, kind: str) -> str:
    """Escape one character class on a line, leaving existing escapes alone."""
    if kind == "&":
        return re.sub(r"(?<!\\)&", r"\\&", line)
    if kind == "#":
        return re.sub(r"(?<!\\)#", r"\\#", line)
    # Missing $: escape _ and ^ outside $...$ spans and outside commands.
    parts = re.split(r"(\$[^$]*\$)", line)
    fixed = []
    for p in parts:
        if p.startswith("$"):
            fixed.append(p)
        else:
            fixed.append(re.sub(r"(?<![\\])([_^])", r"\\\1", p))
    return "".join(fixed)


def repair_tex(src: str, build_root: str) -> tuple:
    """Compile a user .tex. Deterministic repairs only, driven by the TeX log:
    stray & # _ ^ on the error line are escaped. Each repair is listed.
    Returns (tex, repairs, compile_result)."""
    repairs: List[str] = []
    tex = src
    res = compile_tex(tex, build_root)
    for _ in range(4):
        if res.ok:
            break
        changed = False
        lines = tex.split("\n")
        for err in res.log.splitlines():
            m = _TEX_ERR_LINE.match(err)
            if not m:
                continue
            ln, msg = int(m.group(1)), m.group(2)
            if not (1 <= ln <= len(lines)):
                continue
            for rx in _REPAIRS:
                if rx.search(msg):
                    kind = "&" if "alignment" in msg else ("#" if "#" in msg else "_^")
                    new = _repair_line(lines[ln - 1], kind)
                    if new != lines[ln - 1]:
                        repairs.append(f"line {ln}: escaped {kind} ({msg[:60]})")
                        lines[ln - 1] = new
                        changed = True
                    break
        if not changed:
            break
        tex = "\n".join(lines)
        res = compile_tex(tex, build_root)
    return tex, repairs, res


def _from_text(text: str, kind: str):
    if kind == "md":
        return parse_markdown(text)
    if kind == "csv":
        return parse_csv(text)
    return parse_text(text)


def _looks_like_source(request: str) -> bool:
    r = request.strip()
    if not r:
        return False
    return bool(re.search(r"\\begin\{|\\\[|\$\$|\$[^$\s][^$]*\$|^\s*#{1,6}\s|^\s*\|.*\|\s*$|^```|\\section|\\frac", r, re.M))


def _finish(stem: str, tex: str, outdir: str, build_root: str, source_text: str, extra: dict) -> dict:
    res = compile_tex(tex, build_root)
    item = dict(extra)
    item["compiled"] = res.ok
    item["errors"] = res.errors
    item["overfull"] = res.overfull
    item["missing_chars"] = res.missing_chars
    if not res.ok:
        item["status"] = "failed"
        item["compile_log"] = res.log
        return item
    tex_out = os.path.join(outdir, stem + ".tex")
    pdf_out = os.path.join(outdir, stem + ".pdf")
    with open(tex_out, "w", encoding="utf-8") as f:
        f.write(_tidy(tex))
    shutil.copy(res.pdf_path, pdf_out)
    item["status"] = "done"
    item["tex"] = tex_out
    item["pdf"] = pdf_out
    if source_text is not None:
        try:
            pdf_txt = subprocess.run(["pdftotext", "-enc", "UTF-8", pdf_out, "-"],
                                     capture_output=True, text=True, timeout=60).stdout
            item["fidelity"] = _fidelity(source_text, pdf_txt)
        except (OSError, subprocess.TimeoutExpired):
            pass
    item["compile_log"] = res.log_tail
    return item


def run(request: Optional[str], files: Optional[List[str]] = None,
        outdir: Optional[str] = None) -> dict:
    """Entry point. See the module docstring for the returned fields."""
    t0 = time.time()
    outdir = os.path.abspath(outdir or os.environ.get("REBAR_LATEX_OUT") or
                             os.path.join(DEFAULT_OUT, time.strftime("%Y%m%d-%H%M%S")))
    os.makedirs(outdir, exist_ok=True)
    build_root = os.path.join(outdir, ".build")
    items: List[dict] = []
    taken: set = set()
    try:
        files = list(files or [])
        if not files:
            if request and _looks_like_source(request):
                doc = parse_markdown(request)
                tex = render_document(doc)
                stem = _safe_stem("request.md", taken)
                items.append(_finish(stem, tex, outdir, build_root, request,
                                     {"source": "request", "kind": "md"}))
            else:
                return _result("missing", "no files and no LaTeX or structured source text in the request",
                               [], "", items, t0)
        for path in files:
            items.append(_one(path, outdir, build_root, taken))
    except Exception as e:  # never raise into the loop
        import traceback
        items.append({"source": "run", "status": "failed", "reason": f"{type(e).__name__}: {e}",
                      "compile_log": traceback.format_exc()[-4000:]})
    return _summarise(items, outdir, t0)


def _one(path: str, outdir: str, build_root: str, taken: set) -> dict:
    ap = os.path.abspath(path)
    base = {"source": ap}
    if not os.path.isfile(ap):
        return dict(base, status="missing", reason="file not found")
    ext = os.path.splitext(ap)[1].lower()
    stem = _safe_stem(ap, taken)
    try:
        if ext == ".tex":
            with open(ap, encoding="utf-8", errors="replace") as f:
                src = f.read()
            if not src.strip():
                return dict(base, status="missing", reason="empty .tex file")
            tex, repairs, res = repair_tex(src, build_root)
            item = dict(base, kind="tex", repairs=repairs)
            if not res.ok:
                item.update(status="failed", errors=res.errors, compile_log=res.log)
                return item
            return _finish(stem, tex, outdir, build_root, None, item)
        if ext in IMAGE_EXT or ext == ".pdf":
            work = os.path.join(build_root, "src-" + stem)
            os.makedirs(work, exist_ok=True)
            if ext == ".pdf":
                doc, flagged, notes = _pdf_document(ap, work)
                kind = "pdf"
                source_text = None
            else:
                doc, flagged, notes = _ocr_document(ap)
                kind = "image"
                source_text = None
            if not doc.blocks:
                return dict(base, kind=kind, status="missing", reason="no text recognised", notes=notes)
            tex = render_document(doc)
            return _finish(stem, tex, outdir, build_root, source_text,
                           dict(base, kind=kind, notes=notes, flagged=flagged,
                                reference_chars=len(plain_reference(doc))))
        if ext in (".md", ".markdown", ".txt", ".csv"):
            with open(ap, encoding="utf-8", errors="replace") as f:
                src = f.read()
            if not src.strip():
                return dict(base, status="missing", reason="empty file")
            kind = {".md": "md", ".markdown": "md", ".csv": "csv"}.get(ext, "txt")
            doc = _from_text(src, kind)
            tex = render_document(doc)
            return _finish(stem, tex, outdir, build_root, src,
                           dict(base, kind=kind, warnings=doc.warnings))
        return dict(base, status="failed", reason=f"unsupported file type {ext or '(none)'}")
    except Exception as e:
        return dict(base, status="failed", reason=f"{type(e).__name__}: {e}")


def _summarise(items: List[dict], outdir: str, t0: float) -> dict:
    statuses = [i.get("status") for i in items]
    produced = [i[k] for i in items for k in ("tex", "pdf") if i.get("status") == "done" and i.get(k)]
    if any(s == "failed" for s in statuses):
        status = "failed"
    elif any(s == "done" for s in statuses):
        status = "done"
    else:
        status = "missing"
    done = sum(1 for s in statuses if s == "done")
    flagged = sum(len(i.get("flagged", [])) for i in items)
    if status == "missing":
        reasons = [str(i.get("reason")) for i in items if i.get("reason")]
        text = "; ".join(reasons) or "no usable content"
    else:
        text = f"{done}/{len(items)} compiled to .tex in {outdir}"
    if flagged:
        text += f"; {flagged} word(s) flagged to check"
    log = "\n".join(i.get("compile_log", "") for i in items if i.get("status") == "failed")
    return _result(status, text, produced, log, items, t0)


def _result(status: str, text: str, produced: List[str], log: str, items: List[dict], t0: float) -> dict:
    return {"status": status, "text": text, "produced": produced, "compile_log": log,
            "items": items, "seconds": round(time.time() - t0, 2)}
