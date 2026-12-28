"""Entry point for the big loop: `run(request, files)`.

    run(request: str | None, files: list[str] | None = None,
        outdir: str | None = None) -> dict

Returns a dict:
    status       "done"    every input produced a .tex that compiled
                 "failed"  an input was attempted and did not compile, or raised
                 "missing" an input was absent, empty, had no recognisable text,
                           or the request had no usable source (see text)
    text         one-line summary, with the reasons when not done
    produced     absolute paths written: .tex always, .pdf beside it
    compile_log  TeX logs of every compile attempted, with headers
    items        one record per input: source, kind, status, tex, pdf, errors,
                 repairs, flagged words, notes, fidelity figures

A .tex file is only produced when it compiled, and it is exactly the text that
compiled. OCR never replaces a word: unconfirmed words are typeset in red,
underlined, and listed under "Words to check".
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
import traceback
import unicodedata
from typing import List, Optional

from .compile import compile_tex
from .escape import UNC_CLOSE, UNC_OPEN
from .model import Document, Heading, Lines
from .parse import parse_csv, parse_markdown, parse_text
from .render import plain_reference, render_document

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = os.path.join(REPO_ROOT, ".rebar", "latex_out")
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
MAX_PDF_PAGES = 60
_TEX_ERR_LINE = re.compile(r"^\S+\.tex:(\d+): (.*)$")
_TEXT_WORDS = 3            # a PDF page with fewer text-layer words is treated as scanned


def _safe_stem(path: str, taken: set) -> str:
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(path))[0]).strip("_") or "doc"
    stem, k = base, 2
    while stem in taken:
        stem = f"{base}_{k}"
        k += 1
    taken.add(stem)
    return stem


def _fidelity(source: str, pdf_text: str) -> dict:
    """Non-ASCII characters of the raw source that the PDF text layer does not
    show. A dropped superscript or fraction shows up here. Some symbols are
    missing from pdftotext only because of how their glyphs are encoded, so
    read this list next to a rendered page."""
    src = unicodedata.normalize("NFC", source)
    out = unicodedata.normalize("NFC", pdf_text)
    missing = sorted({c for c in src if ord(c) > 127 and not c.isspace() and c not in out})
    return {"nonascii_missing_from_pdf": missing}


def _pdf_pages(path: str) -> int:
    out = subprocess.run(["pdfinfo", path], capture_output=True, text=True, timeout=60).stdout
    m = re.search(r"^Pages:\s+(\d+)", out, re.M)
    return int(m.group(1)) if m else 0


def _grouped(flagged: List[dict], where: str) -> List[str]:
    """One list line per OCR line: 'line 3: word, word'. Page scans prefix the page."""
    groups: dict = {}
    for f in flagged:
        key = (f.get("page", 0), f["line"])
        groups.setdefault(key, []).append(f["word"])
    out = []
    for (page, line), words in groups.items():
        head = f"page {page}, line {line}" if where == "page" else f"line {line}"
        out.append(f"{head}: " + ", ".join(words))
    return out


def _ocr_document(path: str, flags_section: bool = True):
    """(Document, flagged list, notes) for one image."""
    from .ocr import ocr_image
    page = ocr_image(path)
    doc = Document()
    flagged: List[dict] = []
    notes = list(page.notes)
    if page.engines:
        notes.append("engines: " + ", ".join(page.engines))
    if page.word_count == 0:
        return doc, flagged, notes
    block_lines: List[str] = []
    current = None
    body: List[str] = []
    for i, ln in enumerate(page.lines):
        if current is not None and ln.block != current and block_lines:
            doc.blocks.append(Lines(block_lines))
            block_lines = []
        current = ln.block
        pieces = [UNC_OPEN + w.text + UNC_CLOSE if w.flagged else w.text for w in ln.words]
        block_lines.append(" ".join(pieces))
        for w in ln.words:
            if w.flagged:
                flagged.append({"line": i + 1, "word": w.text, "source": ln.source,
                                "conf": round(w.conf, 1)})
    if block_lines:
        doc.blocks.append(Lines(block_lines))
    if flagged and flags_section:
        doc.blocks.append(Heading(2, "Words to check"))
        doc.blocks.append(Lines(_grouped(flagged, "line")))
    return doc, flagged, notes


def _pdf_document(path: str, work: str):
    """Per page: the text layer when it has words, otherwise the page is
    rasterised and OCR'd. Every page is accounted for in the notes."""
    n = _pdf_pages(path)
    if n == 0:
        raise RuntimeError("pdfinfo could not read the page count")
    if n > MAX_PDF_PAGES:
        raise RuntimeError(f"PDF has {n} pages; the limit is {MAX_PDF_PAGES}. Split it and run again.")
    doc = Document()
    flagged: List[dict] = []
    notes: List[str] = []
    for p in range(1, n + 1):
        text = subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), "-enc", "UTF-8", path, "-"],
                              capture_output=True, text=True, timeout=120).stdout
        if len(text.split()) >= _TEXT_WORDS:
            sub = parse_text(text)
            doc.blocks.extend(sub.blocks)
            notes.append(f"page {p}: text layer")
            continue
        img = os.path.join(work, f"page-{p:03d}")
        subprocess.run(["pdftoppm", "-r", "300", "-f", str(p), "-l", str(p), "-png", "-singlefile",
                        path, img], capture_output=True, timeout=600, check=False)
        if not os.path.exists(img + ".png"):
            notes.append(f"page {p}: could not rasterise; page not included")
            continue
        sub, fl, nt = _ocr_document(img + ".png", flags_section=False)
        notes.append(f"page {p}: scanned, OCR")
        notes.extend(f"page {p}: {x}" for x in nt)
        doc.blocks.extend(sub.blocks)
        flagged.extend(dict(f, page=p) for f in fl)
    if flagged:
        doc.blocks.append(Heading(2, "Words to check"))
        doc.blocks.append(Lines(_grouped(flagged, "page")))
    return doc, flagged, notes


def _tidy(tex: str) -> str:
    """Trailing spaces removed and runs of blank lines collapsed, outside
    verbatim blocks (their content is kept exactly)."""
    out: List[str] = []
    blank = 0
    in_verb = False
    for raw in tex.split("\n"):
        if in_verb:
            out.append(raw)
            if raw.strip().startswith("\\end{verbatim}"):
                in_verb = False
            continue
        line = raw.rstrip()
        if "\\begin{verbatim}" in line:
            in_verb = True
        if not line.strip():
            blank += 1
            if blank > 1:
                continue
        else:
            blank = 0
        out.append(line)
    return "\n".join(out).strip("\n") + "\n"


_REPAIRS = [
    re.compile(r"Misplaced alignment tab character &"),
    re.compile(r"Missing \$ inserted"),
    re.compile(r"Missing # inserted|Illegal parameter number|macro parameter character #"),
]


def _repair_line(line: str, kind: str) -> str:
    """Escape one character class on a line, leaving existing escapes alone.
    `_` and `^` outside math become their literal text, never a TeX command."""
    if kind == "&":
        return re.sub(r"(?<!\\)&", r"\\&", line)
    if kind == "#":
        return re.sub(r"(?<!\\)#", r"\\#", line)
    parts = re.split(r"(\$[^$]*\$)", line)
    fixed = []
    for p in parts:
        if p.startswith("$"):
            fixed.append(p)
            continue
        p = re.sub(r"(?<!\\)_", r"\\_", p)
        p = re.sub(r"(?<!\\)\^", r"\\textasciicircum{}", p)
        fixed.append(p)
    return "".join(fixed)


def repair_tex(src: str, build_root: str, texinputs: Optional[str] = None):
    """Compile a user .tex. Repairs are driven by the TeX log only: stray & # _ ^
    on the reported line are escaped. Each repair is recorded.
    Returns (tex, repairs, compile_result, logs)."""
    repairs: List[str] = []
    logs: List[str] = []
    tex = _tidy(src)
    res = compile_tex(tex, build_root, texinputs=texinputs)
    logs.append(res.log)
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
        res = compile_tex(tex, build_root, texinputs=texinputs)
        logs.append(res.log)
    return tex, repairs, res, logs


def _looks_like_source(request: str) -> bool:
    r = request.strip()
    if not r:
        return False
    return bool(re.search(r"\\begin\{|\\\[|\\\(|\$\$|\$[^$\s][^$]*\$|^\s*#{1,6}\s|^\s*\|.*\|\s*$|^```|^\\[A-Za-z]+",
                          r, re.M))


def _finish(stem: str, tex: str, outdir: str, build_root: str, source_text: Optional[str],
            extra: dict, texinputs: Optional[str] = None) -> dict:
    """Compile the exact text that will be written, then write it and the PDF."""
    item = dict(extra)
    tex = _tidy(tex)
    res = compile_tex(tex, build_root, texinputs=texinputs)
    item["compiled"] = res.ok
    item["errors"] = res.errors
    item["overfull"] = res.overfull
    item["missing_chars"] = res.missing_chars
    item["compile_log"] = res.log
    if not res.ok:
        item["status"] = "failed"
        return item
    tex_out = os.path.join(outdir, stem + ".tex")
    pdf_out = os.path.join(outdir, stem + ".pdf")
    with open(tex_out, "w", encoding="utf-8") as f:
        f.write(tex)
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
            if request and "\\documentclass" in request:
                os.makedirs(build_root, exist_ok=True)
                src_path = os.path.join(build_root, "request.tex")
                with open(src_path, "w", encoding="utf-8") as f:
                    f.write(request)
                items.append(_one(src_path, outdir, build_root, taken, label="request"))
            elif request and _looks_like_source(request):
                tex = render_document(parse_markdown(request))
                items.append(_finish(_safe_stem("request.md", taken), tex, outdir, build_root,
                                     request, {"source": "request", "kind": "md"}))
            else:
                return _result("missing", "no files, and the request has no LaTeX or structured source text",
                               [], "", items, t0)
        for path in files:
            items.append(_one(path, outdir, build_root, taken))
    except Exception as e:  # never raise into the loop
        items.append({"source": "run", "status": "failed", "reason": f"{type(e).__name__}: {e}",
                      "compile_log": traceback.format_exc()[-4000:]})
    return _summarise(items, outdir, t0)


def _one(path: str, outdir: str, build_root: str, taken: set, label: Optional[str] = None) -> dict:
    ap = os.path.abspath(path)
    base = {"source": label or ap}
    if not os.path.isfile(ap):
        return dict(base, status="missing", reason=f"file not found: {ap}")
    ext = os.path.splitext(ap)[1].lower()
    stem = _safe_stem(ap if not label else "request.tex", taken)
    texinputs = os.path.dirname(ap)
    try:
        if ext == ".tex":
            with open(ap, encoding="utf-8", errors="replace") as f:
                src = f.read()
            if not src.strip():
                return dict(base, kind="tex", status="missing", reason=f"empty .tex file: {ap}")
            tex, repairs, res, logs = repair_tex(src, build_root, texinputs=texinputs)
            item = dict(base, kind="tex", repairs=repairs)
            if not res.ok:
                item.update(status="failed", errors=res.errors, compile_log="\n".join(logs))
                return item
            return _finish(stem, tex, outdir, build_root, None, item, texinputs=texinputs)
        if ext in IMAGE_EXT or ext == ".pdf":
            work = os.path.join(build_root, "src-" + stem)
            os.makedirs(work, exist_ok=True)
            if ext == ".pdf":
                doc, flagged, notes = _pdf_document(ap, work)
                kind = "pdf"
            else:
                doc, flagged, notes = _ocr_document(ap)
                kind = "image"
            if not doc.blocks:
                return dict(base, kind=kind, status="missing",
                            reason=f"no text recognised in {ap}", notes=notes)
            tex = render_document(doc)
            return _finish(stem, tex, outdir, build_root, None,
                           dict(base, kind=kind, notes=notes, flagged=flagged))
        if ext in (".md", ".markdown", ".txt", ".csv"):
            with open(ap, encoding="utf-8", errors="replace") as f:
                src = f.read()
            if not src.strip():
                return dict(base, kind=ext[1:], status="missing", reason=f"empty file: {ap}")
            kind = {".md": "md", ".markdown": "md", ".csv": "csv"}.get(ext, "txt")
            if kind == "md":
                doc = parse_markdown(src)
            elif kind == "csv":
                doc = parse_csv(src)
            else:
                doc = parse_text(src)
            tex = render_document(doc)
            return _finish(stem, tex, outdir, build_root, src,
                           dict(base, kind=kind, warnings=doc.warnings))
        return dict(base, status="failed", reason=f"unsupported file type '{ext or '(none)'}'")
    except Exception as e:
        return dict(base, status="failed", reason=f"{type(e).__name__}: {e}",
                    compile_log=traceback.format_exc()[-4000:])


def _summarise(items: List[dict], outdir: str, t0: float) -> dict:
    statuses = [i.get("status") for i in items]
    produced = [i[k] for i in items if i.get("status") == "done" for k in ("tex", "pdf") if i.get(k)]
    if any(s == "failed" for s in statuses):
        status = "failed"
    elif any(s == "missing" for s in statuses) or not statuses:
        status = "missing"
    else:
        status = "done"
    reasons = [f"{i.get('source')}: {i.get('reason')}" for i in items if i.get("reason")]
    done = sum(1 for s in statuses if s == "done")
    flagged = sum(len(i.get("flagged", [])) for i in items)
    if reasons:
        text = "; ".join(reasons)
    else:
        text = f"{done}/{len(items)} compiled into {outdir}"
    if flagged:
        text += f"; {flagged} word(s) flagged to check"
    logs = []
    for i in items:
        if i.get("compile_log"):
            logs.append(f"===== {i.get('source')} [{i.get('status')}] =====\n" + i["compile_log"])
    return _result(status, text, produced, "\n".join(logs), items, t0)


def _result(status: str, text: str, produced: List[str], log: str, items: List[dict], t0: float) -> dict:
    return {"status": status, "text": text, "produced": produced, "compile_log": log,
            "items": items, "seconds": round(time.time() - t0, 2)}
