"""File ingestion for the consumer controller: read_file(path) -> plain text bytes.

The byte-level model reads anything whose text is literal bytes (markdown, csv, json,
plain notes): those pass through unchanged. Formats that HIDE text behind a container
(pdf: usually zlib streams inside a binary object graph; docx/xlsx/pptx: zip-wrapped
xml; gz: gzip) are decoded HERE, once at ingest, by harness-side deterministic
decoders - never by model weights. That split is measured, not preference: the 20k QA
fine-tune proved 40M weights memorize instead of generalize (0/399 held-out), and the
learned-key/SVD items closed negative; exact symbol work belongs in deterministic code
(the copy-table principle). pdf -> pdftotext (system binary; fails loudly if absent).
docx/xlsx/pptx -> stdlib zipfile + xml text extraction. gz -> gunzip (text assumed).
Everything else passes through byte-identical.

ingest_files(paths) assembles an archive the controller consumes unchanged: each file
becomes one span labelled with its filename, so doc-branch questions ("find the
document...") answer with the filename. The model and every query stay format-blind.
"""
import gzip
import html
import os
import re
import subprocess
import zipfile


def _sniff(head: bytes) -> str:
    if head.startswith(b"%PDF-"):
        return "pdf"
    if head.startswith(b"PK\x03\x04"):
        return "zip-container"
    if head.startswith(b"\x1f\x8b"):
        return "gzip"
    return "text"


def _pdf(path: str) -> bytes:
    try:
        p = subprocess.run(["pdftotext", "-layout", "-q", path, "-"],
                           capture_output=True, timeout=300)
    except FileNotFoundError:
        raise RuntimeError(
            "pdf ingest needs the pdftotext binary (poppler-utils); the model must not "
            "learn to inflate zlib streams - see ingest.py docstring")
    if p.returncode != 0 or not p.stdout.strip():
        raise RuntimeError("pdftotext failed on %s: %s"
                           % (path, p.stderr[:200].decode("utf-8", "ignore")))
    # pdftotext emits UTF-8; the model decodes the archive as latin-1 (1 byte =
    # 1 char). Re-encode so accents round-trip and question stems match the
    # stored text byte-for-byte; chars outside latin-1 become '?' (rare in
    # western-language books, and loud when it happens).
    try:
        return p.stdout.decode("utf-8").encode("latin-1", errors="replace")
    except UnicodeDecodeError:
        return p.stdout
    return p.stdout


def _strip_tags(xml: str) -> str:
    return html.unescape(re.sub(r"<[^>]*>", "", xml))


def _docx(zf: zipfile.ZipFile) -> bytes:
    xml = zf.read("word/document.xml").decode("utf-8", "ignore")
    xml = xml.replace("<w:tab/>", "<w:t>\t</w:t>").replace("<w:br/>", "<w:t>\n</w:t>")
    out = []
    for para in re.split(r"</w:p>", xml):
        runs = re.findall(r"<w:t[^>]*>(.*?)</w:t>", para, re.S)
        if runs:
            out.append(html.unescape("".join(runs)))
    return "\n".join(out).encode("utf-8")


def _xlsx(zf: zipfile.ZipFile) -> bytes:
    # sharedStrings holds the cell values; geometry (which sheet cell holds which string)
    # is dropped - the archive gets the values, not the grid.
    out = []
    names = zf.namelist()
    if "xl/sharedStrings.xml" in names:
        xml = zf.read("xl/sharedStrings.xml").decode("utf-8", "ignore")
        out += [_strip_tags(si) for si in re.findall(r"<si>(.*?)</si>", xml, re.S)]
    for name in sorted(n for n in names if n.startswith("xl/worksheets/sheet")):
        xml = zf.read(name).decode("utf-8", "ignore")
        out += [html.unescape(t)
                for t in re.findall(r"<is>.*?<t[^>]*>(.*?)</t>", xml, re.S)]
    return "\n".join(out).encode("utf-8")


def _pptx(zf: zipfile.ZipFile) -> bytes:
    out = []
    for name in sorted(n for n in zf.namelist()
                       if re.match(r"ppt/slides/slide\d+\.xml$", n)):
        out.append(_strip_tags(zf.read(name).decode("utf-8", "ignore")))
    return "\n".join(out).encode("utf-8")


def _zip_container(path: str):
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        if "word/document.xml" in names:
            return _docx(zf), "docx"
        if any(n.startswith("xl/") for n in names):
            return _xlsx(zf), "xlsx"
        if any(re.match(r"ppt/slides/slide\d+\.xml$", n) for n in names):
            return _pptx(zf), "pptx"
    raise RuntimeError("zip container without word/, xl/ or ppt/ parts: %s" % path)


def read_file(path: str):
    """-> (text_bytes, kind); kind in pdf/docx/xlsx/pptx/gzip/text."""
    with open(path, "rb") as f:
        head = f.read(8)
    kind = _sniff(head)
    if kind == "pdf":
        return _pdf(path), "pdf"
    if kind == "zip-container":
        return _zip_container(path)
    if kind == "gzip":
        with gzip.open(path, "rb") as f:
            return f.read(), "text"
    with open(path, "rb") as f:
        return f.read(), "text"


def ingest_files(paths, tile: int = 1024, method: str = "bm25", expand: bool = True,
                 strip=None):
    """-> (doc, L, ctx): an archive from mixed-format files, ready for
    consumer_extract.answer unchanged. ctx carries (doc, tile, spans); each file is one
    span labelled by its filename, so doc-branch questions answer with the filename.
    strip(blob) -> blob, if given, runs per decoded file (boilerplate removal)."""
    from lexical_index import LexicalIndex
    parts, spans, off = [], [], 0
    for p in paths:
        blob, kind = read_file(p)
        if strip is not None:
            blob = strip(blob)
        chunk = ("### %s (%s)\n" % (os.path.basename(p), kind)).encode() + blob
        if not chunk.endswith(b"\n"):
            chunk += b"\n"
        # pad to whole tiles: ranked_spans maps tiles to spans, so a file smaller than one
        # tile would otherwise be invisible behind whichever span starts the shared tile
        # (measured: three small files in tile 0 made every doc-branch answer 'test.md').
        pad = (-len(chunk)) % tile
        if pad:
            chunk += b"\n" * pad
        parts.append(chunk)
        spans.append((off, off + len(chunk), os.path.basename(p)))
        off += len(chunk)
    doc = b"".join(parts)
    L = LexicalIndex(tile=tile, method=method, expand=expand).build(doc)
    return doc, L, {"doc": doc, "tile": tile, "spans": spans}
