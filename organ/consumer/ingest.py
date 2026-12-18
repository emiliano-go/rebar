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

ingest_files(paths) builds the archive in the Rust organ (organ-rs/) and
returns a compat ctx: spans are (start, end, filename) triples over a virtual
document (each Rust section prefixed with its filename header, fetched on
slice via VirtualDoc), sections carry the section each span came from so an
answer can cite where in the document it read, and ranked_spans serves from
the Rust daemon scoped to this call's documents. The Python in-memory index
stack (lexical_index/tile_index monolith) was removed once the Rust organ
replaced it; format decoders above remain because they are the input side,
not retrieval. The model and every query stay format-blind.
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


def _as_latin1(raw: bytes) -> bytes:
    """The archive's one-byte-per-character form of a document's text.

    Everything the model reads is stored as latin-1 so that a byte offset is a
    character offset and a question stem matches the stored text byte for byte.
    Sources arrive as UTF-8 often enough that the conversion has to be a named
    step rather than an assumption: a note carrying an accent, read raw and
    decoded later as latin-1, prints two characters the note does not contain.
    A file that is not UTF-8 is already in some single-byte codec and is kept as
    it is. A character no single byte can carry becomes '?', which is loud,
    where printing the bytes would be wrong and quiet.
    """
    try:
        return raw.decode("utf-8").encode("latin-1", errors="replace")
    except UnicodeDecodeError:
        return raw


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
    if len(p.stdout) > _READ_CAP:
        raise RuntimeError("pdf text exceeds %d MB cap"
                           % (_READ_CAP // 1024 // 1024))
    # pdftotext emits UTF-8; the model decodes the archive as latin-1 (1 byte =
    # 1 char). Re-encode so accents round-trip and question stems match the
    # stored text byte-for-byte; chars outside latin-1 become '?' (rare in
    # western-language books, and loud when it happens).
    return _as_latin1(p.stdout)


def _strip_tags(xml: str) -> str:
    return html.unescape(re.sub(r"<[^>]*>", "", xml))


def _docx(zf: zipfile.ZipFile) -> bytes:
    with zf.open("word/document.xml") as fh:
        xml = _read_capped(fh).decode("utf-8", "ignore")
    xml = xml.replace("<w:tab/>", "<w:t>\t</w:t>").replace("<w:br/>", "<w:t>\n</w:t>")
    out = []
    for para in re.split(r"</w:p>", xml):
        runs = re.findall(r"<w:t[^>]*>(.*?)</w:t>", para, re.S)
        if runs:
            out.append(html.unescape("".join(runs)))
    return _as_latin1("\n".join(out).encode("utf-8"))


def _xlsx(zf: zipfile.ZipFile) -> bytes:
    # sharedStrings holds the cell values; geometry (which sheet cell holds which string)
    # is dropped - the archive gets the values, not the grid.
    out = []
    names = zf.namelist()
    if "xl/sharedStrings.xml" in names:
        with zf.open("xl/sharedStrings.xml") as fh:
            xml = _read_capped(fh).decode("utf-8", "ignore")
        out += [_strip_tags(si) for si in re.findall(r"<si>(.*?)</si>", xml, re.S)]
    total = len("\n".join(out).encode("utf-8", "ignore"))
    for name in sorted(n for n in names if n.startswith("xl/worksheets/sheet"))[:512]:
        with zf.open(name) as fh:
            xml = _read_capped(fh, max(1, _READ_CAP - total)).decode(
                "utf-8", "ignore")
        total += len(xml.encode("utf-8", "ignore"))
        out += [html.unescape(t)
                for t in re.findall(r"<is>.*?<t[^>]*>(.*?)</t>", xml, re.S)]
    return _as_latin1("\n".join(out).encode("utf-8"))


def _pptx(zf: zipfile.ZipFile) -> bytes:
    out = []
    total = 0
    for name in sorted(n for n in zf.namelist()
                       if re.match(r"ppt/slides/slide\d+\.xml$", n))[:512]:
        with zf.open(name) as fh:
            xml = _read_capped(fh, max(1, _READ_CAP - total)).decode(
                "utf-8", "ignore")
        total += len(xml.encode("utf-8", "ignore"))
        out.append(_strip_tags(xml))
    return _as_latin1("\n".join(out).encode("utf-8"))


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


_READ_CAP = 64 * 1024 * 1024


def _read_capped(f, cap=_READ_CAP):
    blob = f.read(cap + 1)
    if len(blob) > cap:
        label = ("%d MB" % (cap // 1024 // 1024) if cap >= 1024 * 1024
                 else "%d bytes" % cap)
        raise RuntimeError("decompressed content exceeds %s cap" % label)
    return blob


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
            return _as_latin1(_read_capped(f)), "text"
    with open(path, "rb") as f:
        return _as_latin1(_read_capped(f)), "text"


def ingest_files(paths, tile: int = 1024, method: str = "bm25", expand: bool = True,
                 strip=None):
    """-> (doc, L, ctx): an archive from mixed-format files, ready for
    consumer_extract.answer unchanged. The archive lives in the Rust
    organ (persistent, out-of-core); doc is a VirtualDoc over its
    sections (header + section bytes, fetched on slice), spans are
    (start, end, filename) triples over that virtual layout, sections
    carries the same spans with their section names for citation, and
    ctx["rust"] serves ranked_spans (scoped to this call's documents).
    L is None: the Python indexes are gone. strip(blob) -> blob, if
    given, runs per decoded file (boilerplate removal) before ingest.
    tile/method/expand are accepted for signature compatibility and
    ignored (the Rust index fixes its own tile size)."""
    import sys as _sys
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in _sys.path:
        _sys.path.insert(0, _here)
    from rust_organ import RustOrgan, VirtualDoc, slugify

    organ = RustOrgan.from_env()
    if organ is None:
        raise RuntimeError(
            "rust organ binary not found: build organ-rs "
            "(cargo build --release --manifest-path organ-rs/Cargo.toml) "
            "or set REBAR_ORGAN_RS_BIN")
    blobs = []
    kinds = {}
    filemap = {}
    order = {}
    page_idx = {}
    used_ids = {}
    for idx, pth in enumerate(paths):
        blob, kind = read_file(pth)
        if strip is not None:
            blob = strip(blob)
        name = os.path.basename(pth)
        base_id = slugify(os.path.splitext(name)[0])
        # distinct files can slug-collide (test.md vs test.csv): the
        # second becomes its own doc instead of a new version of the first
        if base_id in used_ids and used_ids[base_id] != pth:
            n = 2
            while "%s-%d" % (base_id, n) in used_ids:
                n += 1
            base_id = "%s-%d" % (base_id, n)
        used_ids[base_id] = pth
        if kind == "pdf" and blob.count(b"\f") >= 2:
            pages = [(i, pg) for i, pg in enumerate(blob.split(b"\f"), 1) if pg.strip()]
            if len(pages) > 1:
                for i, pg in pages:
                    doc_id = "%s-p%d" % (base_id, i)
                    pdata = ("# %s p%d\n" % (name, i)).encode("latin-1", "replace") + pg
                    blobs.append((doc_id, pdata))
                    kinds[doc_id] = kind
                    filemap[doc_id] = name
                    order.setdefault(doc_id, idx)
                    page_idx[doc_id] = i
                continue
        blobs.append((base_id, blob))
        kinds[base_id] = kind
        filemap[base_id] = name
        order.setdefault(base_id, idx)
        page_idx.setdefault(base_id, 0)
    organ.ingest_blobs(blobs)
    secs = [s for s in organ.sections() if s["doc_id"] in filemap]
    secs.sort(key=lambda s: (order.get(s["doc_id"], 1 << 30), page_idx.get(s["doc_id"], 0), s["start"]))
    chunks, spans, sections = [], [], []
    off = 0
    for s in secs:
        fname = filemap.get(s["doc_id"], s["doc_id"])
        kind = kinds.get(s["doc_id"], "text")
        header = ("### %s (%s)\n" % (fname, kind)).encode("latin-1", "replace")
        clen = len(header) + (s["end"] - s["start"])
        chunks.append((off, off + clen, header, s["doc_id"], s["version"], s["start"], s["end"]))
        spans.append((off, off + clen, fname))
        sections.append({"start": off, "end": off + clen,
                         "file": fname, "section": s["section"]})
        off += clen
    vdoc = VirtualDoc(organ, chunks)
    ctx = {"doc": vdoc, "tile": tile, "spans": spans,
           "sections": sections, "tiles": None,
           "rust": organ, "rust_filemap": filemap,
           "rust_doc_ids": sorted(filemap)}
    try:
        ctx["_stemvocab"] = organ.py_stems()
    except Exception:
        pass
    return vdoc, None, ctx


def section_at(ctx, at: int) -> str:
    """The section a byte offset falls in, or "" when the document declared none.

    Empty means the file had no heading and no page break, so the honest citation is
    the file alone. Returning a made up section here would put a title in an answer
    that nobody wrote.
    """
    for s in ctx.get("sections") or []:
        if s["start"] <= at < s["end"]:
            return s["section"]
    return ""
