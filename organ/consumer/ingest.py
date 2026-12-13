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
becomes one or more spans, every span labelled with its filename (so doc-branch
questions, "find the document...", answer with the filename) and carrying the section
it came from (so an answer can say where in the document it read). A file with no
headings and no page breaks is one span whose section is empty, because a split nobody
wrote is invented structure, and an invented citation is a lie with a page number.
The model and every query stay format-blind.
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
    xml = zf.read("word/document.xml").decode("utf-8", "ignore")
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
        xml = zf.read("xl/sharedStrings.xml").decode("utf-8", "ignore")
        out += [_strip_tags(si) for si in re.findall(r"<si>(.*?)</si>", xml, re.S)]
    for name in sorted(n for n in names if n.startswith("xl/worksheets/sheet")):
        xml = zf.read(name).decode("utf-8", "ignore")
        out += [html.unescape(t)
                for t in re.findall(r"<is>.*?<t[^>]*>(.*?)</t>", xml, re.S)]
    return _as_latin1("\n".join(out).encode("utf-8"))


def _pptx(zf: zipfile.ZipFile) -> bytes:
    out = []
    for name in sorted(n for n in zf.namelist()
                       if re.match(r"ppt/slides/slide\d+\.xml$", n)):
        out.append(_strip_tags(zf.read(name).decode("utf-8", "ignore")))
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
        raise RuntimeError("decompressed content exceeds %d MB cap"
                           % (cap // 1024 // 1024))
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


_HEAD = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$", re.M)


def _units(blob: bytes, name: str):
    """-> [(section, chunk)]: where the document itself says it splits.

    A file used to become one span named after itself, so a question answered from
    page 40 of a book cited the whole book. Two structures arrive here as bytes:
    markdown headings say how the author organised the text, and pdftotext puts a
    form feed between pages. Both are honoured, because both are things the author
    or the extractor actually did. Anything else stays one span with an empty
    section: a split nobody wrote is invented structure, and an invented structure
    turns a citation into a claim about a document that the document cannot support.

    Section paths are full chains ("Personal notes > Dentist"), so a heading whose
    parent matters keeps its parent. Text before the first heading keeps the empty
    section, which reads as "the top of the file" rather than as a title nobody gave.
    """
    if blob.count(b"\f") >= 2:
        pages = [(i, page) for i, page in enumerate(blob.split(b"\f"), 1)
                 if page.strip()]
        if len(pages) > 1:
            return [("%s p%d" % (name, i), page) for i, page in pages]
    # latin-1 keeps one byte per char, so the heading offsets are byte offsets and
    # the slices below stay exact (the same convention the docstring relies on)
    text = blob.decode("latin-1")
    hits = list(_HEAD.finditer(text))
    if len(hits) >= 2:
        out = []
        if text[:hits[0].start()].strip():
            out.append(("", blob[:hits[0].start()]))
        stack = []
        for i, hit in enumerate(hits):
            level = len(hit.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, hit.group(2).strip()))
            end = hits[i + 1].start() if i + 1 < len(hits) else len(blob)
            out.append((" > ".join(title for _, title in stack),
                        blob[hit.start():end]))
        if len(out) > 1:
            return out
    return [("", blob)]


def ingest_files(paths, tile: int = 1024, method: str = "bm25", expand: bool = True,
                 strip=None):
    """-> (doc, L, ctx): an archive from mixed-format files, ready for
    consumer_extract.answer unchanged. ctx carries (doc, tile, spans, sections):
    spans are the (start, end, filename) triples the controller already reads, and
    sections is the same list with the section each span came from, so an answer
    can cite where inside a file it read. strip(blob) -> blob, if given, runs per
    decoded file (boilerplate removal)."""
    from lexical_index import LexicalIndex
    parts, spans, sections, off = [], [], [], 0
    for p in paths:
        blob, kind = read_file(p)
        if strip is not None:
            blob = strip(blob)
        name = os.path.basename(p)
        for section, unit in _units(blob, name):
            # The unit is latin-1 (one byte per character, so byte offsets are
            # character offsets), and this header line is stored inside that
            # same document. Encoded as UTF-8 it put three bytes where the
            # document held one character: the ellipsis in a book's filename
            # came back as "â¦" under a citation saying the book said it, which
            # is a character that appears on no page. A name the codec cannot
            # carry is marked '?' by the same rule as the rest of the text.
            chunk = ("### %s (%s)\n" % (name, kind)).encode(
                "latin-1", "replace") + unit
            if not chunk.endswith(b"\n"):
                chunk += b"\n"
            # pad to whole tiles: ranked_spans maps tiles to spans, so a span smaller
            # than one tile would otherwise be invisible behind whichever span starts
            # the shared tile (measured: three small files in tile 0 made every
            # doc-branch answer 'test.md'). Padding per section, not per file, is what
            # keeps a two line section from being swallowed by the one above it.
            pad = (-len(chunk)) % tile
            if pad:
                chunk += b"\n" * pad
            parts.append(chunk)
            spans.append((off, off + len(chunk), name))
            sections.append({"start": off, "end": off + len(chunk),
                             "file": name, "section": section})
            off += len(chunk)
    doc = b"".join(parts)
    L = LexicalIndex(tile=tile, method=method, expand=expand).build(doc)
    try:
        from tile_index import TileIndex
        tiles_idx = TileIndex(tile=tile).build(doc)
    except Exception:
        tiles_idx = None
    ctx = {"doc": doc, "tile": tile, "spans": spans,
           "sections": sections, "tiles": tiles_idx}
    # Rust organ mirror (opt-in): when REBAR_ORGAN_RS is set, also ingest
    # the plain-text inputs into the persistent Rust archive and attach
    # it as ctx["rust"]; ranked_spans serves from Rust with Python
    # fallback. The Python ctx above is unchanged either way.
    try:
        import sys as _sys
        _here = os.path.dirname(os.path.abspath(__file__))
        if _here not in _sys.path:
            _sys.path.insert(0, _here)
        from rust_organ import attach_to_ctx
        attach_to_ctx(ctx, paths, strip=strip)
    except Exception:
        pass
    return doc, L, ctx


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
