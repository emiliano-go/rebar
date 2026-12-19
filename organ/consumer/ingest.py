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
import sqlite3
import subprocess
import tempfile
import threading
import urllib.parse
import zipfile


def _sniff(head: bytes) -> str:
    if head.startswith(b"%PDF-"):
        return "pdf"
    if head.startswith(b"PK\x03\x04"):
        return "zip-container"
    if head.startswith(b"\x1f\x8b"):
        return "gzip"
    if head.startswith(b"SQLite format 3\x00"):
        return "sqlite"
    if head.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"<?xml"):
        return "xml"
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
    # A byte-order mark is the one encoding claim a file makes about itself,
    # and it is the difference between reading a note and reading its NULs:
    # UTF-16 "code" is c\0o\0d\0e\0, so no word in it can be found and the
    # archive holds a document nobody can ask about. Decode what the mark
    # names, then take the ordinary UTF-8 path. Ordered longest-first: the
    # UTF-32 marks begin with the UTF-16 ones.
    for bom, codec in ((b"\xff\xfe\x00\x00", "utf-32-le"),
                       (b"\x00\x00\xfe\xff", "utf-32-be"),
                       (b"\xff\xfe", "utf-16-le"),
                       (b"\xfe\xff", "utf-16-be"),
                       (b"\xef\xbb\xbf", "utf-8-sig")):
        if raw.startswith(bom):
            try:
                raw = raw.decode(codec).encode("utf-8")
            except UnicodeDecodeError:
                pass        # a broken claim: keep the bytes, as before
            break
    try:
        return raw.decode("utf-8").encode("latin-1", errors="replace")
    except UnicodeDecodeError:
        return raw


_PDF_TIMEOUT = 300


def _pdf(path: str) -> bytes:
    """pdftotext's text, capped while it is produced, not after.

    A PDF is a compressed object graph: a 1 MB file can make pdftotext emit
    hundreds of MB. Reading it with capture_output() buffered all of that in
    this process before the cap could refuse it (measured: 1.1 MB in, 264 MB
    peak RSS, 23 s), and a few concurrent uploads would take the worker down.
    The child's stdout is drained in one reader thread that stops at
    _READ_CAP and kills the child; stderr goes to a temporary file so a
    hostile document cannot fill that pipe and deadlock the wait either.
    """
    err = tempfile.TemporaryFile()
    try:
        try:
            p = subprocess.Popen(["pdftotext", "-layout", "-q", path, "-"],
                                 stdout=subprocess.PIPE, stderr=err)
        except FileNotFoundError:
            raise RuntimeError(
                "pdf ingest needs the pdftotext binary (poppler-utils); the model must not "
                "learn to inflate zlib streams - see ingest.py docstring")
        chunks, total = [], 0
        overflow = []

        def _drain():
            nonlocal total
            while True:
                chunk = p.stdout.read(64 * 1024)
                if not chunk:
                    return
                total += len(chunk)
                if total > _READ_CAP:
                    overflow.append(total)
                    p.kill()
                    return
                chunks.append(chunk)

        reader = threading.Thread(target=_drain, daemon=True)
        reader.start()
        try:
            p.wait(timeout=_PDF_TIMEOUT)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            raise RuntimeError("pdftotext timed out on %s after %ds"
                               % (path, _PDF_TIMEOUT))
        reader.join(timeout=10)
        err.seek(0)
        detail = err.read(200).decode("utf-8", "ignore")
        if overflow:
            label = ("%d MB" % (_READ_CAP // 1024 // 1024)
                     if _READ_CAP >= 1024 * 1024
                     else "%d bytes" % _READ_CAP)
            raise RuntimeError("pdf text exceeds %s cap" % label)
        out = b"".join(chunks)
        if p.returncode != 0 or not out.strip():
            raise RuntimeError("pdftotext failed on %s: %s" % (path, detail))
        # pdftotext emits UTF-8; the model decodes the archive as latin-1 (1
        # byte = 1 char). Re-encode so accents round-trip and question stems
        # match the stored text byte-for-byte; chars outside latin-1 become
        # '?' (rare in western-language books, and loud when it happens).
        return _as_latin1(out)
    finally:
        err.close()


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


def _odf(zf: zipfile.ZipFile) -> bytes:
    """ODT/ODS/ODP: the visible text lives in content.xml (zip-wrapped XML)."""
    with zf.open("content.xml") as fh:
        xml = _read_capped(fh).decode("utf-8", "ignore")
    # paragraph/heading/row ends are line breaks before tags are stripped,
    # so a paragraph does not run into the next one
    xml = re.sub(r"</text:(?:p|h|list-item)>|</table:table-row>", "\n", xml)
    return _as_latin1(_strip_tags(xml).encode("utf-8"))


def _epub(zf: zipfile.ZipFile) -> bytes:
    """EPUB: zip-wrapped XHTML chapters; META-INF and the OPF are packaging."""
    out, total = [], 0
    names = sorted(n for n in zf.namelist()
                   if re.search(r"\.x?html?$", n, re.I) and not n.startswith("META-INF/"))
    for name in names[:512]:
        with zf.open(name) as fh:
            xml = _read_capped(fh, max(1, _READ_CAP - total)).decode("utf-8", "ignore")
        total += len(xml.encode("utf-8", "ignore"))
        out.append(_strip_tags(xml))
    return _as_latin1("\n".join(out).encode("utf-8"))


_ET_MAX_BYTES = 8 * 1024 * 1024
_ET_MAX_DEPTH = 256


def _xml_too_deep(raw: bytes, limit: int = _ET_MAX_DEPTH) -> bool:
    """True when the markup nests deeper than `limit` (or cannot be scanned).

    ElementTree materialises one Python object per element, so a 7 MB
    document of 1M nested tags costs ~350 MB of RSS - 50x the upload - even
    though its text is one character. Depth is cheap to measure linearly
    before the tree exists, and a document this deep is never ordinary data,
    so it takes the linear tag strip instead. Anything the scan cannot trust
    (an unterminated tag, comment or declaration) is reported as too deep:
    the strip is the safe path, and a malformed document is refused by
    ElementTree anyway.
    """
    i, n, depth = 0, len(raw), 0
    while True:
        i = raw.find(b"<", i)
        if i < 0:
            return False
        if raw.startswith(b"<!--", i):
            end, i = raw.find(b"-->", i + 4), None
        elif raw.startswith(b"<![CDATA[", i):
            end, i = raw.find(b"]]>", i + 9), None
        elif raw.startswith(b"<?", i):
            end, i = raw.find(b"?>", i + 2), None
        elif raw.startswith(b"<!", i):
            # declaration or DOCTYPE: its internal subset may hold '>' inside
            # quotes or brackets, so skip to the matching '>' outside both
            k, quote, bracket = i + 2, None, 0
            while k < n:
                c = raw[k:k + 1]
                if quote:
                    if c == quote:
                        quote = None
                elif c in (b'"', b"'"):
                    quote = c
                elif c == b"[":
                    bracket += 1
                elif c == b"]":
                    bracket = max(0, bracket - 1)
                elif c == b">" and bracket == 0:
                    break
                k += 1
            end, i = (k if k < n else -1), None
        elif raw.startswith(b"</", i):
            depth = max(0, depth - 1)
            end, i = raw.find(b">", i + 2), None
        else:
            k, quote = i + 1, None
            while k < n:
                c = raw[k:k + 1]
                if quote:
                    if c == quote:
                        quote = None
                elif c in (b'"', b"'"):
                    quote = c
                elif c == b">":
                    break
                k += 1
            if k >= n:
                return True
            if raw[k - 1:k] != b"/":
                depth += 1
                if depth > limit:
                    return True
            end, i = k, None
        if end < 0:
            return True
        i = end + 1


def _xml_text(raw: bytes) -> bytes:
    """Generic XML: keep the text, drop tags/attributes, one line per element text.

    Malformed XML is not refused at ingest (unlike the business-record reader,
    which validates): a document archive should still retrieve what a broken
    feed actually says. ElementTree is used when it parses, a tag strip otherwise.
    """
    try:
        # ElementTree materializes the whole tree; for a large feed the linear
        # tag strip is the safer read (same cap, bounded memory).
        if len(raw) > _ET_MAX_BYTES:
            raise ValueError("large xml: use the linear strip")
        if _xml_too_deep(raw):
            raise ValueError("deeply nested xml: use the linear strip")
        import xml.etree.ElementTree as ET
        root = ET.fromstring(raw)
        parts = [t for t in root.itertext() if t and t.strip()]
        text = "\n".join(parts)
    except Exception:
        text = _strip_tags(raw.decode("utf-8", "ignore"))
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return _as_latin1(text.encode("utf-8"))


def _sqlite_text(path: str) -> bytes:
    """SQLite database as readable rows: `### table <name>` then tab-joined rows.

    Read-only connection (mode=ro), table names quoted, row values rendered by
    SQLite itself. Bounded by the same _READ_CAP as every other decoder, so a
    huge database is refused loudly instead of filling memory.
    """
    uri = "file:%s?mode=ro" % urllib.parse.quote(os.path.abspath(path), safe="/")
    con = sqlite3.connect(uri, uri=True)
    try:
        con.text_factory = lambda b: b.decode("utf-8", "replace")
        cur = con.cursor()
        names = [r[0] for r in cur.execute(
            "select name from sqlite_master where type='table' order by name")]
        out, total = [], 0
        for name in names[:256]:
            out.append("### table %s" % name)
            quoted = '"%s"' % name.replace('"', '""')
            for row in cur.execute("select * from %s limit 10000" % quoted):
                line = "\t".join("" if v is None else str(v) for v in row)
                total += len(line) + 1
                if total > _READ_CAP:
                    raise RuntimeError("sqlite text exceeds %d MB cap"
                                       % (_READ_CAP // 1024 // 1024))
                out.append(line)
        return _as_latin1("\n".join(out).encode("utf-8"))
    finally:
        con.close()


def _zip_container(path: str):
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        if "word/document.xml" in names:
            return _docx(zf), "docx"
        if any(n.startswith("xl/") for n in names):
            return _xlsx(zf), "xlsx"
        if any(re.match(r"ppt/slides/slide\d+\.xml$", n) for n in names):
            return _pptx(zf), "pptx"
        if "content.xml" in names:
            return _odf(zf), "odt"
        if "META-INF/container.xml" in names:
            return _epub(zf), "epub"
    raise RuntimeError("zip container without word/, xl/, ppt/, content.xml "
                       "or META-INF/container.xml parts: %s" % path)


_READ_CAP = 64 * 1024 * 1024


def _read_capped(f, cap=_READ_CAP):
    blob = f.read(cap + 1)
    if len(blob) > cap:
        label = ("%d MB" % (cap // 1024 // 1024) if cap >= 1024 * 1024
                 else "%d bytes" % cap)
        raise RuntimeError("decompressed content exceeds %s cap" % label)
    return blob


def read_file(path: str):
    """-> (text_bytes, kind); kind in pdf/docx/xlsx/pptx/odt/epub/sqlite/xml/gzip/text."""
    with open(path, "rb") as f:
        head = f.read(16)
    kind = _sniff(head)
    if kind == "pdf":
        return _pdf(path), "pdf"
    if kind == "zip-container":
        return _zip_container(path)
    if kind == "sqlite":
        return _sqlite_text(path), "sqlite"
    if kind == "gzip":
        with gzip.open(path, "rb") as f:
            return _as_latin1(_read_capped(f)), "text"
    with open(path, "rb") as f:
        raw = _read_capped(f)
    if kind == "xml":
        return _xml_text(raw), "xml"
    return _as_latin1(raw), "text"


_ROLE_NAMES = {"user": "User", "assistant": "Assistant", "system": "System",
               "tool": "Tool"}


def session_markdown(session_id: str, date: str, turns, *,
                     title: str = "Session") -> bytes:
    """One chat session as archive markdown: a turn per heading section.

    A conversation is a sequence of turns, and a turn is the unit a person
    asks about ("what did I say about the car?"). Ingesting a whole session
    as one blob makes the organ's section index session-level: a retrieved
    span is twenty turns long, the relevant sentence drowns in BM25's
    term-frequency average, and the evidence fetch returns the session
    header rather than the line that answers.

    Every turn therefore gets its own heading, and the heading carries the
    metadata the question can name: the speaker (``User``/``Assistant``,
    so a first-person question can be scoped to the user's own turns and a
    "what did you tell me" question to the assistant's), the turn date (the
    organ's date channel and date-aware ordering read dates out of the
    text), and the session id (the field channel). The heading chain keeps
    the session title above every turn, so a section's own header says
    which conversation it belongs to.

    This is a general transcript shape - no benchmark vocabulary, no
    answer knowledge - and any caller with (role, content) turns can use
    it. Returns latin-1-encodable UTF-8 bytes, the archive's convention.
    """
    lines = ["# %s %s - %s" % (title, session_id, date), ""]
    for n, turn in enumerate(turns):
        role = _ROLE_NAMES.get(str(turn.get("role", "")).lower(),
                              str(turn.get("role", "")).capitalize() or "Turn")
        content = str(turn.get("content", "")).strip()
        if not content:
            continue
        # the time of day is in the session date; repeating the full stamp
        # on every turn would add twenty copies of the same date to the
        # date channel and turn "the first session" into a tie.
        lines.append("## %02d %s (%s)" % (n, role, date))
        lines.append("")
        lines.append(content)
        lines.append("")
    text = "\n".join(lines)
    try:
        return text.encode("utf-8").decode("utf-8").encode("latin-1", "replace")
    except Exception:
        return text.encode("latin-1", "replace")


def _archive_ctx(organ, filemap, kinds, order, page_idx, dialogue_by_doc=None,
                 used_ids=None, tile=1024, doc_dates=None):
    """The consumer's view over every document in ``filemap``.

    Split out of ingest_files so a second ingest into the same archive can
    rebuild the view over the UNION of documents instead of only the batch
    just read: the archive is persistent, and a view that forgets earlier
    documents makes them unsearchable even though they are still on disk.
    """
    import sys as _sys
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in _sys.path:
        _sys.path.insert(0, _here)
    from rust_organ import VirtualDoc

    secs = [s for s in organ.sections() if s["doc_id"] in filemap]
    secs.sort(key=lambda s: (order.get(s["doc_id"], 1 << 30),
                             page_idx.get(s["doc_id"], 0), s["start"]))
    chunks, spans, sections = [], [], []
    headers = {}
    off = 0
    for s in secs:
        fname = filemap.get(s["doc_id"], s["doc_id"])
        kind = kinds.get(s["doc_id"], "text")
        header = ("### %s (%s)\n" % (fname, kind)).encode("latin-1", "replace")
        headers.setdefault(s["doc_id"], header.decode("latin-1"))
        clen = len(header) + (s["end"] - s["start"])
        chunks.append((off, off + clen, header, s["doc_id"], s["version"],
                       s["start"], s["end"]))
        spans.append((off, off + clen, fname))
        sections.append({"start": off, "end": off + clen,
                         "file": fname, "section": s["section"]})
        off += clen
    vdoc = VirtualDoc(organ, chunks)
    ctx = {"doc": vdoc, "tile": tile, "spans": spans,
           "sections": sections, "tiles": None,
           "rust": organ, "rust_filemap": filemap,
           "rust_headers": headers,
           "rust_doc_ids": sorted(filemap),
           "rust_kinds": kinds, "rust_order": order,
           "rust_page_idx": page_idx, "rust_used_ids": used_ids or {},
           "rust_doc_dates": dict(doc_dates or {}),
           "dialogue_by_doc": dict(dialogue_by_doc or {})}
    ctx["dialogue_turns"] = sum(ctx["dialogue_by_doc"].values())
    ctx["_stemvocab"] = organ.py_stems()
    return vdoc, ctx


def ingest_files(paths, tile: int = 1024, method: str = "bm25", expand: bool = True,
                 strip=None, base_ctx=None):
    """-> (doc, L, ctx): an archive from mixed-format files, ready for
    consumer_extract.answer unchanged. The archive lives in the Rust
    organ (persistent, out-of-core); doc is a VirtualDoc over its
    sections (header + section bytes, fetched on slice), spans are
    (start, end, filename) triples over that virtual layout, sections
    carries the same spans with their section names for citation, and
    ctx["rust"] serves ranked_spans (scoped to this call's documents).
    L is None: the Python indexes are gone. strip(blob) -> blob, if
    given, runs per decoded file (boilerplate removal) before ingest.

    ``base_ctx`` is a context returned by an earlier ingest into the SAME
    archive: the new files are added to it and the returned view covers
    every document of both calls. That is what makes sequential ingests
    (read folder A, then folder B) behave like one ingest of A and B - the
    organ archive is persistent, so a later call must not make the earlier
    documents unsearchable. A base_ctx whose organ points at a different
    archive is ignored and the call starts a fresh view.
    tile/method/expand are accepted for signature compatibility and
    ignored (the Rust index fixes its own tile size)."""
    import sys as _sys
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in _sys.path:
        _sys.path.insert(0, _here)
    from rust_organ import RustOrgan, slugify, default_archive

    base = base_ctx if isinstance(base_ctx, dict) else {}
    organ = base.get("rust")
    if organ is not None:
        try:
            same = os.path.abspath(organ.archive) == os.path.abspath(default_archive())
        except Exception:
            same = False
        if not same:
            # a different workspace archive: the old view is not this one
            organ = None
            base = {}
    if organ is None:
        organ = RustOrgan.from_env()
    if organ is None:
        raise RuntimeError(
            "rust organ binary not found: build organ-rs "
            "(cargo build --release --manifest-path organ-rs/Cargo.toml) "
            "or set REBAR_ORGAN_RS_BIN")
    blobs = []
    kinds = dict(base.get("rust_kinds") or {})
    filemap = dict(base.get("rust_filemap") or {})
    order = dict(base.get("rust_order") or {})
    page_idx = dict(base.get("rust_page_idx") or {})
    dialogue = dict(base.get("dialogue_by_doc") or {})
    used_ids = dict(base.get("rust_used_ids") or {})
    doc_dates = dict(base.get("rust_doc_dates") or {})
    base_order = max(order.values(), default=-1) + 1
    for idx, pth in enumerate(paths, start=base_order):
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
        # A retrieved excerpt is a window of a document, not its heading:
        # the session date written on line one is often outside the window.
        # Keep it per document here, where the whole blob is in hand, so the
        # span can carry it back to the answer path.
        _first = blob.split(b"\n", 1)[0].decode("latin-1", "ignore")
        _dm = re.search(r"-\s*(\d{4}/\d{2}/\d{2}[^-]*)$", _first)
        if _dm:
            doc_dates[base_id] = _dm.group(1).strip()
        order.setdefault(base_id, idx)
        page_idx.setdefault(base_id, 0)
    # genre signal: a transcript-shaped archive (chat logs, support threads,
    # interview notes) is answered by a different path than prose - the
    # evidence is a speaker's turn, not a section about a topic. Count the
    # explicit turn markers once, here, where the bytes are already read.
    for _doc_id, _blob in blobs:
        _text = _blob.decode("latin-1", "ignore")
        dialogue[_doc_id] = len(re.findall(
            r"(?m)^(?:##\s+\d+\s+)?(?:User|Assistant|System|Human|AI)\s*[:(]",
            _text))
    organ.ingest_blobs(blobs)
    vdoc, ctx = _archive_ctx(organ, filemap, kinds, order, page_idx, dialogue,
                             used_ids, tile, doc_dates)
    # The structured memory sidecar: the same documents read once into typed
    # statements (events, state changes, counts, preferences, dated mentions),
    # kept PER DOCUMENT. A second ingest into the same archive merges the
    # previous sidecar and only replaces the documents it re-read, which is
    # the same rule the document view follows - the archive is persistent, so
    # rebuilding from scratch would forget the earlier sessions while they are
    # still on disk. It rides on ctx["ledger"]; a consumer that never asks a
    # memory question pays only the extraction, and the text view above is
    # unchanged.
    try:
        from .ledger import LedgerIndex
    except ImportError:  # loaded flat (script/test path inserts)
        from ledger import LedgerIndex
    ledger = LedgerIndex.from_dict(base.get("ledger"))
    ledger.add_documents([(doc_id, blob.decode("latin-1", "ignore"))
                          for doc_id, blob in blobs])
    ctx["ledger"] = ledger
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
