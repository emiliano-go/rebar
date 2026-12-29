"""File ingestion for the consumer controller: read_file(path) -> plain text bytes.

The consumer reads anything whose text is literal bytes (markdown, csv, json,
plain notes): those pass through unchanged. Formats that HIDE text behind a container
(pdf: usually zlib streams inside a binary object graph; docx/xlsx/pptx: zip-wrapped
xml; html: markup around visible text; gz: gzip) are decoded HERE, once at ingest, by
harness-side deterministic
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
from core_py.loud import fell_back as _fell_back
import gzip
import html
import os
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import unicodedata
import urllib.parse
import zipfile
import zlib
from html.parser import HTMLParser


def _sniff(head: bytes, path: str = "") -> str:
    """Classify by content, with the filename only breaking genuine ties.

    The PDF header may sit after a short preamble (a mailer's saved-forward
    junk, a BOM, whitespace): the spec lets readers scan the first 1024 bytes
    for it. Accepting it only when the prefix is packaging or the name says
    .pdf keeps a prose file that merely mentions %PDF- out of pdftotext.
    """
    if head.startswith(b"PK\x03\x04") or head.startswith(b"PK\x05\x06") \
            or head.startswith(b"PK\x07\x08"):
        return "zip-container"
    at = head.find(b"%PDF-")
    if at >= 0 and re.match(rb"%PDF-\d\.\d", head[at:at + 8]):
        ext = os.path.splitext(path)[1].lower() if path else ""
        # a preamble is packaging only when the bytes after the header read
        # like a PDF body too - a note quoting the header does not
        body = re.search(rb"\bobj\b|\bxref\b|%%EOF|startxref", head[at:])
        if at == 0 or ext == ".pdf" or body \
                or head[:at].strip(b"\xef\xbb\xbf \t\r\n") == b"":
            return "pdf"
    if head.startswith(b"\x1f\x8b"):
        return "gzip"
    if head.startswith(b"SQLite format 3\x00"):
        return "sqlite"
    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        # OLE compound file: legacy .doc/.xls or a password-protected Office
        # document. Its text is not in the file as text, and archiving the
        # bytes as prose would put binary garbage in the document.
        return "ole"
    text = head.lstrip(b"\xef\xbb\xbf \t\r\n")
    ext = os.path.splitext(path)[1].lower() if path else ""
    if ext in (".html", ".htm", ".xhtml") or (
            text[:15].lower().startswith(b"<!doctype html")
            or text[:5].lower() == b"<html"):
        return "html"
    if text.startswith(b"<?xml") or (
            text.startswith(b"<")
            and ext in (".xml", ".xsl", ".xslt", ".svg", ".rss", ".atom",
                        ".xhtml")):
        return "xml"
    return "text"


_as_latin1_CACHE = {}


def _format_chars():
    """The set of Unicode format (Cf) characters, computed once.

    ``unicodedata.category(c) == "Cf"`` is a per-character C call and the
    hot path of ``_as_latin1`` (a document is scanned character by character).
    The format characters are a small, fixed set, so build a frozenset once
    and test membership instead - the same characters are dropped, but the
    scan becomes a set lookup. Cached on the module so a second ingest of the
    same document pays nothing.
    """
    cf = _as_latin1_CACHE.get("cf")
    if cf is not None:
        return cf
    cf = frozenset(c for c in range(sys.maxunicode + 1)
                   if unicodedata.category(chr(c)) == "Cf")
    _as_latin1_CACHE["cf"] = cf
    return cf


_CF_RE_CACHE = {}


def _strip_format(text):
    """Drop invisible format characters, allocation-free unless one is present."""
    rx = _CF_RE_CACHE.get("rx")
    if rx is None:
        # one C-level character class over the fixed Cf set, instead of a
        # Python-level scan of every character of every document
        rx = re.compile("[%s]" % "".join(
            "\\U%08x" % c for c in sorted(_format_chars())))
        _CF_RE_CACHE["rx"] = rx
    if rx.search(text) is None:
        return text
    return rx.sub("", text)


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
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw
    # Invisible format characters (zero-width space/joiner, bidi marks,
    # variation selectors) are not visible text; left alone they become a
    # visible '?' in the middle of a word. Everything else outside latin-1
    # still becomes '?' below: one byte per character is the archive contract.
    # The scan is a set lookup (the Cf characters are computed once) and the
    # rebuild runs only when one is present: joining every document would
    # double peak memory for nothing.
    return normalize_text(text).encode("latin-1")


_PUNCT_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-",
    "\u2026": "...", "\u00a0": " ", "\u2007": " ", "\u202f": " ",
    "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "",
})


def normalize_text(text: str) -> str:
    """One archive form for archive and concept text: common typography to ASCII,
    format characters removed, remaining characters safely inside latin-1."""
    text = _strip_format(text).translate(_PUNCT_MAP)
    return text.encode("latin-1", errors="replace").decode("latin-1")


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
        if not out.strip():
            if p.returncode == 0:
                raise RuntimeError(
                    "no extractable text in %s: the PDF is probably scanned "
                    "(image-only) or has no text layer" % path)
            raise RuntimeError("pdftotext could not read %s (exit %d): %s"
                               % (path, p.returncode,
                                  detail.strip() or "no detail"))
        # pdftotext emits UTF-8; the model decodes the archive as latin-1 (1
        # byte = 1 char). Re-encode so accents round-trip and question stems
        # match the stored text byte-for-byte; chars outside latin-1 become
        # '?' (rare in western-language books, and loud when it happens).
        return _as_latin1(out)
    finally:
        err.close()


_MARKUP_RE = re.compile(
    r"<!--.*?-->|<!\[CDATA\[(.*?)\]\]>|<\?.*?\?>|<!DOCTYPE[^>]*>"
    r"|</?[A-Za-z](?:[^<>\"']|\"[^\"]*\"|'[^']*')*>", re.S)


def _strip_tags(xml: str) -> str:
    """Drop markup, keep text.

    A tag starts with a letter (or /letter) after '<' and its attributes may
    contain '>' inside quotes. A bare comparison in prose - "5 < 7 and 8 > 3"
    - is not markup and used to be deleted up to the next '>', losing the
    words between; CDATA bodies are text and are kept rather than dropped
    with their delimiters.
    """
    def _keep(m):
        return m.group(1) or ""
    return html.unescape(_MARKUP_RE.sub(_keep, xml))


_HTML_BLOCK_TAGS = frozenset(
    "address article aside blockquote br dd div dl dt fieldset figcaption "
    "figure footer form h1 h2 h3 h4 h5 h6 header hr li main nav ol p pre "
    "section table tbody td tfoot th thead tr ul".split())
_HTML_SKIP_TAGS = frozenset({"script", "style", "noscript", "template"})


class _HtmlText(HTMLParser):
    """Visible text of an HTML page, a line per block element.

    A parser rather than a tag regex because a page is not well-formed XML:
    a script body is skipped by element, so a '</script>' inside a JS string
    cannot end it early, and an unclosed tag cannot swallow the rest of the
    page. Bounded by construction: the input is already capped by
    _read_capped and only text nodes are retained.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in _HTML_SKIP_TAGS:
            self._skip += 1
        elif tag in _HTML_BLOCK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag in _HTML_BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _HTML_SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
        elif tag in _HTML_BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def _html_text(raw: bytes) -> bytes:
    """HTML -> readable text: markup dropped, entities decoded, scripts out.

    The charset is whatever the document claims in its first 4 KB, falling
    back to UTF-8; a wrong claim becomes replacement characters instead of
    failing the whole file. No network is touched: linked resources are
    never fetched, so a page is read as the bytes that arrived.
    """
    head = raw[:4096].decode("ascii", "ignore")
    m = re.search(r"<meta[^>]+charset\s*=\s*[\"']?\s*([\w.:-]+)", head, re.I)
    codec = m.group(1) if m else "utf-8"
    try:
        text = raw.decode(codec, "replace")
    except LookupError:
        text = raw.decode("utf-8", "replace")
    parser = _HtmlText()
    try:
        parser.feed(text)
        parser.close()
    except Exception:
        # html.parser is lenient by design; if a pathological document still
        # trips it, keep the text collected so far instead of failing ingest.
        _fell_back()
        pass
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return _as_latin1(text.strip().encode("utf-8"))


_W_RUN_RE = re.compile(r"<w:t(?:\s[^>]*)?>(.*?)</w:t>|<w:(tab|br|cr)\s*/>", re.S)
_W_TEXT_RE = re.compile(r"<w:t(?:\s[^>]*)?>(.*?)</w:t>", re.S)
_W_DRAWING_RE = re.compile(r"<wp:docPr\b([^>]*?)/>", re.S)
_W_DESCR_RE = re.compile(r"\bdescr=\"([^\"]*)\"")


def _docx(zf: zipfile.ZipFile) -> bytes:
    with zf.open("word/document.xml") as fh:
        xml = _read_capped(fh).decode("utf-8", "ignore")
    # image alt text is content: a reader who cannot see the picture still
    # gets the description the author wrote for it.
    def _alt(m):
        d = _W_DESCR_RE.search(m.group(1))
        if not d or not d.group(1).strip():
            return ""
        return "<w:t>[image: %s]</w:t>" % html.escape(d.group(1))
    xml = _W_DRAWING_RE.sub(_alt, xml)
    out = []
    for para in re.split(r"</w:p>", xml):
        buf = []
        for m in _W_RUN_RE.finditer(para):
            if m.group(2):                      # a self-closing tab/br/cr
                buf.append("\t" if m.group(2) == "tab" else "\n")
            else:
                buf.append(html.unescape(m.group(1)))
        line = "".join(buf)
        if line.strip():
            out.append(line)
    # footnotes/endnotes are document text too; headers and footers are page
    # furniture and stay out.
    for part, label in (("word/footnotes.xml", "footnotes"),
                        ("word/endnotes.xml", "endnotes")):
        if part not in zf.namelist():
            continue
        with zf.open(part) as fh:
            fx = _read_capped(fh).decode("utf-8", "ignore")
        notes = [html.unescape(m.group(1)) for m in _W_TEXT_RE.finditer(fx)
                 if m.group(1).strip()]
        if notes:
            out.append("### %s" % label)
            out.extend(notes)
    return _as_latin1("\n".join(out).encode("utf-8"))


def _natural_key(name: str):
    """Sort ch2 before ch10: filenames are numbered, lexicographic is wrong."""
    # (0, text) vs (1, number): a tuple never compares an int with a str, so
    # "1-intro" and "appendix" sort instead of raising TypeError
    return [(1, int(p)) if p.isdigit() else (0, p.lower())
            for p in re.split(r"(\d+)", name)]


def _col_index(letters: str) -> int:
    """'A' -> 0, 'B' -> 1, 'AA' -> 26: the column a cell reference names."""
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def _rich_text(xml: str) -> str:
    """Concatenated text runs of one shared/inline string.

    Phonetic annotations (<rPh>) are a reading aid, not the cell's text; they
    used to be appended and turned "Phonetic" into "PhoneticPHON".
    """
    xml = re.sub(r"<rPh\b.*?</rPh>", "", xml, flags=re.S)
    return html.unescape("".join(
        m.group(1) for m in re.finditer(r"<t(?:\s[^>]*)?>(.*?)</t>", xml, re.S)))


def _xlsx(zf: zipfile.ZipFile) -> bytes:
    # Cell VALUES, in row order: shared strings are resolved by index, inline
    # strings kept, and numeric/date cells keep their <v> - a sheet of numbers
    # used to decode to nothing because only string cells were matched.
    # Geometry (column letters) is still dropped: the archive gets values.
    out, total = [], 0
    names = zf.namelist()
    shared = []
    if "xl/sharedStrings.xml" in names:
        with zf.open("xl/sharedStrings.xml") as fh:
            xml = _read_capped(fh).decode("utf-8", "ignore")
        shared = [_rich_text(si)
                  for si in re.findall(r"<si(?:\s[^>]*)?>(.*?)</si>", xml, re.S)]
    sheets = sorted((n for n in names
                     if re.match(r"xl/worksheets/sheet\d+\.xml$", n)),
                    key=_natural_key)[:512]
    for name in sheets:
        with zf.open(name) as fh:
            xml = _read_capped(fh, max(1, _READ_CAP - total)).decode(
                "utf-8", "ignore")
        total += len(xml.encode("utf-8", "ignore"))
        for row in re.findall(r"<row\b.*?</row>|<row\b[^>]*/>", xml, re.S):
            cells = {}
            for attrs, body, selfclose in re.findall(
                    r"<c\b([^>]*)>(.*?)</c>|<c\b([^>]*)/>", row, re.S):
                if selfclose:
                    attrs, body = selfclose, ""
                ref = re.search(r'\br="([A-Z]+)\d+"', attrs or "")
                col = _col_index(ref.group(1)) if ref else len(cells)
                tm = re.search(r'\bt="([^"]*)"', attrs or "")
                ctype = tm.group(1) if tm else ""
                vm = re.search(r"<v>(.*?)</v>", body or "", re.S)
                raw = html.unescape(vm.group(1)) if vm else ""
                if ctype == "s" and raw:
                    try:
                        val = shared[int(raw)]
                    except (ValueError, IndexError):
                        val = raw
                elif ctype == "inlineStr":
                    val = _rich_text(body or "")
                elif raw:
                    val = raw
                else:
                    tm2 = re.findall(r"<t[^>]*>(.*?)</t>", body or "", re.S)
                    val = html.unescape("".join(tm2)) if tm2 else ""
                if val:
                    # a cell keeps its column: a number in B2 is B, not
                    # "the second value that happened to exist"
                    cells[col] = val.replace("\t", " ").replace("\n", " ")
            if cells:
                out.append("\t".join(cells.get(i, "")
                                     for i in range(max(cells) + 1)))
    return _as_latin1("\n".join(out).encode("utf-8"))


_A_PARA_RE = re.compile(r"<a:p\b.*?</a:p>|<a:p\b[^>]*/>", re.S)
_A_TEXT_RE = re.compile(r"<a:t(?:\s[^>]*)?>(.*?)</a:t>", re.S)
_ALT_TEXT_RE = re.compile(r"<p:cNvPr[^>]*?\bdescr=\"([^\"]*)\"", re.S)


def _slide_text(xml: str) -> str:
    """A slide's text: a line per paragraph, plus image alt text."""
    parts = []
    for para in _A_PARA_RE.findall(xml):
        line = "".join(html.unescape(t)
                       for t in _A_TEXT_RE.findall(para))
        if line.strip():
            parts.append(line)
    parts += ["[image: %s]" % html.unescape(d)
              for d in _ALT_TEXT_RE.findall(xml) if d.strip()]
    return "\n".join(parts)


def _pptx(zf: zipfile.ZipFile) -> bytes:
    # slides in numeric order, then the speaker notes (also document text)
    out, total = [], 0
    names = zf.namelist()
    groups = [
        (r"ppt/slides/slide\d+\.xml$", ""),
        (r"ppt/notesSlides/notesSlide\d+\.xml$", "### notes"),
    ]
    for pattern, label in groups:
        chosen = sorted((n for n in names if re.match(pattern, n)),
                        key=_natural_key)[:512]
        for name in chosen:
            with zf.open(name) as fh:
                xml = _read_capped(fh, max(1, _READ_CAP - total)).decode(
                    "utf-8", "ignore")
            total += len(xml.encode("utf-8", "ignore"))
            text = _slide_text(xml)
            if text:
                if label:
                    out.append(label)
                out.append(text)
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
    names = sorted((n for n in zf.namelist()
                    if re.search(r"\.x?html?$", n, re.I)
                    and not n.startswith("META-INF/")), key=_natural_key)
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
        _fell_back()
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
            cols = [r[1] for r in cur.execute("pragma table_info(%s)" % quoted)]
            if not cols:
                continue
            select = ", ".join(_sqlite_column(c) for c in cols)
            rows = 0
            # one past the page: a table longer than the page is SAID to be
            # truncated instead of ending as if that were all of it
            for row in cur.execute("select %s from %s limit 10001"
                                   % (select, quoted)):
                if rows == 10000:
                    out.append("[truncated: table %s has more than 10000 rows]"
                               % name)
                    break
                rows += 1
                line = "\t".join(_sqlite_value(v) for v in row)
                total += len(line) + 1
                if total > _READ_CAP:
                    raise RuntimeError("sqlite text exceeds %d MB cap"
                                       % (_READ_CAP // 1024 // 1024))
                out.append(line)
        return _as_latin1("\n".join(out).encode("utf-8"))
    finally:
        con.close()


def _sqlite_column(name: str) -> str:
    """A SELECT expression that cannot materialize an unbounded value.

    Selecting the column itself loads a whole BLOB into this process before
    any Python-side cap can see it. The CASE tests the cheap header length
    first and never evaluates the oversized branch, so a 200 MB cell costs
    its length, not its bytes; the marker reports type and size so the
    omission is visible rather than silent.
    """
    q = '"%s"' % name.replace('"', '""')
    return ("CASE WHEN length(%(c)s)>4096 "
            "THEN '[omitted '||typeof(%(c)s)||' '||length(%(c)s)||']' "
            "ELSE %(c)s END" % {"c": q})


def _sqlite_value(value, cap: int = 4096) -> str:
    """One column value, bounded before it is joined into a row."""
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if len(raw) <= cap:
            return repr(raw)
        return "%s... (%d bytes)" % (repr(raw[:cap])[:-1], len(raw))
    text = str(value)
    if len(text) > cap:
        return "%s... (%d chars)" % (text[:cap], len(text))
    return text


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
_STREAM_TEXT_MIN = 8 * 1024 * 1024
_STREAM_CHUNK = 8 * 1024 * 1024
_STREAM_READ = 1 * 1024 * 1024


def _read_capped(f, cap=_READ_CAP):
    blob = f.read(cap + 1)
    if len(blob) > cap:
        label = ("%d MB" % (cap // 1024 // 1024) if cap >= 1024 * 1024
                 else "%d bytes" % cap)
        raise RuntimeError("decompressed content exceeds %s cap" % label)
    return blob


def is_large_text(path: str) -> bool:
    """True for a large regular plain-text file that should stream, not pre-read."""
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return False
        if os.path.getsize(path) < _STREAM_TEXT_MIN:
            return False
        with open(path, "rb") as handle:
            head = handle.read(1024)
        return _sniff(head, path) == "text"
    except OSError:
        return False


def _stream_text_chunks(path: str, chunk_size: int = _STREAM_CHUNK,
                        overlap: int = 4096):
    """Yield bounded plain-text byte chunks (line-aligned where possible).

    A chunk that must split an overlong line keeps a small overlapping tail at
    the start of the next chunk, so a sentence or answer crossing the split is
    still wholly contained in one indexed chunk.
    """
    keep = max(0, min(int(overlap), int(chunk_size) - 1))
    with open(path, "rb") as handle:
        pending = b""
        carry_only_overlap = False
        while True:
            block = handle.read(_STREAM_READ)
            if not block:
                if pending and not carry_only_overlap:
                    yield pending
                return
            data = pending + block
            carry_only_overlap = False
            while len(data) >= chunk_size:
                newline = data.rfind(b"\n", 0, chunk_size + 1)
                if newline >= 0:
                    cut = newline + 1
                    yield data[:cut]
                    data = data[cut:]
                    carry_only_overlap = False
                else:
                    size_before = len(data)
                    yield data[:chunk_size]
                    data = data[chunk_size - keep:] if keep else b""
                    carry_only_overlap = (size_before == chunk_size)
            pending = data


def read_file(path: str):
    """-> (text_bytes, kind); kind in pdf/docx/xlsx/pptx/odt/epub/sqlite/html/xml/gzip/text."""
    # A FIFO, socket or device would block or stream forever in open(): a
    # folder ingest that walks a tree can meet one, so refuse it by name
    # instead of hanging the whole call. Symlinks to regular files still read.
    if not stat.S_ISREG(os.stat(path).st_mode):
        raise RuntimeError("not a regular file: %s" % path)
    with open(path, "rb") as f:
        head = f.read(1024)
    kind = _sniff(head, path)
    if kind == "pdf":
        return _pdf(path), "pdf"
    if kind == "zip-container":
        try:
            return _zip_container(path)
        except RuntimeError:
            raise
        except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error,
                EOFError) as e:
            raise RuntimeError("cannot read zip container %s: %s (%s)"
                               % (path, e, type(e).__name__))
    if kind == "sqlite":
        try:
            return _sqlite_text(path), "sqlite"
        except RuntimeError:
            raise
        except sqlite3.Error as e:
            raise RuntimeError("cannot read sqlite database %s: %s (%s)"
                               % (path, e, type(e).__name__))
    if kind == "gzip":
        try:
            with gzip.open(path, "rb") as f:
                return _as_latin1(_read_capped(f)), "text"
        except RuntimeError:
            raise
        except (OSError, EOFError, zlib.error) as e:
            raise RuntimeError("cannot read gzip file %s: %s (%s)"
                               % (path, e, type(e).__name__))
    if kind == "ole":
        raise RuntimeError(
            "cannot read %s: it is a legacy or password-protected Office "
            "container (OLE). Save it as PDF/DOCX/XLSX, or remove the "
            "password, and upload it again." % path)
    with open(path, "rb") as f:
        raw = _read_capped(f)
    try:
        if kind == "html":
            return _html_text(raw), "html"
        if kind == "xml":
            return _xml_text(raw), "xml"
        return _as_latin1(raw), "text"
    except (UnicodeError, ValueError) as e:
        # Decoding a hostile text file must refuse by name, never crash the
        # caller with a codec error it has no branch for.
        raise RuntimeError("cannot decode %s as text: %s (%s)"
                           % (path, e, type(e).__name__))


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
        _fell_back()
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
                 strip=None, base_ctx=None, preread=None):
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
            _fell_back()
            same = False
        if not same:
            # a different workspace archive: the old view is not this one
            organ = None
            base = {}
    if organ is None:
        organ = RustOrgan.from_env()
    if organ is None:
        raise RuntimeError(
            "rust organ unavailable (REBAR_ORGAN_RS is off, or no binary): "
            "build organ-rs "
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
    # The answer name of a file keeps the path below the ingested root: two
    # files can share a basename, and a "which file" answer that drops
    # `scripts/` names no file a person can find. With unrelated roots the
    # common prefix is too broad to be meaningful, so the basename stays.
    _root = ""
    try:
        _abs = [os.path.abspath(str(p)) for p in paths]
        if _abs:
            _root = os.path.commonpath(_abs)
            if os.path.isfile(_root):
                _root = os.path.dirname(_root)
    except (ValueError, OSError):
        _root = ""
    document_maps = {}
    map_blobs = []
    stream_sources = []
    for idx, pth in enumerate(paths, start=base_order):
        streamed = False
        if preread and pth in preread:
            blob, kind = preread.pop(pth)
            if strip is not None:
                blob = strip(blob)
        elif strip is None and is_large_text(pth):
            streamed = True
            blob, kind = b"", "text"
        else:
            blob, kind = read_file(pth)
            if strip is not None:
                blob = strip(blob)
        doc_map = b""
        if streamed:
            from organ.document_map import build_document_map_file
            doc_map = build_document_map_file(pth)
        elif kind == "text" and len(blob) >= 4096:
            from organ.document_map import build_document_map
            doc_map = build_document_map(blob)
        if doc_map:
            document_maps[pth] = doc_map.decode("latin-1")
        name = os.path.basename(pth)
        display = name
        if _root and _root not in ("/", os.sep):
            try:
                _rel = os.path.relpath(os.path.abspath(pth), _root)
            except ValueError:
                _rel = name
            if _rel != ".." and not _rel.startswith(".." + os.sep):
                display = _rel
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
                    pdata = ("# %s p%d\n" % (display, i)).encode("latin-1", "replace") + pg
                    blobs.append((doc_id, pdata))
                    kinds[doc_id] = kind
                    filemap[doc_id] = display
                    order.setdefault(doc_id, idx)
                    page_idx[doc_id] = i
                continue
        if streamed:
            stream_sources.append((base_id, display, kind, idx, pth))
        else:
            blobs.append((base_id, blob))
            kinds[base_id] = kind
            filemap[base_id] = display
            _first = blob.split(b"\n", 1)[0].decode("latin-1", "ignore")
            _dm = re.search(r"-\s*(\d{4}/\d{2}/\d{2}[^-]*)$", _first)
            if _dm:
                doc_dates[base_id] = _dm.group(1).strip()
            order.setdefault(base_id, idx)
            page_idx.setdefault(base_id, 0)
        if doc_map:
            map_id = base_id + "__map"
            map_blobs.append((map_id, doc_map))
            kinds[map_id] = kind
            filemap[map_id] = display
            order.setdefault(map_id, idx)
            page_idx.setdefault(map_id, 0)
    # genre signal: a transcript-shaped archive (chat logs, support threads,
    # interview notes) is answered by a different path than prose - the
    # evidence is a speaker's turn, not a section about a topic. Count the
    # explicit turn markers once, here, where the bytes are already read.
    for _doc_id, _blob in blobs:
        _text = _blob.decode("latin-1", "ignore")
        dialogue[_doc_id] = len(re.findall(
            r"(?m)^(?:##\s+\d+\s+)?(?:User|Assistant|System|Human|AI)\s*[:(]",
            _text))
    def _archive_items():
        for item in blobs:
            yield item
        for item in map_blobs:
            yield item
        for base_id, display, kind, idx, pth in stream_sources:
            for n, data in enumerate(_stream_text_chunks(pth), 1):
                doc_id = "%s-p%d" % (base_id, n)
                kinds[doc_id] = kind
                filemap[doc_id] = display
                order.setdefault(doc_id, idx)
                page_idx[doc_id] = n
                yield doc_id, data

    organ.ingest_blobs(_archive_items())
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
        from .ledger import DeferredLedger
    except ImportError:  # loaded flat (script/test path inserts)
        from ledger import DeferredLedger
    # Built on a background thread: the archive is searchable now, and the
    # first use of the ledger waits for the build (see DeferredLedger).
    ctx["ledger"] = DeferredLedger(base.get("ledger"), blobs)
    ctx["document_maps"] = document_maps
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
