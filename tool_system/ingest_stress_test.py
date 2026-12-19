#!/usr/bin/env python3
"""Ingest decoders under hostile and real-world-shaped uploads.

Every fixture is generated here (no binary assets, no benchmark answer sets):
the point is the decoder's behaviour on inputs a person's folder actually
contains - a corrupt download, a BOM from a Windows editor, a spreadsheet of
numbers, a scanned PDF, a zip whose member names climb out of the archive -
not a particular corpus.

Gates:
  1. corrupt containers refuse by name: gzip/zip/sqlite raise RuntimeError
     with the format in the message, never a raw codec/zip/sql error that the
     tool layer has no branch for.
  2. text encodings: a UTF-8 BOM is packaging (no leading '?'), UTF-16 is
     decoded instead of read as NUL-interleaved latin-1.
  3. sniffing: a PDF whose header follows a mailer preamble is still a PDF;
     prose that merely mentions %PDF- is still text.
  4. extraction keeps content: XLSX numeric cells, DOCX table text/alt
     text/footnotes, PPTX speaker notes/alt text, EPUB chapter order.
  5. malformed XML fallback keeps prose comparisons ("5 < 7") instead of
     deleting them as if they were tags; CDATA bodies survive.
  6. SQLite says a table was truncated instead of ending as if complete.
Run: python3 tool_system/ingest_stress_test.py
Exit 0 = every gate passes.
"""
import os
import sqlite3
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("REBAR_TOTEM", "0")
TMP = tempfile.mkdtemp(prefix="ingest_stress_")
os.environ["TMPDIR"] = TMP

from organ.consumer import ingest  # noqa: E402

FAIL = 0


def gate(name, cond, detail=""):
    global FAIL
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:160]))
    if not cond:
        FAIL += 1


def write(name, data):
    path = os.path.join(TMP, name)
    with open(path, "wb") as fh:
        fh.write(data if isinstance(data, bytes) else data.encode("utf-8"))
    return path


def zipped(name, members):
    path = os.path.join(TMP, name)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for member, body in members.items():
            zf.writestr(member, body)
    return path


def refuses(label, path):
    try:
        ingest.read_file(path)
    except RuntimeError as exc:
        return label.lower() in str(exc).lower(), str(exc)
    except Exception as exc:  # noqa: BLE001 - the failure under test
        return False, "%s: %s" % (type(exc).__name__, exc)
    return False, "was read"


# ------------------------------------------------- 1. corrupt containers
for label, name, data in (
        ("gzip", "broken.gz", b"\x1f\x8b\x08\x00not really gzip"),
        ("zip", "broken.docx", b"PK\x03\x04not really a zip"),
        ("sqlite", "broken.sqlite", b"SQLite format 3\x00" + b"junk" * 40),
        ("OLE", "protected.docx",
         b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 100)):
    ok, detail = refuses(label, write(name, data))
    gate("corrupt %s refuses by name" % label, ok, detail)

# ------------------------------------------------------- 2. text encodings
got, kind = ingest.read_file(write("bom.md", b"\xef\xbb\xbf# Title\nbody\n"))
gate("UTF-8 BOM is stripped, not turned into '?'",
     got == b"# Title\nbody\n", got[:20])
got, kind = ingest.read_file(
    write("utf16.txt", "\ufeffhéllo unicode\n".encode("utf-16")))
gate("UTF-16 text is decoded, not read as NUL latin-1",
     b"h\xe9llo unicode" in got and b"\x00" not in got, got[:40])
got, kind = ingest.read_file(
    write("zero.md", "zero\u200bwidth\u200f text\n".encode("utf-8")))
gate("invisible format characters are dropped, not archived as '?'",
     got == b"zerowidth text\n", got)

# ------------------------------------------------------------ 3. sniffing
gate("PDF after a mailer preamble is a PDF",
     ingest._sniff(b"saved forward junk\n%PDF-1.4\n1 0 obj\n", "x.bin") == "pdf")
gate("prose mentioning %PDF- stays text",
     ingest._sniff(b"the manual says %PDF-1.4 is the header", "notes.md")
     == "text")

# --------------------------------------------------- 4. container extraction
xlsx = zipped("numbers.xlsx", {
    "xl/sharedStrings.xml": (
        "<sst><si><t>name</t></si>"
        "<si><r><t>Phonetic</t></r><rPh><t>PHON</t></rPh></si></sst>"),
    "xl/worksheets/sheet1.xml": (
        '<worksheet><sheetData>'
        '<row><c r="A1" t="s"><v>0</v></c><c r="B1"><v>42</v></c></row>'
        '<row><c r="A2" t="inlineStr"><is><t>inline</t></is></c>'
        '<c r="B2"><v>3.14</v></c></row>'
        '<row><c r="A3" t="s"><v>1</v></c><c r="C3"><v>7</v></c></row>'
        '</sheetData></worksheet>')})
got, kind = ingest.read_file(xlsx)
gate("XLSX keeps numeric cells, not only strings",
     b"42" in got and b"3.14" in got and b"inline" in got, got[:80])
gate("XLSX keeps column positions and drops phonetic runs",
     b"Phonetic\t\t7" in got and b"PHON" not in got, got[:100])

docx = zipped("rich.docx", {
    "word/document.xml": (
        '<w:document><w:body>'
        '<w:p><w:r><w:t>before</w:t></w:r></w:p>'
        '<w:p><w:r><w:drawing><wp:docPr id="1" name="p" descr="red bicycle"/>'
        '</w:drawing></w:r></w:p>'
        '<w:p><w:r><w:t>after</w:t><w:footnoteReference w:id="1"/></w:r></w:p>'
        '</w:body></w:document>'),
    "word/footnotes.xml": (
        '<w:footnotes><w:footnote w:id="1"><w:p><w:t>the note text</w:t>'
        '</w:p></w:footnote></w:footnotes>')})
got, kind = ingest.read_file(docx)
gate("DOCX keeps image alt text and footnotes",
     b"[image: red bicycle]" in got and b"the note text" in got, got[:100])

pptx = zipped("talk.pptx", {
    "ppt/slides/slide1.xml": (
        '<p:sld><p:cSld><p:sp><p:nvSpPr><p:cNvPr id="2" name="pic" '
        'descr="sales chart"/></p:nvSpPr><p:txBody><a:p><a:r><a:t>slide words'
        '</a:t></a:r></a:p></p:txBody></p:sp></p:cSld></p:sld>'),
    "ppt/notesSlides/notesSlide1.xml": (
        '<p:notes><p:csld><p:sp><p:txBody><a:p><a:r><a:t>speaker note</a:t>'
        '</a:r></a:p></p:txBody></p:sp></p:csld></p:notes>')})
got, kind = ingest.read_file(pptx)
gate("PPTX keeps speaker notes and alt text",
     b"speaker note" in got and b"[image: sales chart]" in got, got[:100])

epub = zipped("book.epub", {
    "META-INF/container.xml": "<container/>",
    "ch2.xhtml": "<html><body><p>chapter two</p></body></html>",
    "ch10.xhtml": "<html><body><p>chapter ten</p></body></html>",
    "ch1.xhtml": "<html><body><p>chapter one</p></body></html>",
    "1-intro.xhtml": "<html><body><p>intro page</p></body></html>"})
got, kind = ingest.read_file(epub)
gate("EPUB chapters are in numeric order",
     b"intro page" in got
     and got.find(b"chapter one") < got.find(b"chapter two")
     < got.find(b"chapter ten"), got[:120])

# --------------------------------------------------- 5. malformed XML fallback
got, kind = ingest.read_file(write(
    "broken.xml", '<?xml version="1.0"?><r>5 < 7 and 8 > 3 <b>bold</b>'
                  '<![CDATA[cdata <text>]]> tail'))
gate("malformed XML keeps prose comparisons and CDATA",
     b"5 < 7 and 8 > 3" in got and b"bold" in got and b"cdata <text>" in got,
     got[:100])

# ------------------------------------------------- 6. SQLite truncation is loud
db = os.path.join(TMP, "many.sqlite")
con = sqlite3.connect(db)
con.execute("create table t(a integer)")
con.executemany("insert into t values (?)", ((i,) for i in range(10001)))
con.execute("create table blobs(b blob)")
con.execute("insert into blobs values (?)", (b"x" * 100_000,))
con.commit()
con.close()
got, kind = ingest.read_file(db)
gate("SQLite names the rows it truncated",
     b"[truncated: table t has more than 10000 rows]" in got, got[-80:])
gate("SQLite bounds an oversized cell instead of materializing it",
     b"[omitted blob 100000]" in got and b"x" * 5000 not in got,
     [line for line in got.splitlines() if line.startswith(b"[omitted")])

# ------------------------------------ 7. special files are refused, not opened
if hasattr(os, "mkfifo"):
    fifo = os.path.join(TMP, "pipe.txt")
    os.mkfifo(fifo)
    ok, detail = refuses("not a regular file", fifo)
    gate("a FIFO is refused instead of blocking the ingest", ok, detail)

print("INGEST-STRESS-%s" % ("OK" if not FAIL else "FAILED %d" % FAIL))
sys.exit(1 if FAIL else 0)
