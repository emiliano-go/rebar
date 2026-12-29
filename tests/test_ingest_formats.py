"""Everyday document extraction: formats, provenance, bounds and safe refusal.

Fixtures are generated in the test (no binary assets): the point is what the
decoder does with a page, a spreadsheet or a hostile container a person's
folder actually contains. The archive integration test is skipped when the
organ-rs binary is not built; set REBAR_ORGAN_RS_BIN when it lives elsewhere.
"""
import io
import os
import shutil
import sys
import zipfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "organ", "consumer"))
sys.path.insert(0, os.path.join(ROOT, "model"))   # rebar_lang package

import ingest  # noqa: E402
import rust_organ  # noqa: E402


def _zip(path, members):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, body in members.items():
            zf.writestr(name, body)
    return path


def _pdf(text):
    """A minimal one-page PDF with one text run (valid xref table)."""
    stream = ("BT /F1 12 Tf 72 720 Td (%s) Tj ET" % text).encode("latin-1")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n" % (len(objs) + 1)
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += (b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
            % (len(objs) + 1, xref))
    return bytes(out)


# ------------------------------------------------------------------ text family
def test_markdown_and_csv_pass_through_byte_identical(tmp_path):
    for name, body in (("note.md", b"# Title\n\nzebra, 40\n"),
                       ("rows.csv", b"name,count\nzebra,40\n"),
                       ("rows.tsv", b"name\tcount\nzebra\t40\n")):
        path = tmp_path / name
        path.write_bytes(body)
        blob, kind = ingest.read_file(str(path))
        assert kind == "text", name
        assert blob == body, name


def test_html_keeps_visible_text_and_drops_script_and_style(tmp_path):
    path = tmp_path / "page.html"
    path.write_bytes(b"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Zebra notes</title><style>body { color: red }</style></head>
<body><h1>Quarantine</h1>
<p>The zebra yard holds <b>forty</b> zebras &amp; one fence.</p>
<script>// <p>not text</p>
var x = 1;</script>
<ul><li>first</li><li>second</li></ul></body></html>""")
    blob, kind = ingest.read_file(str(path))
    assert kind == "html"
    text = blob.decode("latin-1")
    assert "Quarantine" in text
    assert "forty zebras & one fence" in text
    assert "Zebra notes" in text          # the page title is content
    assert "not text" not in text         # script body skipped by element
    assert "color: red" not in text       # style body skipped
    assert "<p>" not in text and "<h1>" not in text


def test_html_unclosed_script_does_not_swallow_the_rest(tmp_path):
    path = tmp_path / "broken.html"
    path.write_bytes(b'<html><body><script>var s = "</script>";</script>'
                     b"<p>visible after</p></body></html>")
    text = ingest.read_file(str(path))[0].decode("latin-1")
    assert "visible after" in text


def test_html_sniffed_from_content_without_extension(tmp_path):
    path = tmp_path / "saved.txt"
    path.write_bytes(b"<!doctype html><html><body><p>zebra</p></body></html>")
    with open(path, "rb") as fh:
        head = fh.read(1024)
    assert ingest._sniff(head, str(path)) == "html"


# ------------------------------------------------------------------ containers
def test_docx_extracts_paragraphs_tabs_and_footnotes(tmp_path):
    path = _zip(tmp_path / "notes.docx", {
        "word/document.xml": (
            "<w:document><w:body>"
            "<w:p><w:r><w:t>Zebra yard</w:t></w:r><w:r><w:tab/></w:r>"
            "<w:r><w:t>north</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Forty zebras</w:t></w:r></w:p>"
            "</w:body></w:document>"),
        "word/footnotes.xml": (
            "<w:footnotes><w:footnote><w:r><w:t>FN zebra note</w:t></w:r>"
            "</w:footnote></w:footnotes>"),
    })
    blob, kind = ingest.read_file(str(path))
    assert kind == "docx"
    text = blob.decode("latin-1")
    assert "Zebra yard\tnorth" in text
    assert "Forty zebras" in text
    assert "### footnotes" in text and "FN zebra note" in text


def test_xlsx_reads_shared_strings_numbers_and_inline_strings(tmp_path):
    path = _zip(tmp_path / "sheet.xlsx", {
        "xl/sharedStrings.xml": "<sst><si><t>Zebra</t></si><si><t>Yard</t></si></sst>",
        "xl/worksheets/sheet1.xml": (
            "<worksheet><sheetData>"
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1"><v>40</v></c></row>'
            '<row r="2"><c r="A2" t="inlineStr"><is><t>North</t></is></c></row>'
            "</sheetData></worksheet>"),
    })
    blob, kind = ingest.read_file(str(path))
    assert kind == "xlsx"
    lines = blob.decode("latin-1").splitlines()
    assert "Zebra\t40" in lines
    assert "North" in lines


@pytest.mark.skipif(not shutil.which("pdftotext"),
                    reason="pdftotext (poppler) is not installed")
def test_pdf_extracts_text(tmp_path):
    path = tmp_path / "page.pdf"
    path.write_bytes(_pdf("Zebra quarantine yard holds forty zebras"))
    blob, kind = ingest.read_file(str(path))
    assert kind == "pdf"
    assert b"Zebra quarantine yard holds forty zebras" in blob


def test_corrupt_zip_refuses_by_name(tmp_path):
    path = tmp_path / "broken.docx"
    path.write_bytes(b"PK\x03\x04not really a zip")
    with pytest.raises(RuntimeError, match="zip container"):
        ingest.read_file(str(path))


def test_non_regular_file_is_refused(tmp_path):
    if not hasattr(os, "mkfifo"):
        pytest.skip("no FIFOs on this platform")
    path = tmp_path / "pipe"
    os.mkfifo(path)
    with pytest.raises(RuntimeError, match="not a regular file"):
        ingest.read_file(str(path))


def test_read_cap_refuses_oversize_before_buffering():
    with pytest.raises(RuntimeError, match="cap"):
        ingest._read_capped(io.BytesIO(b"x" * 17), cap=16)


# ------------------------------------------------------------------ archive
def test_ingest_files_keeps_relative_provenance(tmp_path, monkeypatch):
    if not rust_organ.find_binary():
        pytest.skip("organ-rs binary not built")
    monkeypatch.setenv("REBAR_ORGAN_RS_ARCHIVE", str(tmp_path / "organ"))
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    note = src / "sub" / "note.md"
    note.write_text("# Zebra\nThe quarantine yard holds forty zebras.\n")
    rows = src / "rows.csv"
    rows.write_text("name,count\nzebra,40\n")
    doc, L, ctx = ingest.ingest_files([str(note), str(rows)])
    try:
        assert set(ctx["rust_filemap"].values()) == {"sub/note.md", "rows.csv"}
        hits = ctx["rust"].search_hits("quarantine yard", k=5)
        assert hits and any("forty zebras" in h["text"] for h in hits)
        assert L is None
        assert len(doc) > 0
    finally:
        ctx["rust"].close()


def test_ingest_files_exposes_and_indexes_document_map(tmp_path, monkeypatch):
    if not rust_organ.find_binary():
        pytest.skip("organ-rs binary not built")
    monkeypatch.setenv("REBAR_ORGAN_RS_ARCHIVE", str(tmp_path / "organ"))
    note = tmp_path / "long.txt"
    note.write_text("A plain sentence about documents.\n" * 300)
    doc, L, ctx = ingest.ingest_files([str(note)])
    try:
        maps = ctx.get("document_maps") or {}
        assert str(note) in maps
        assert "Document scan:" in maps[str(note)]
        hits = ctx["rust"].search_hits("document scan", k=10)
        assert hits and any("Document scan:" in h["text"] for h in hits)
        assert set(ctx["rust_filemap"].values()) == {"long.txt"}
    finally:
        ctx["rust"].close()


def test_ingest_files_streams_large_text_archive_path(tmp_path, monkeypatch):
    if not rust_organ.find_binary():
        pytest.skip("organ-rs binary not built")
    monkeypatch.setenv("REBAR_ORGAN_RS_ARCHIVE", str(tmp_path / "organ"))
    monkeypatch.setattr(ingest, "_STREAM_TEXT_MIN", 0)
    note = tmp_path / "stream.txt"
    note.write_text("Stream line about a document.\n" * 500)
    doc, L, ctx = ingest.ingest_files([str(note)])
    try:
        assert "Document scan:" in (ctx.get("document_maps") or {})[str(note)]
        hits = ctx["rust"].search_hits("stream line", k=5)
        assert hits
        assert set(ctx["rust_filemap"].values()) == {"stream.txt"}
    finally:
        ctx["rust"].close()


def test_stream_chunks_overlap_long_lines(tmp_path):
    path = tmp_path / "one_line.txt"
    body = b"A" * 26
    path.write_bytes(body)
    chunks = list(ingest._stream_text_chunks(str(path), chunk_size=8, overlap=3))
    assert chunks[0] == b"A" * 8
    assert all(len(chunk) <= 8 for chunk in chunks)
    assert chunks[0] + b"".join(chunk[3:] for chunk in chunks[1:]) == body
