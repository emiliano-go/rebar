#!/usr/bin/env python3
"""PDF text is capped while pdftotext runs, not after it has finished.

A PDF is a compressed object graph, so a small upload can make pdftotext emit
hundreds of megabytes. Reading it with capture_output() buffered all of that in
this process before the cap could refuse it (measured: a 1.1 MB PDF reached
264 MB peak RSS and 23 s of CPU), and a few concurrent uploads would take the
worker down. These gates pin the two halves of the fix:

  A  streaming  - a fake child proves the reader stops at the cap and kills
                  the process instead of consuming the rest of its output;
  B  the cap     - a real PDF whose text exceeds a lowered cap is refused;
  C  the reader  - an ordinary PDF under the cap still reads.

B and C need the pdftotext binary (poppler-utils) and are skipped without it.
Run: python3 tool_system/pdf_cap_test.py
"""
import os
import shutil
import sys
import tempfile
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from organ.consumer import ingest  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:140]))
    if not cond:
        fails += 1


def pdf_bytes(text: bytes, height=7200) -> bytes:
    """A one-page PDF whose content stream draws ``text`` as 90-char lines.

    The page is tall so every line is inside the media box: pdftotext drops
    lines that fall off the page, and then the output would not be the size
    this test is about.
    """
    parts = [b"BT /F1 9 Tf 10 TL 20 %d Td\n" % (height - 20)]
    for i in range(0, len(text), 90):
        line = text[i:i + 90].replace(b"\\", b"\\\\")
        line = line.replace(b"(", b"\\(").replace(b")", b"\\)")
        parts.append(b"(" + line + b") Tj T*\n")
    parts.append(b"ET\n")
    content = zlib.compress(b"".join(parts), 9)
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 %d] /Contents 5 0 R "
        b"/Resources << /Font << /F1 4 0 R >> >> >>" % height,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(content)
        + content + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += (b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
            % (len(objs) + 1, xref))
    return bytes(out)


# ------------------------------------------------------- A. streaming reader
class _FakeStdout:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.killed = False

    def read(self, _n):
        if self.killed or not self.chunks:
            return b""
        return self.chunks.pop(0)


class _FakeProc:
    """A child that has plenty of output left when the cap is crossed."""

    def __init__(self, chunks):
        self.stdout = _FakeStdout(chunks)
        self.returncode = 0
        self.killed = False

    def kill(self):
        self.killed = True
        self.stdout.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


old_cap = ingest._READ_CAP
old_popen = ingest.subprocess.Popen
try:
    ingest._READ_CAP = 1024
    fake = _FakeProc([b"x" * 512] * 10)
    ingest.subprocess.Popen = lambda *a, **k: fake
    try:
        ingest._pdf("fake.pdf")
        gate("a child over the cap is refused", False, "was read")
    except RuntimeError as exc:
        gate("a child over the cap is refused", "cap" in str(exc), exc)
    gate("the child is killed at the cap", fake.killed)
    gate("output past the cap is never read", bool(fake.stdout.chunks),
         "%d chunks left" % len(fake.stdout.chunks))
finally:
    ingest._READ_CAP = old_cap
    ingest.subprocess.Popen = old_popen

# ------------------------------------------------------------- B/C. real PDF
work = tempfile.mkdtemp(prefix="rebar_pdfcap_")
try:
    path = os.path.join(work, "text.pdf")
    with open(path, "wb") as fh:
        fh.write(pdf_bytes(b"ordinary pdf sentence. " * 200))
    if shutil.which("pdftotext") is None:
        print("SKIP real PDF gates: pdftotext not installed")
    else:
        got, kind = ingest.read_file(path)
        gate("an ordinary PDF still reads",
             kind == "pdf" and b"ordinary pdf sentence" in got,
             (kind, got[:60]))
        old_cap = ingest._READ_CAP
        ingest._READ_CAP = 1024
        try:
            try:
                ingest.read_file(path)
                gate("a PDF over a lowered cap is refused", False, "was read")
            except RuntimeError as exc:
                gate("a PDF over a lowered cap is refused", "cap" in str(exc),
                     exc)
        finally:
            ingest._READ_CAP = old_cap
finally:
    shutil.rmtree(work, ignore_errors=True)

print("PDF-CAP %s" % ("OK" if not fails else "FAILED %d" % fails))
sys.exit(1 if fails else 0)
