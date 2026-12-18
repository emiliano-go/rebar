#!/usr/bin/env python3
"""A zip container is decompressed under a cap, not all at once.

An uploaded .docx/.xlsx/.pptx is a zip: 64 MB on disk can inflate to gigabytes.
The reader must stop at its cap and refuse, rather than allocate the bomb.
The cap is lowered here so the test is small and the cap, not the payload, is
what it proves.
"""
import os
import sys
import tempfile
import zipfile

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


old_cap = ingest._READ_CAP
old_read = ingest._read_capped
ingest._READ_CAP = 1024
ingest._read_capped = lambda f, cap=1024: old_read(f, cap)
work = tempfile.mkdtemp(prefix="rebar_zipcap_")
try:
    cases = {
        "bomb.docx": ("word/document.xml", "<w:t>" + "A" * 200000 + "</w:t>"),
        "bomb.xlsx": ("xl/sharedStrings.xml",
                      "<si>" + "B" * 200000 + "</si>"),
        "bomb.pptx": ("ppt/slides/slide1.xml",
                      "<p>" + "C" * 200000 + "</p>"),
    }
    for name, (member, body) in cases.items():
        path = os.path.join(work, name)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(member, body)
        try:
            ingest.read_file(path)
            gate("%s bomb is refused" % name, False, "was read")
        except RuntimeError as exc:
            gate("%s bomb is refused" % name, "cap" in str(exc), exc)

    # a small container still reads
    ok = os.path.join(work, "small.docx")
    with zipfile.ZipFile(ok, "w") as zf:
        zf.writestr("word/document.xml", "<w:t>hello</w:t>")
    try:
        got, kind = ingest.read_file(ok)
        gate("a small document still reads", kind == "docx" and b"hello" in got,
             (kind, got[:40]))
    except Exception as exc:
        gate("a small document still reads", False, exc)
finally:
    ingest._READ_CAP = old_cap
    ingest._read_capped = old_read
    import shutil
    shutil.rmtree(work, ignore_errors=True)

print("ZIP-CAP %s" % ("OK" if not fails else "FAILED %d" % fails))
sys.exit(1 if fails else 0)
