"""Ingest tests. Three evidence classes, per the anti-circularity rule:
  1. passthrough exactness - md/csv/json/txt come out byte-identical (no decoder ran).
  2. container decoders vs THIRD-PARTY files - system PDFs authored by strangers
     (Ghostscript manual, IJS spec), not files authored here: the decoder is tested
     against documents its author never made.
  3. end-to-end - a mixed archive (md + docx + csv + third-party pdf) through
     consumer_extract.answer with planted questions; every gate must pass, twice
     (determinism).
Exit 0 iff all gates green.
"""
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ingest import read_file, ingest_files, section_at
import consumer_extract as CE

TMP = "/tmp/rebar_ingest"
os.makedirs(TMP, exist_ok=True)
# The organ archive is persistent, so without an explicit root this suite
# reads whatever archive the developer already has in ~/.local/share: the
# sequential-ingest gate then loses its own documents among unrelated ones
# and fails on a machine where the code is fine. Keep the suite hermetic;
# an explicit REBAR_ORGAN_RS_ARCHIVE still wins (setdefault).
os.environ.setdefault("REBAR_ORGAN_RS_ARCHIVE", os.path.join(TMP, "organ"))
GATES = []


def gate(name, cond, detail=""):
    GATES.append((name, bool(cond)))
    print("%-24s %s %s" % (name, "PASS" if cond else "FAIL", detail), flush=True)


# --- synthetic files (the archive contents; decoders are tested against real files) ---
MD = b"""# Personal notes

## Dentist
My dentist appointment is on 09/12/26 at 10:00. Do not forget the insurance card.

## Kitchen
The carpenter quote for the shelves arrived; thinking it over.
The kettle element is in the cupboard above the fridge.
"""
CSV = b"""item,value,note
preferred_delivery_date,15/12/26,desk order
plumber_visit,20/12/26,fix kitchen tap
"""
JSON = b'{"warranty_months": 24, "owner": "Emiliano"}'
md_p, csv_p, json_p = TMP + "/test.md", TMP + "/test.csv", TMP + "/data.json"
for p, b in [(md_p, MD), (csv_p, CSV), (json_p, JSON)]:
    open(p, "wb").write(b)

# docx: minimal-but-real container, with xml attributes, entities, tabs
DOC_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
    "<w:body>"
    "<w:p><w:r><w:t>Email about the kitchen mixer warranty.</w:t></w:r></w:p>"
    '<w:p><w:r><w:t xml:space="preserve">The two-year warranty started on 03/09/26. '
    "Keep the receipt &amp; the box.</w:t></w:r></w:p>"
    "<w:p><w:r><w:tab/><w:t>Renewal reminder set for the mixer.</w:t></w:r></w:p>"
    "</w:body></w:document>"
)
docx_p = TMP + "/notes.docx"
with zipfile.ZipFile(docx_p, "w") as z:
    z.writestr("[Content_Types].xml",
               '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/'
               'package/2006/content-types"><Default Extension="xml" ContentType="application/'
               'xml"/></Types>')
    z.writestr("_rels/.rels", '<?xml version="1.0"?><Relationships/>')
    z.writestr("word/document.xml", DOC_XML)

# --- 1. passthrough exactness ---
for p, raw in [(md_p, MD), (csv_p, CSV), (json_p, JSON)]:
    blob, kind = read_file(p)
    gate("passthrough %s" % os.path.basename(p),
         blob == raw and kind == "text",
         "kind=%s" % kind)

# --- 1b. a byte-order mark is the file's own encoding claim ---
# UTF-16 "code" is c\0o\0d\0e\0: read raw, no word in the archive can be found
# and the document is held but unaskable. The mark says how to read it.
for codec, bom in (("utf-16-le", b"\xff\xfe"), ("utf-16-be", b"\xfe\xff"),
                   ("utf-32-le", b"\xff\xfe\x00\x00"),
                   ("utf-32-be", b"\x00\x00\xfe\xff"),
                   ("utf-8-sig", b"\xef\xbb\xbf")):
    p = os.path.join(TMP, "bom_%s.txt" % codec)
    body = "The caf\u00e9 code is BOM-7.".encode(codec)
    open(p, "wb").write(body if codec == "utf-8-sig" else bom + body)
    blob, kind = read_file(p)
    gate("bom %s" % codec,
         kind == "text" and b"BOM-7" in blob and b"\x00" not in blob,
         blob[:40])

# --- 2. decoders vs third-party files ---
blob, kind = read_file(docx_p)
gate("docx decode", kind == "docx"
     and b"two-year warranty" in blob and b"03/09/26" in blob
     and b"receipt & the box" in blob and b"\t" in blob,
     "%d bytes, entity+tab roundtrip" % len(blob))

GS = "/usr/share/doc/ghostscript/Ghostscript.pdf"
IJS = "/usr/share/doc/ijs/ijs_spec.pdf"
blob, kind = read_file(GS)
gate("pdf Ghostscript.pdf", kind == "pdf" and len(blob) > 100_000
     and b"Ghostscript" in blob, "%d bytes extracted" % len(blob))
blob, kind = read_file(IJS)
gate("pdf ijs_spec.pdf", kind == "pdf" and len(blob) > 10_000
     and (b"IJS" in blob or b"ijs" in blob), "%d bytes extracted" % len(blob))

# --- 3b. structure survives ingest ---
# A doc answer used to cite the whole file, so "where is the insurance card" could
# only ever say "notes.docx". These gates hold the writer to the structure the
# document itself contains, and to saying nothing when it contains none.
doc_s, _L_s, ctx_s = ingest_files([md_p])
secs = [s["section"] for s in ctx_s["sections"]]
gate("struct md sections",
     secs == ["Personal notes", "Personal notes > Dentist",
              "Personal notes > Kitchen"],
     secs)
gate("struct labels keep the file",
     bool(ctx_s["spans"])
     and all(hdr == os.path.basename(md_p) for _, _, hdr in ctx_s["spans"]),
     [hdr for _, _, hdr in ctx_s["spans"]])
at = doc_s.find(b"insurance card")
gate("struct section_at is the heading",
     section_at(ctx_s, at) == "Personal notes > Dentist",
     section_at(ctx_s, at))
# 3b-2. A second ingest into the same archive ADDS to the view. The reported
# bug was order-dependent: read one folder, then another, and only the last
# batch stayed searchable even though every call said done. The archive is
# persistent, so the view must be the union - and search must reach both.
_ctx_first = ingest_files([md_p])[2]
_doc_seq, _L_seq, ctx_seq = ingest_files([json_p], base_ctx=_ctx_first)
gate("struct sequential ingest keeps both",
     set(ctx_seq["rust_doc_ids"]) == {"test", "data"},
     ctx_seq["rust_doc_ids"])
_seq_kettle = [h.get("doc_id") for h in
               ctx_seq["rust"].search_hits("kettle element", k=5)]
_seq_warranty = [h.get("doc_id") for h in
                 ctx_seq["rust"].search_hits("warranty months", k=5)]
gate("struct sequential ingest searches both",
     "test" in _seq_kettle and "data" in _seq_warranty,
     (_seq_kettle[:3], _seq_warranty[:3]))
harvest, _L_c, ctx_c = ingest_files([csv_p])
gate("struct no heading invents none",
     len(ctx_c["sections"]) == 1 and ctx_c["sections"][0]["section"] == "",
     [s["section"] for s in ctx_c["sections"]])
raw_pdf, _kind_pdf = read_file(IJS)
_pdf_ctx = None
if raw_pdf.count(b"\f") >= 2:
    _doc_p, _L_p, _pdf_ctx = ingest_files([IJS])
    pages = [s["section"] for s in _pdf_ctx["sections"]]
    gate("struct pdf pages",
         len(pages) > 1 and all(p.startswith("ijs_spec.pdf p") for p in pages),
         "%d pages, first %s" % (len(pages), pages[0] if pages else "-"))
else:
    gate("struct pdf pages", True, "pdftotext kept no page breaks: not split")

# --- 3. end-to-end: mixed archive through the controller, twice ---
QS = [
    ("When is my dentist appointment?", lambda k, v: k == "answer" and "09/12/26" in str(v)),
    ("Find the document where I discussed the warranty.",
     lambda k, v: k == "answer" and v == "notes.docx"),
    ("Did I ever mention a preferred delivery date?",
     lambda k, v: k in ("answer", "conflict") and "15/12/26" in str(v)),
    ("Find the document about the ijs protocol.",
     lambda k, v: k == "answer" and v == "ijs_spec.pdf"),
    # a person asks for a place in the words they would use out loud, and used to
    # be told "unknown question type" because no arm claimed the word "where"
    ("Where is the kettle element?",
     lambda k, v: k == "answer" and "cupboard above the fridge" in str(v)),
    # the arm is narrow by design: an opinion the archive cannot hold is still
    # refused, so widening "where" did not turn into answering everything. Which
    # abstain speaks is not the point (the subject check fires first), so this
    # asserts the refusal rather than one wording of it.
    ("Which is better, the kettle or the fridge?",
     lambda k, v: k == "abstain"),
]
# Fresh archive for the mixed end-to-end archive: earlier gates deliberately
# ingested the same files more than once, and query-visible version conflicts
# must not turn this independent fixture into a conflict of its own.
import shutil as _shutil
_e2e_archive = os.environ.get("REBAR_ORGAN_RS_ARCHIVE", TMP + "/organ")
_e2e_archive = _e2e_archive.rstrip("/") + "_e2e"
_shutil.rmtree(_e2e_archive, ignore_errors=True)
os.environ["REBAR_ORGAN_RS_ARCHIVE"] = _e2e_archive
doc, L, ctx = ingest_files([md_p, docx_p, csv_p, IJS])
run1 = []
for q, check in QS:
    k, v, sp = CE.answer(q, L, ctx)
    run1.append((k, v))
    gate("e2e %r" % q[:38], check(k, v), "kind=%s val=%r" % (k, str(v)[:60]))

doc2, L2, ctx2 = ingest_files([md_p, docx_p, csv_p, IJS])
run2 = [CE.answer(q, L2, ctx2)[:2] for q, _ in QS]
gate("e2e determinism", run1 == run2 and doc == doc2)

print("INGEST-TEST %s (%d/%d)" % ("PASS" if all(c for _, c in GATES) else "FAIL",
                                  sum(c for _, c in GATES), len(GATES)))
sys.exit(0 if all(c for _, c in GATES) else 1)
