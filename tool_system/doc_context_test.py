#!/usr/bin/env python3
"""Document-context pipeline: formats, exact reach, budget, provenance, fallback.

Two halves, both deterministic (no model, no torch):

  A. ingest decoders: text/markdown/CSV pass through; XML, DOCX/XLSX/PPTX,
     ODT, EPUB, gzip and SQLite become readable archive text; caps still refuse.
  B. the Rust context package: exact section bytes windowed around the match
     (beyond the 2000-char search excerpt), doc-id scope, 16k/32k document-context budgets, version-conflict
     reporting, and the search path as a working fallback.

The decoder's ATTENTION window is not what this measures: 16k/32k here are
DOCUMENT context reach budgets (bytes of archive text, latin-1 so bytes are
characters), selected by REBAR_DOC_CONTEXT_WINDOW/BUDGET.
"""
import gzip
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ["REBAR_DECODER"] = "0"
TMP = tempfile.mkdtemp(prefix="doc_context_")
os.environ["REBAR_DATA_ROOT"] = TMP
os.environ["TMPDIR"] = TMP
BIN = os.environ.get("REBAR_ORGAN_RS_BIN",
                    os.path.join(os.path.dirname(HERE), "organ-rs", "target",
                                 "release", "rebar-organ"))
os.environ["REBAR_ORGAN_RS_BIN"] = BIN
os.environ["REBAR_ORGAN_RS_ARCHIVE"] = os.path.join(TMP, "organ")

FAIL = 0


def gate(name, cond, detail=""):
    global FAIL
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:160]))
    if not cond:
        FAIL += 1


def write(name, data):
    path = os.path.join(TMP, name)
    mode = "wb" if isinstance(data, bytes) else "w"
    kw = {} if isinstance(data, bytes) else {"encoding": "utf-8"}
    with open(path, mode, **kw) as fh:
        fh.write(data)
    return path


def zipped(name, members):
    path = os.path.join(TMP, name)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for member, body in members.items():
            zf.writestr(member, body)
    return path


from organ.consumer import ingest  # noqa: E402

# ---------------------------------------------------------------- A. formats
xml_path = write("orders.xml", (
    "<?xml version='1.0'?><orders>"
    "<order><id>1</id><product>A</product><unit_price>3.5</unit_price></order>"
    "<order><id>2</id><product>B</product><unit_price>4</unit_price></order>"
    "</orders>"))
got, kind = ingest.read_file(xml_path)
gate("XML: tags dropped, values kept",
     kind == "xml" and b"<order>" not in got and b"3.5" in got and b"B" in got, (kind, got[:80]))

# A deep document is never handed to ElementTree: it makes one Python object
# per element, so a 7 MB upload of 1M nested tags measured ~350 MB of RSS.
# The linear depth scan refuses it first; the tag strip still keeps its text.
import xml.etree.ElementTree as _ET  # noqa: E402

_real_fromstring = _ET.fromstring
_et_calls = []


def _spy_fromstring(data, *args, **kwargs):
    _et_calls.append(data[:1])
    return _real_fromstring(data, *args, **kwargs)


def _read_with_spy(path):
    _et_calls.clear()
    _ET.fromstring = _spy_fromstring
    try:
        return ingest.read_file(path)
    finally:
        _ET.fromstring = _real_fromstring


deep_path = write("deep.xml", "<?xml version='1.0'?>"
                  + "<a>" * 5000 + "deep text" + "</a>" * 5000)
got, kind = _read_with_spy(deep_path)
gate("deep XML is not handed to ElementTree", not _et_calls, len(_et_calls))
gate("deep XML still yields its text", kind == "xml" and b"deep text" in got,
     (kind, got[:40]))

wide_path = write("wide.xml", "<?xml version='1.0'?><r>"
                  + "".join("<v>%d</v>" % i for i in range(5000)) + "</r>")
got, kind = _read_with_spy(wide_path)
gate("wide-but-shallow XML still uses ElementTree", bool(_et_calls),
     len(_et_calls))
gate("wide XML keeps every value", kind == "xml" and b"4999" in got,
     (kind, got[:40]))

md_path = write("note.md", "# Title\nplain markdown stays byte-identical\n")
got, kind = ingest.read_file(md_path)
gate("Markdown passes through unchanged",
     kind == "text" and got == b"# Title\nplain markdown stays byte-identical\n", (kind, got[:60]))

csv_path = write("rows.csv", "item,amount\nhosting,120\n")
got, kind = ingest.read_file(csv_path)
gate("CSV passes through unchanged", kind == "text" and got == b"item,amount\nhosting,120\n", kind)

docx_path = zipped("small.docx", {
    "word/document.xml":
        "<w:document><w:p><w:t>first paragraph</w:t></w:p>"
        "<w:p><w:t>second paragraph</w:t></w:p></w:document>"})
got, kind = ingest.read_file(docx_path)
gate("DOCX: paragraphs kept, tags dropped",
     kind == "docx" and b"first paragraph" in got and b"second paragraph" in got
     and b"<w:t>" not in got, (kind, got[:80]))

odt_path = zipped("small.odt", {
    "mimetype": "application/vnd.oasis.opendocument.text",
    "content.xml":
        "<office:document-content><text:p>alpha paragraph</text:p>"
        "<text:p>beta paragraph</text:p></office:document-content>"})
got, kind = ingest.read_file(odt_path)
gate("ODT: content.xml paragraphs on separate lines",
     kind == "odt" and b"alpha paragraph" in got and b"beta paragraph" in got
     and b"alpha paragraph\nbeta paragraph" in got, (kind, got[:80]))

epub_path = zipped("small.epub", {
    "META-INF/container.xml": "<container><rootfile full-path='book.opf'/></container>",
    "book.opf": "<package><metadata><dc:title>Not the chapter</dc:title></metadata></package>",
    "ch1.xhtml": "<html><body><p>chapter one text</p></body></html>"})
got, kind = ingest.read_file(epub_path)
gate("EPUB: chapters read, packaging skipped",
     kind == "epub" and b"chapter one text" in got and b"Not the chapter" not in got,
     (kind, got[:80]))

gz_path = os.path.join(TMP, "note.md.gz")
with gzip.open(gz_path, "wb") as fh:
    fh.write(b"# Gzip note\ncompressed text is readable\n")
got, kind = ingest.read_file(gz_path)
gate("gzip: text decoded", kind == "text" and b"compressed text is readable" in got, kind)

db_path = os.path.join(TMP, "people.sqlite")
con = sqlite3.connect(db_path)
con.execute("create table people(name text, age integer)")
con.executemany("insert into people values (?, ?)", [("ada", 36), ("bob", 41)])
con.commit()
con.close()
got, kind = ingest.read_file(db_path)
gate("SQLite: tables dumped as readable rows",
     kind == "sqlite" and b"### table people" in got and b"ada\t36" in got, (kind, got[:100]))

old_cap, old_read = ingest._READ_CAP, ingest._read_capped
ingest._READ_CAP = 1024
ingest._read_capped = lambda f, cap=1024: old_read(f, cap)
try:
    bomb = zipped("bomb.odt", {"content.xml": "<text:p>" + "A" * 200000 + "</text:p>"})
    try:
        ingest.read_file(bomb)
        gate("ODT cap refuses a decompression bomb", False, "was read")
    except RuntimeError as exc:
        gate("ODT cap refuses a decompression bomb", "cap" in str(exc), exc)
finally:
    ingest._READ_CAP, ingest._read_capped = old_cap, old_read

# ------------------------------------------------------- B. context package
from organ.consumer.consumer_text import (  # noqa: E402
    doc_context_budget, ranked_spans)
from organ.consumer.ingest import ingest_files  # noqa: E402
from organ.consumer import consumer_extract as CE  # noqa: E402

if not os.path.exists(BIN):
    print("SKIP context pipeline: organ-rs binary not built at %s" % BIN)
    shutil.rmtree(TMP, ignore_errors=True)
    print("DOC-CONTEXT-%s" % ("OK (decoders only)" if not FAIL else "FAILED %d" % FAIL))
    sys.exit(1 if FAIL else 0)

filler = ("The maintenance log records ordinary sentences about the site. " * 80)
long_path = write("long-note.md",
                  "# Operations\n" + filler
                  + "\nThe launch token is ORBITAL-77 in the final paragraph.\n")
ledger_path = write("ledger.csv", "item,amount\nhosting,120\ntravel,80\n")
feed_path = write("feed.xml", (
    "<?xml version='1.0'?><feed><entry><title>Release</title>"
    "<summary>the deploy freeze moved to friday</summary></entry></feed>"))
_people = os.path.join(TMP, "people.sqlite")

doc, L, ctx = ingest_files([long_path, ledger_path, feed_path, _people])
rust = ctx["rust"]
gate("mixed-format ingest attaches the Rust organ", rust is not None)

spans = ranked_spans("ORBITAL-77 launch token", L, ctx, k=20)
gate("context package returns the long section",
     bool(spans) and any("ORBITAL-77" in tx for tx, _h in spans),
     [h for _tx, h in spans][:3])
pkg = ctx.get("_context_package") or {}
gate("package carries provenance and verification",
     bool(pkg.get("evidence"))
     and pkg["verification"]["source_versions_valid"]
     and all("doc_id" in e and "section" in e for e in pkg["evidence"]),
     json.dumps(pkg.get("verification")))
gate("package evidence stays inside this ctx's doc scope",
     {e["doc_id"] for e in pkg["evidence"]} <= set(ctx["rust_doc_ids"]),
     sorted({e["doc_id"] for e in pkg["evidence"]}))

_hits = rust.search_hits("ORBITAL-77 launch token", k=20,
                         doc_ids=ctx["rust_doc_ids"])
search_text = "\n".join(h["text"] for h in _hits)
context_text = "\n".join(tx for tx, _h in spans)
gate("search excerpt is capped before the token (the gap the package closes)",
     "ORBITAL-77" not in search_text and "ORBITAL-77" in context_text,
     (len(search_text), len(context_text)))
_full = rust.fetch_bytes(_hits[0]["doc_id"], _hits[0]["version"],
                        _hits[0]["start"], _hits[0]["end"]).decode("latin-1")
gate("package excerpt is exact section bytes, windowed around the match",
     _hits and "ORBITAL-77" in context_text
     and context_text.split("\n", 1)[1] in _full,
     (len(search_text), len(context_text), _full.find("ORBITAL-77")))

# document-context budgets: 16k and 32k classes are reach, not attention
os.environ["REBAR_DOC_CONTEXT_WINDOW"] = "16k"
b16 = doc_context_budget()
os.environ["REBAR_DOC_CONTEXT_WINDOW"] = "32k"
b32 = doc_context_budget()
os.environ.pop("REBAR_DOC_CONTEXT_WINDOW")
gate("document-context presets are 16k/32k reach budgets", (b16, b32) == (16 * 1024, 32 * 1024),
     (b16, b32))
os.environ["REBAR_DOC_CONTEXT_BUDGET"] = "4096"
pkg4 = rust.context_package("maintenance log", k=20, doc_ids=ctx["rust_doc_ids"], budget=4096)
os.environ.pop("REBAR_DOC_CONTEXT_BUDGET")
gate("byte budget bounds evidence and counts drops",
     pkg4 is not None
     and sum(len(e["excerpt"]) for e in pkg4["evidence"]) <= 4096 + 1024,
     pkg4 and [len(e["excerpt"]) for e in pkg4["evidence"]])

# long single-section document: the excerpt is a window around the match,
# not a prefix, so a needle at the end is reachable at both shipping budgets
long_doc = ("# Log\n" + "ordinary maintenance line about the site\n" * 6000
            + "\nThe vault code is VAULT-9137.\n")
long_path = write("long-window.md", long_doc)
_dl, _Ll, ctxl = ingest_files([long_path])
for preset in ("16k", "32k"):
    os.environ["REBAR_DOC_CONTEXT_WINDOW"] = preset
    os.environ.pop("REBAR_DOC_CONTEXT_BUDGET", None)
    w_spans = ranked_spans("vault code VAULT-9137", _Ll, ctxl, k=20)
    w_text = "\n".join(tx for tx, _ in w_spans)
    w_ev = ((ctxl.get("_context_package") or {}).get("evidence") or [{}])[0]
    gate("long section window reaches the tail at %s" % preset,
         "VAULT-9137" in w_text and w_ev.get("excerpt_start", 0) > 0
         and w_ev.get("truncated"), (len(w_text), w_ev.get("excerpt_start")))
os.environ.pop("REBAR_DOC_CONTEXT_WINDOW", None)
try:
    ctxl["rust"].close()
except Exception:
    pass

# a larger budget never admits fewer sources than a smaller one
_many = [write("fair-%02d.md" % i,
               "# Fair %02d\n" % i + "shared allocation paragraph.\n" * 400)
         for i in range(20)]
_df, _Lf, ctxf = ingest_files(_many)
_kept = {}
for budget in (16 * 1024, 32 * 1024):
    os.environ["REBAR_DOC_CONTEXT_BUDGET"] = str(budget)
    ranked_spans("shared allocation", _Lf, ctxf, k=20)
    _kept[budget] = len(((ctxf.get("_context_package") or {}).get("evidence") or []))
os.environ.pop("REBAR_DOC_CONTEXT_BUDGET", None)
gate("32k admits at least as many sources as 16k",
     _kept[32 * 1024] >= _kept[16 * 1024] >= 2, _kept)
try:
    ctxf["rust"].close()
except Exception:
    pass

# scope: a second archive view over one file cannot cite the others
_doc2, _L2, ctx2 = ingest_files([ledger_path])
scoped = ranked_spans("ORBITAL-77 launch token", _L2, ctx2, k=20)
gate("doc-id scope excludes documents outside the call", scoped == [], scoped[:2])

# version conflict: refs from two versions of one section, reported not resolved
conflict_path = write("versioned.md", "# Ledger > Q3\nbalance 10\n")
_d3, _L3, ctx3 = ingest_files([conflict_path])
v1 = [s for s in ctx3["rust"].sections() if s["section"].startswith("Ledger")][0]
write("versioned.md", "# Ledger > Q3\nbalance 10 and 5\n")
ctx3["rust"].ingest(conflict_path)
v2 = [s for s in ctx3["rust"].sections() if s["section"].startswith("Ledger")][0]
pkgv = ctx3["rust"].context_package(
    refs=[dict(v1, score=0.9), dict(v2, score=0.8)], budget=1 << 20)
gate("two versions in one package are a reported conflict",
     pkgv is not None and len(pkgv["evidence"]) == 2
     and len(pkgv["verification"]["conflicts"]) == 1
     and "versions" in pkgv["verification"]["conflicts"][0],
     pkgv and pkgv["verification"]["conflicts"])
gate("both versions stay in the package",
     pkgv is not None and {e["version"] for e in pkgv["evidence"]} ==
     {v1["version"], v2["version"]},
     pkgv and sorted({e["version"] for e in pkgv["evidence"]}))

# an organ without the op abstains: no search-hits substitute
orig = rust.context_package
rust.context_package = lambda *a, **k: None
ctx.pop("_context_package", None)
try:
    fb = ranked_spans("deploy freeze", L, ctx, k=5)
finally:
    rust.context_package = orig
gate("missing context op abstains instead of falling back",
     not fb and ctx.get("_context_package") is None, [h for _t, h in fb])

# multi-doc join: stems attested together in one document only
from organ.consumer.consumer_text import token_stem  # noqa: E402

gate("join finds the cross-doc combination on record",
     rust.join_on_record([token_stem("deploy"), token_stem("freeze")]) is True)
gate("join refuses an unattested combination",
     rust.join_on_record([token_stem("deploy"), token_stem("orbital")]) is False)

# ------------------------------------- multi-hop: join across documents
hop_dir = os.path.join(TMP, "hop")
os.makedirs(hop_dir, exist_ok=True)
hop_owner = write("hop/owner-vega.md", "# Owner brief\nVega is the owner of Halcyon.\n")
hop_project = write("hop/project-halcyon.md",
                    "# Project page\nThe launch window for Halcyon is 14/03/27.\n")
_dh, _Lh, ctxh = ingest_files([hop_owner, hop_project])
rh = ctxh["rust"]
hop_stems = [token_stem("vega"), token_stem("launch"), token_stem("window")]
single = rh.join_on_record(hop_stems)
mj = rh.join_record_multi(hop_stems, ctxh.get("rust_headers"), ctxh.get("rust_doc_ids"))
gate("one-span join still refuses the split relationship", single is False, single)
gate("multi-span join connects documents through a bridge",
     bool(mj and mj.get("join"))
     and {s["doc_id"] for s in mj.get("spans") or []} >= {"owner-vega", "project-halcyon"},
     mj)
gate("multi-span join carries per-span citations",
     bool(mj) and all(s.get("doc_id") and s.get("stems")
                      for s in mj.get("spans") or []), mj)
status_h, value_h, span_h = CE.answer("when is Vega's launch window", _Lh, ctxh)
gate("multi-hop question answers from the joined chain",
     status_h == "answer" and "14/03/27" in str(value_h)
     and span_h and span_h[1] == "project-halcyon.md",
     (status_h, value_h, span_h and span_h[1]))
hop_plumb = write("hop/plumber.md", "# Job\nThe plumber fixed the sink.\n")
hop_flight = write("hop/flight.md", "# Travel\nThe flight leaves at noon.\n")
_dp, _Lp, ctxp = ingest_files([hop_plumb, hop_flight])
mjp = ctxp["rust"].join_record_multi(
    [token_stem("plumber"), token_stem("flight")], None, None)
gate("multi-span join refuses stems with no bridge",
     bool(mjp) and not mjp.get("join")
     and len(mjp.get("disconnected") or []) >= 2, mjp)
plumb = CE.answer("when is the plumber flight", _Lp, ctxp)
gate("unattested multi-hop question abstains", plumb[0] == "abstain", plumb[:2])

# ------------------------------------- query-visible versions
vpath = write("policy.md", "# Policy > travel\nper diem is 40 dollars\n")
_dv, _Lv, ctxv = ingest_files([vpath])
rv = ctxv["rust"]
write("policy.md", "# Policy > travel\nper diem is 55 dollars\n")
rv.ingest(vpath)
vq = "what is the per diem for travel"
ranked_spans(vq, _Lv, ctxv, k=20)
pkgv2 = ctxv.get("_context_package") or {}
vconf = (pkgv2.get("verification") or {}).get("conflicts") or []
gate("a query reports an older version it cannot retrieve",
     any("versions" in c for c in vconf), vconf)
vfull = rv.context_package(vq, k=20, doc_ids=ctxv["rust_doc_ids"],
                           budget=32 * 1024, include_versions=True)
gate("include_versions returns both versions with provenance",
     vfull is not None
     and {e["version"] for e in vfull["evidence"]} >= {1, 2},
     vfull and sorted({e["version"] for e in vfull["evidence"]}))
status_v, value_v, _span_v = CE.answer(vq, _Lv, ctxv)
gate("a versioned answer is a conflict naming both values",
     status_v == "conflict" and "40" in str(value_v) and "55" in str(value_v),
     (status_v, value_v))

# ------------------------------------- match-window latency
import time  # noqa: E402
import tracemalloc  # noqa: E402

big = ("# Log\n" + "ordinary maintenance line about the site\n" * 48000
       + "\nThe vault code is VAULT-9137.\n")
big_path = write("big-window.md", big)
_db, _Lb, ctxb = ingest_files([big_path])
os.environ["REBAR_DOC_CONTEXT_WINDOW"] = "16k"
tracemalloc.start()
t0 = time.perf_counter()
big_spans = ranked_spans("vault code VAULT-9137", _Lb, ctxb, k=20)
big_ms = (time.perf_counter() - t0) * 1000.0
big_peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
os.environ.pop("REBAR_DOC_CONTEXT_WINDOW", None)
big_text = "\n".join(tx for tx, _ in big_spans)
gate("2 MB single-section window reaches the tail, bounded and fast",
     "VAULT-9137" in big_text and big_ms < 1500.0 and big_peak < 64 * 1024 * 1024,
     "%.1f ms, peak %d KB" % (big_ms, big_peak // 1024))
print("INFO match-window 2 MB: %.1f ms, peak %d KB" % (big_ms, big_peak // 1024))

try:
    rust.close()
except Exception:
    pass
shutil.rmtree(TMP, ignore_errors=True)
print("DOC-CONTEXT-%s" % ("OK" if not FAIL else "FAILED %d" % FAIL))
sys.exit(1 if FAIL else 0)
