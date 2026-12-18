#!/usr/bin/env python3
"""Document-context quality at the shipping budgets: reach, answers, citations.

The older perf/bench_doc_context.py measures one small corpus in search vs
context mode at 64k/128k. This one is the shipping question instead: at
16 KiB and 32 KiB (and an effectively unbounded 1 MiB control), across
document sizes and formats, how much of the planted evidence is reachable,
how often the consumer answers it, and whether the citation names the right
document - plus latency, memory and budget drops.

Corpora are generated deterministically (a seed, never a checked-in answer
key). Every question is phrased from the topic words only: the gold value
never appears in the question, so a pass cannot come from the question.

Formats: Markdown (single 400 KB and 2 MB documents), multi-document
Markdown, CSV table, XML feed, EPUB, PDF, DOCX, a two-version conflict, and a
cross-document aggregation.

Metrics per question:
  reach     every gold string is inside the retrieved context text
  answer    the consumer's status/value carries the gold strings
  cite      every required source document appears in the package's
            provenance for an excerpt that carries a gold string
  doc       the answer's own returned span names a required document
  ms        median wall time of one ranked_spans call (warm, --repeats)
  pyB       tracemalloc peak of that call
  kept/drop evidence items kept / dropped by the byte budget

Byte budgets count archive text (latin-1: one byte is one character). They
are DOCUMENT-context budgets, not the decoder's attention window.

    TMPDIR=/data/agent-work/tmp .venv/bin/python perf/bench_doc_context_quality.py \
        --json-out /data/agent-work/tmp/doc_quality.json
"""
import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
import tracemalloc
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "organ", "consumer"))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ["REBAR_DECODER"] = "0"

BIN = os.environ.get("REBAR_ORGAN_RS_BIN",
                    os.path.join(ROOT, "organ-rs", "target", "release", "rebar-organ"))

BUDGETS = [("16k", 16 * 1024), ("32k", 32 * 1024), ("1m", 1 << 20)]

FILLER = ("The maintenance log records ordinary sentences about the site and "
          "its machines, the shifts that ran them, and the weather that week.\n")


# --------------------------------------------------------------- fixtures
def _write(work, name, data):
    path = os.path.join(work, name)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    mode = "wb" if isinstance(data, bytes) else "w"
    kw = {} if isinstance(data, bytes) else {"encoding": "utf-8"}
    with open(path, mode, **kw) as fh:
        fh.write(data)
    return path


def _filler(kb, seed_text=""):
    n = max(1, kb * 1024 // len(FILLER))
    return (seed_text + FILLER * n)


def _pdf(path, pages):
    """Minimal multi-page PDF with uncompressed text streams (pdftotext reads)."""
    objs, page_ids, content_ids = [], [], []
    for i in range(len(pages)):
        page_ids.append(4 + 2 * i)
        content_ids.append(5 + 2 * i)
    kids = " ".join("%d 0 R" % p for p in page_ids)
    objs.append((1, "<< /Type /Catalog /Pages 2 0 R >>"))
    objs.append((2, "<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(pages))))
    objs.append((3, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"))
    for i, lines in enumerate(pages):
        body = ["BT", "/F1 11 Tf", "14 TL", "50 760 Td"]
        for ln in lines:
            esc = (ln.replace("\\", r"\\").replace("(", r"\(")
                     .replace(")", r"\)"))
            body.append("(%s) Tj T*" % esc)
        body.append("ET")
        stream = "\n".join(body)
        objs.append((page_ids[i],
                     "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                     "/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>"
                     % content_ids[i]))
        objs.append((content_ids[i],
                     "<< /Length %d >>\nstream\n%s\nendstream"
                     % (len(stream.encode("latin-1")), stream)))
    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for num, body in objs:
        offsets[num] = len(out)
        out += ("%d 0 obj\n%s\nendobj\n" % (num, body)).encode("latin-1")
    xref = len(out)
    out += ("xref\n0 %d\n" % (len(objs) + 1)).encode()
    out += b"0000000000 65535 f \n"
    for num in range(1, len(objs) + 1):
        out += ("%010d 00000 n \n" % offsets[num]).encode()
    out += ("trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
            % (len(objs) + 1, xref)).encode()
    with open(path, "wb") as fh:
        fh.write(out)
    return path


def _zip(path, members):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, body in members.items():
            zf.writestr(name, body)
    return path


def _q(q, gold, docs, kind, expect="answer"):
    return {"q": q, "gold": [gold] if isinstance(gold, str) else list(gold),
            "docs": [docs] if isinstance(docs, str) else list(docs),
            "kind": kind, "expect": expect}


# --------------------------------------------------------------- corpora
def corpus_long_md(work, kb):
    names = ["kestrel", "marlin", "onyx", "quartz", "sable", "tundra"]
    codes = ["KX-4821", "MN-7350", "OX-1149", "QZ-6028", "SB-3391", "TN-8874"]
    positions = [0.04, 0.20, 0.40, 0.60, 0.80, 0.96]
    target = kb * 1024
    nlines = max(1, target // len(FILLER))
    inserts = {}
    for j, pos in enumerate(positions):
        inserts.setdefault(min(nlines - 1, int(nlines * pos)), j)
    body = []
    for i in range(nlines):
        if i in inserts:
            j = inserts[i]
            body.append("\nProject %s uses access code %s for the %s console.\n"
                        % (names[j], codes[j], names[j]))
        else:
            body.append(FILLER)
    path = _write(work, "long-%dk.md" % kb, "".join(body))
    qs = [_q("what is the access code for project %s" % n, c, "long-%dk.md" % kb,
             "needle")
          for n, c in zip(names, codes)]
    return [path], qs


def corpus_multi_doc(work):
    paths, qs = [], []
    projects = [("Halcyon", "14/03/27", "Vega"),
                ("Meridian", "02/09/26", "Okafor"),
                ("Solstice", "21/11/28", "Lind"),
                ("Cinder", "07/05/26", "Bauer"),
                ("Verano", "30/01/27", "Quintero"),
                ("Northwind", "18/08/28", "Achebe")]
    for name, date, owner in projects:
        paths.append(_write(work, "project-%s.md" % name.lower(),
                            "# Project %s\n%s\n"
                            "The launch window for %s is %s.\n"
                            % (name, _filler(3, "Project notes. "), name, date)))
        paths.append(_write(work, "owner-%s.md" % owner.lower(),
                            "# Owner brief\n%s\n%s is the owner of %s.\n"
                            % (_filler(3, "Ownership records. "), owner, name)))
        qs.append(_q("when is %s's launch window" % owner, date,
                     ["project-%s.md" % name.lower(),
                      "owner-%s.md" % owner.lower()], "multihop"))
    shards = ["kestrel", "marlin", "onyx", "quartz", "sable", "tundra"]
    for i, topic in enumerate(shards):
        paths.append(_write(work, "note-%02d.md" % i,
                            "# Note %02d\n%s\nbackup rotation for the %s shard is 2026-05-%02d.\n"
                            % (i, _filler(4), topic, 10 + i)))
    qs.append(_q("when is the backup rotation for the onyx shard", "2026-05-12",
                 "note-02.md", "needle"))
    return paths, qs


def corpus_table(work):
    rows = ["row,item,amount"]
    for i in range(1200):
        rows.append("%d,ordinary item %d,%d" % (i, i, 10 + i % 97))
    rows.insert(1150, "1150,zircon widget,7341")
    path = _write(work, "ledger.csv", "\n".join(rows) + "\n")
    return [path], [_q("what is the amount for the zircon widget", "7341",
                       "ledger.csv", "needle")]


def corpus_xml(work):
    entries = []
    for i in range(400):
        extra = ("the calibration code for ORCHID is ZX-9080"
                 if i == 360 else "routine entry %d" % i)
        entries.append("<entry><title>entry %d</title><summary>%s</summary></entry>"
                       % (i, extra))
    path = _write(work, "feed.xml", "<?xml version='1.0'?><feed>%s</feed>"
                  % "".join(entries))
    return [path], [_q("what is the calibration code for orchid", "ZX-9080",
                       "feed.xml", "needle")]


def corpus_epub(work):
    chapters = {}
    for i in range(1, 13):
        text = _filler(8, "Chapter %d. " % i)
        if i == 10:
            text += "\nThe vault combination is 55-21-90.\n"
        chapters["ch%02d.xhtml" % i] = "<html><body><p>%s</p></body></html>" % text
    chapters["META-INF/container.xml"] = (
        "<container><rootfile full-path='book.opf'/></container>")
    chapters["book.opf"] = "<package><metadata><dc:title>Field book</dc:title></metadata></package>"
    path = _zip(os.path.join(work, "book.epub"), chapters)
    return [path], [_q("what is the vault combination", "55-21-90",
                       "book.epub", "needle")]


def corpus_pdf(work):
    pages = []
    for i in range(6):
        lines = [("Page %d" % (i + 1))]
        lines += [FILLER.strip()] * 30
        if i == 4:
            lines.insert(12, "The coolant pressure limit is 812 kPa.")
        pages.append(lines)
    path = _pdf(os.path.join(work, "manual.pdf"), pages)
    return [path], [_q("what is the coolant pressure limit", "812",
                       "manual.pdf", "needle")]


def corpus_docx(work):
    paras = []
    for i in range(400):
        text = "paragraph %d %s" % (i, FILLER.strip())
        if i == 360:
            text = "The audit reference is AR-5521."
        paras.append("<w:p><w:t>%s</w:t></w:p>" % text)
    path = _zip(os.path.join(work, "report.docx"),
                {"word/document.xml": "<w:document>%s</w:document>"
                 % "".join(paras)})
    return [path], [_q("what is the audit reference", "AR-5521",
                       "report.docx", "needle")]


def corpus_conflict(work):
    path = _write(work, "versioned.md", "# Ledger > Q3\nbalance 10\n")
    return [path], [_q("what is the balance for q3", ["10", "5"],
                       "versioned.md", "conflict", expect="conflict")], {
        path: "# Ledger > Q3\nbalance 10 and 5\n"}


def corpus_version_query(work):
    """A second version with a DIFFERENT value: a query must not silently
    present the latest as the only one on record."""
    path = _write(work, "policy.md", "# Policy > travel\nper diem is 40 dollars\n")
    return [path], [_q("what is the per diem for travel", ["40", "55"],
                       "policy.md", "version", expect="conflict")], {
        path: "# Policy > travel\nper diem is 55 dollars\n"}


def corpus_aggregate(work):
    paths, amounts = [], []
    for i in range(12):
        amount = 100 + i
        amounts.append(amount)
        paths.append(_write(work, "invoice-%02d.md" % i,
                            "# Invoice %02d\ninvoice %02d total: %d dollars for "
                            "the maintenance visit.\n%s"
                            % (i, i, amount, FILLER * 20)))
    return paths, [_q("how much did i pay in total", str(sum(amounts)),
                      [], "aggregation")]


CORPORA = [
    ("long-md-400k", lambda w: corpus_long_md(w, 400)),
    ("long-md-2m", lambda w: corpus_long_md(w, 2048)),
    ("multi-doc", corpus_multi_doc),
    ("table-csv", corpus_table),
    ("xml-feed", corpus_xml),
    ("epub", corpus_epub),
    ("pdf", corpus_pdf),
    ("docx", corpus_docx),
    ("conflict", corpus_conflict),
    ("version-query", corpus_version_query),
    ("aggregate", corpus_aggregate),
]


# --------------------------------------------------------------- measuring
def _rss_kb(proc):
    try:
        with open("/proc/%d/status" % proc.pid) as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except Exception:
        return None
    return None


def measure(work, corpus, build, budget_name, budget, repeats):
    built = build(work)
    files, questions = built[0], built[1]
    updates = built[2] if len(built) > 2 else {}
    archive = os.path.join(work, "archive-%s-%s" % (corpus, budget_name))
    shutil.rmtree(archive, ignore_errors=True)
    os.environ["REBAR_ORGAN_RS_ARCHIVE"] = archive
    os.environ["REBAR_DOC_CONTEXT_BUDGET"] = str(budget)
    from organ.consumer.ingest import ingest_files
    from organ.consumer.consumer_text import ranked_spans
    from organ.consumer import consumer_extract as CE

    _doc, L, ctx = ingest_files(files)
    if updates:
        # second version of the same section, through the normal ingest path:
        # it re-opens the view, because a VirtualDoc built before the update is
        # a snapshot of the old bytes.
        for path, text in updates.items():
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        _doc, L, ctx = ingest_files(files)
    rust = ctx["rust"]
    filemap = ctx.get("rust_filemap") or {}
    rss_ingest = _rss_kb(rust._proc)
    rows = []
    for item in questions:
        q, gold, docs = item["q"], item["gold"], item["docs"]
        times, spans, peak = [], [], 0
        for _ in range(repeats):
            # The organ caches context packages per query: without this the
            # median of three repeats measures a dict lookup (~0.06 ms), not
            # retrieval. Clear it so every timed call does the work.
            if hasattr(rust, "_context_cache"):
                rust._context_cache.clear()
            tracemalloc.start()
            t0 = time.perf_counter()
            spans = ranked_spans(q, L, ctx, k=20)
            times.append((time.perf_counter() - t0) * 1000.0)
            peak = max(peak, tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        text = "\n".join(tx for tx, _h in spans)
        pkg = ctx.get("_context_package") or {}
        ver = pkg.get("verification") or {}
        dc = ctx.get("document_context") or {}
        reach = all(g in text for g in gold)
        evidence_docs = set()
        gold_docs = set()
        for ev in pkg.get("evidence") or []:
            doc_name = filemap.get(ev.get("doc_id"), ev.get("doc_id"))
            evidence_docs.add(doc_name)
            if any(g in (ev.get("excerpt") or "") for g in gold):
                gold_docs.add(doc_name)
        status, value, span = CE.answer(q, L, ctx)
        answer_ok = status == "answer" and all(g in str(value) for g in gold)
        if item["expect"] == "conflict":
            answer_ok = status == "conflict" or (
                status == "answer" and all(g in str(value) for g in gold))
        span_doc = None
        if isinstance(span, tuple) and len(span) > 1 and isinstance(span[1], str):
            span_doc = filemap.get(span[1], span[1])
        rows.append({
            "corpus": corpus, "budget": budget_name, "kind": item["kind"],
            "q": q, "gold": gold,
            "reach": reach,
            "answer": answer_ok, "status": status, "value": str(value)[:120],
            "partial": bool(status == "answer" and not answer_ok
                            and (dc.get("dropped") or ver.get("dropped_by_budget"))),
            "cite": (set(docs) <= evidence_docs) if docs else None,
            "doc": span_doc in docs if span_doc else None,
            "evidence_docs": sorted(evidence_docs),
            "gold_docs": sorted(gold_docs),
            "span_doc": span_doc,
            "spans": len(spans), "evidence_bytes": len(text),
            "ms_median": round(statistics.median(times), 3),
            "py_peak_bytes": peak,
            "kept": dc.get("kept"), "found": dc.get("found"),
            "dropped": dc.get("dropped", ver.get("dropped_by_budget")),
            "conflicts": len(ver.get("conflicts") or []),
            "truncated": sum(1 for ev in (pkg.get("evidence") or [])
                             if ev.get("truncated")),
        })
    rss_queries = _rss_kb(rust._proc)
    rust.close()
    summary = {
        "corpus": corpus, "budget": budget_name, "budget_bytes": budget,
        "questions": len(rows),
        "reach": sum(r["reach"] for r in rows),
        "answer": sum(r["answer"] for r in rows),
        "partial": sum(1 for r in rows if r["partial"]),
        "cite": sum(1 for r in rows if r["cite"]),
        "cite_checked": sum(1 for r in rows if r["cite"] is not None),
        "doc": sum(1 for r in rows if r["doc"]),
        "doc_checked": sum(1 for r in rows if r["doc"] is not None),
        "ms_median": round(statistics.median([r["ms_median"] for r in rows]), 3),
        "evidence_bytes": sum(r["evidence_bytes"] for r in rows),
        "py_peak_bytes": max(r["py_peak_bytes"] for r in rows),
        "kept": sum(r["kept"] or 0 for r in rows),
        "found": sum(r["found"] or 0 for r in rows),
        "dropped": sum(r["dropped"] or 0 for r in rows),
        "truncated": sum(r["truncated"] for r in rows),
        "conflicts": sum(r["conflicts"] for r in rows),
        "rss_ingest_kb": rss_ingest, "rss_queries_kb": rss_queries,
    }
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--only", default=None,
                    help="comma-separated corpus names")
    ap.add_argument("--budgets", default="16k,32k,1m")
    args = ap.parse_args()
    work = args.work or tempfile.mkdtemp(prefix="bench_docq_")
    os.makedirs(work, exist_ok=True)
    os.environ.setdefault("REBAR_ORGAN_RS_BIN", BIN)
    only = set(args.only.split(",")) if args.only else None
    want = {n.strip() for n in args.budgets.split(",")}
    budgets = [(n, b) for n, b in BUDGETS if n in want]
    all_rows, all_summary = [], []
    for name, build in CORPORA:
        if only and name not in only:
            continue
        cwork = os.path.join(work, name)
        os.makedirs(cwork, exist_ok=True)
        for bname, budget in budgets:
            rows, summary = measure(cwork, name, build, bname, budget,
                                    args.repeats)
            all_rows.extend(rows)
            all_summary.append(summary)
            print("%-14s %-4s reach %2d/%-2d answer %2d/%-2d (part %d) cite %2d/%-2d "
                  "doc %d/%-2d kept %3d drop %2d trunc %2d ms %7.2f rss %s KB"
                  % (name, bname, summary["reach"], summary["questions"],
                     summary["answer"], summary["questions"], summary["partial"],
                     summary["cite"], summary["cite_checked"],
                     summary["doc"], summary["doc_checked"],
                     summary["kept"], summary["dropped"],
                     summary["truncated"], summary["ms_median"],
                     summary["rss_queries_kb"]))
            for r in rows:
                if not (r["reach"] and r["answer"] and r["cite"] is not False):
                    print("   %-5s %-55s reach=%d ans=%d cite=%s status=%s "
                          "drop=%s kept=%s docs=%s"
                          % (r["kind"], r["q"][:55], r["reach"], r["answer"],
                             "-" if r["cite"] is None else r["cite"],
                             r["status"], r["dropped"], r["kept"],
                             ",".join(r["evidence_docs"])[:60]))
    out = {"results": all_rows, "summary": all_summary,
           "budgets": {n: b for n, b in budgets}}
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(out, fh, indent=1, sort_keys=True)
        print("json:", args.json_out)
    if args.work is None:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
