#!/usr/bin/env python3
"""Document-context reach measured: search excerpt vs Rust context package.

Builds a deterministic mixed-format corpus (Markdown with a long section, CSV,
XML, SQLite, short notes), ingests it once per mode through the real Rust organ,
and for every planted question records:

  - reach:    is the gold fact inside the retrieved span text?
  - answer:   does the consumer's answer value carry the gold fact?
  - latency:  median wall time of ranked_spans (warm, 5 runs)
  - memory:   tracemalloc peak of ranked_spans, and evidence bytes returned
  - traffic:  daemon calls and fetched bytes during one answer() turn

Modes:
  search   raw search hits (the pre-change path: 2000-char excerpts)
  context  the Rust context package (exact bytes under a document-context budget)

16k/32k document-context windows are reach budgets in bytes of archive text
(latin-1: byte == character); they are NOT the decoder's attention window.

    TMPDIR=/data/agent-work/tmp .venv/bin/python perf/bench_doc_context.py \
        --json-out /data/agent-work/tmp/doc_context.json
"""
import argparse
import json
import os
import shutil
import sqlite3
import statistics
import sys
import tempfile
import time
import tracemalloc
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ["REBAR_DECODER"] = "0"

BIN = os.environ.get("REBAR_ORGAN_RS_BIN",
                    os.path.join(ROOT, "organ-rs", "target", "release", "rebar-organ"))


def build_corpus(work):
    files = []
    long = ["# Operations\n"]
    long.append("The maintenance log records ordinary sentences about the site. " * 90)
    long.append("\nThe launch token is ORBITAL-77 in the final paragraph.\n")
    files.append(("long-note.md", "".join(long).encode()))
    files.append(("ledger.csv", b"item,amount\nhosting,120\ntravel,80\n"))
    files.append(("feed.xml", (
        "<?xml version='1.0'?><feed><entry><title>Release</title>"
        "<summary>the deploy freeze moved to friday</summary></entry></feed>").encode()))
    # Fewer docs than k=20 on purpose: at the k boundary an equal-score tie can
    # flip which document makes the cut (a pre-existing search-order effect),
    # which would make the before/after evidence bytes noisy for reasons that
    # are not the context package. Keeping every doc inside k measures reach.
    for i in range(12):
        files.append(("note-%02d.md" % i, (
            "# Note %02d\nbackup rotation for shard %02d is tuesday.\n" % (i, i)).encode()))
    out = []
    for name, data in files:
        p = os.path.join(work, name)
        with open(p, "wb") as fh:
            fh.write(data)
        out.append(p)
    db = os.path.join(work, "people.sqlite")
    con = sqlite3.connect(db)
    con.execute("create table people(name text, age integer)")
    con.executemany("insert into people values (?, ?)", [("ada", 36), ("bob", 41)])
    con.commit()
    con.close()
    out.append(db)
    return out


QUESTIONS = [
    ("what is the launch token", "ORBITAL-77"),
    ("when did the deploy freeze move", "friday"),
    ("how much did i pay for hosting", "120"),
    ("what is ada age", "36"),
    ("what does the maintenance log record", "maintenance"),
]


def run_mode(paths, mode, budget, repeats):
    if budget:
        os.environ["REBAR_DOC_CONTEXT_BUDGET"] = str(budget)
    os.environ["REBAR_ORGAN_RS_ARCHIVE"] = os.path.join(
        os.environ["_BENCH_WORK"], "organ")
    from organ.consumer.ingest import ingest_files
    from organ.consumer import consumer_extract as CE
    from organ.consumer.consumer_text import ranked_spans

    _doc, L, ctx = ingest_files(paths)
    rust = ctx["rust"]
    if mode == "search":
        filemap = ctx.get("rust_filemap") or {}

        def retrieve(q):
            return [("### %s (text)\n" % filemap.get(h["doc_id"], h["doc_id"])
                     + h["text"], filemap.get(h["doc_id"], h["doc_id"]))
                    for h in rust.search_hits(q, k=20,
                                              doc_ids=ctx.get("rust_doc_ids"))]
    else:
        def retrieve(q):
            return ranked_spans(q, L, ctx, k=20)
    calls = {"n": 0}
    fetched = {"n": 0, "bytes": 0}
    orig_call, orig_fetch = rust._call, rust.fetch_bytes

    def counted_call(obj):
        calls["n"] += 1
        return orig_call(obj)

    def counted_fetch(doc_id, version, start, end):
        fetched["n"] += 1
        fetched["bytes"] += max(0, end - start)
        return orig_fetch(doc_id, version, start, end)

    rust._call, rust.fetch_bytes = counted_call, counted_fetch
    def rss_kb():
        try:
            with open("/proc/%d/status" % rust._proc.pid) as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1])
        except Exception:
            return None
        return None

    rss_ingest = rss_kb()
    rows = []
    for q, gold in QUESTIONS:
        times = []
        spans = []
        peak = 0
        for _ in range(repeats):
            tracemalloc.start()
            t0 = time.perf_counter()
            spans = retrieve(q)
            times.append((time.perf_counter() - t0) * 1000.0)
            peak = max(peak, tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        text = "\n".join(tx for tx, _h in spans)
        pkg = ctx.get("_context_package") or {}
        calls["n"] = fetched["n"] = fetched["bytes"] = 0
        status, value, _span = CE.answer(q, L, ctx)
        rows.append({
            "q": q, "gold": gold,
            "reach": gold in text,
            "answer": status == "answer" and gold in str(value),
            "status": status,
            "spans": len(spans),
            "evidence_bytes": len(text),
            "ms_median": round(statistics.median(times), 3),
            "py_peak_bytes": peak,
            "daemon_calls": calls["n"],
            "fetch_calls": fetched["n"],
            "fetch_bytes": fetched["bytes"],
            "dropped_by_budget": (pkg.get("verification") or {}).get("dropped_by_budget"),
        })
    rss_queries = rss_kb()
    pkg = (ctx.get("_context_package") or {})
    doc_cache = ctx["doc"].cache_info()
    rust._call, rust.fetch_bytes = orig_call, orig_fetch
    rust.close()
    return {
        "mode": mode,
        "budget": budget,
        "doc_context_budget": budget,
        "verification": pkg.get("verification"),
        "daemon_rss_kb_after_ingest": rss_ingest,
        "daemon_rss_kb_after_queries": rss_queries,
        "doc_cache": doc_cache,
        "rows": rows,
        "reach": sum(r["reach"] for r in rows),
        "answer": sum(r["answer"] for r in rows),
        "ms_median": round(statistics.median([r["ms_median"] for r in rows]), 3),
        "evidence_bytes": sum(r["evidence_bytes"] for r in rows),
        "py_peak_bytes": max(r["py_peak_bytes"] for r in rows),
        "fetch_calls": sum(r["fetch_calls"] for r in rows),
        "fetch_bytes": sum(r["fetch_bytes"] for r in rows),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    work = args.work or tempfile.mkdtemp(prefix="bench_doc_context_")
    os.makedirs(work, exist_ok=True)
    os.environ["_BENCH_WORK"] = work
    os.environ.setdefault("REBAR_ORGAN_RS_BIN", BIN)
    paths = build_corpus(work)
    results = []
    for mode, budget in (("search", None), ("context", 64 * 1024),
                         ("context", 128 * 1024)):
        results.append(run_mode(paths, mode, budget, args.repeats))
    print("%-8s %-7s %5s %6s %8s %10s %6s %9s %8s %8s" % (
        "mode", "budget", "reach", "answer", "ms/query", "evidenceB", "fetch", "fetchB",
        "rssInKB", "rssQKB"))
    for r in results:
        print("%-8s %-7s %2d/%-2d %4d/%-2d %8.3f %10d %6d %9d %8s %8s" % (
            r["mode"], r["budget"] or "-", r["reach"], len(QUESTIONS),
            r["answer"], len(QUESTIONS), r["ms_median"], r["evidence_bytes"],
            r["fetch_calls"], r["fetch_bytes"],
            r["daemon_rss_kb_after_ingest"], r["daemon_rss_kb_after_queries"]))
    out = {"corpus_docs": len(paths), "questions": len(QUESTIONS),
           "results": results}
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(out, fh, indent=1, sort_keys=True)
        print("json:", args.json_out)
    if args.work is None:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
