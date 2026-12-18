#!/usr/bin/env python3
"""Retrieval quality probe: recall@1/@5, precision@5, MRR@10, search latency.

Three corpora, each deterministic:

  glossary  42 documents built from this checkout's own glossary entries
            (docs/reference/glossary.md, first 42 terms sorted), one doc per
            term, every doc sharing one boilerplate paragraph so the corpus has
            real lexical overlap. Query: "what is <term>?" - gold is the doc
            that defines it.
  join      the 200-note / 1400-section corpus from perf/bench_join.py.
            Query: the note's topic words plus its id - gold is that note.
  live      an existing organ archive (read-only). Query: a section heading,
            sampled deterministically - gold is the document holding it.
            A heading-phrase query is a self-retrieval probe, not a user
            question set; it measures whether the lexical channels rank the
            owning document, nothing about intent.

Run from a checkout with the organ importable:

    TMPDIR=/data/agent-work/tmp .venv/bin/python perf/bench_quality.py \
        --corpora glossary,join --work /data/agent-work/tmp/quality \
        --json-out /data/agent-work/tmp/quality.json
    TMPDIR=/data/agent-work/tmp .venv/bin/python perf/bench_quality.py \
        --corpora live --archive /data/agent-work/tmp/live-organ

Numbers are machine- and corpus-specific.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time

BOILER = ("Retention policy: the archive keeps every version, the manifest is "
          "rewritten on ingest and the shard sidecar is validated on open. "
          "Ask the operator before deleting anything.")


def pct(values, q):
    xs = sorted(values)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else 0.0


def eval_cases(organ, cases, k=10):
    """cases: [(query, gold_doc_id)]. Returns quality + latency."""
    ranks, lat = [], []
    for q, gold in cases:
        t0 = time.perf_counter()
        hits = organ.search_hits(q, k=k)
        lat.append((time.perf_counter() - t0) * 1000.0)
        docs = [h["doc_id"] for h in hits]
        ranks.append(next((i for i, d in enumerate(docs) if d == gold), None))
    n = len(cases)
    found = [r for r in ranks if r is not None]
    return {
        "n": n,
        "recall@1": round(sum(1 for r in ranks if r == 0) / n, 4),
        "recall@5": round(sum(1 for r in ranks if r is not None and r < 5) / n, 4),
        "precision@5": round(sum(1 for r in ranks if r is not None and r < 5) / (5.0 * n), 4),
        "mrr@10": round(sum(1.0 / (r + 1) for r in found) / n, 4),
        "miss": n - len(found),
        "search_ms": {"p50": round(statistics.median(lat), 3),
                      "p95": round(pct(lat, 0.95), 3)},
    }


def glossary_corpus(root):
    """42 (term, definition) pairs from the checkout's glossary, sorted."""
    path = os.path.join(root, "docs", "reference", "glossary.md")
    text = open(path, encoding="utf-8").read()
    pairs = re.findall(r"^\*\*([^*]+)\*\*:\s*(.+)$", text, re.M)
    seen, out = set(), []
    for term, definition in pairs:
        term = term.strip()
        if term in seen:
            continue
        seen.add(term)
        out.append((term, definition.strip()))
    out.sort()
    return out[:42]


def build_glossary_docs(folder, pairs):
    os.makedirs(folder, exist_ok=True)
    for i, (term, definition) in enumerate(pairs):
        body = ["# %s" % term.title(), "", definition, "", BOILER, "",
                "See also: %s." % pairs[(i + 1) % len(pairs)][0]]
        with open(os.path.join(folder, "entry_%02d.md" % i), "w", encoding="utf-8") as fh:
            fh.write("\n".join(body) + "\n")
    return [("what is %s?" % term, "entry_%02d" % i)
            for i, (term, _d) in enumerate(pairs)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd(), help="checkout to measure")
    ap.add_argument("--corpora", default="glossary,join",
                    help="comma list of glossary, join, live")
    ap.add_argument("--work", default=os.path.join(
        os.environ.get("TMPDIR", "/tmp"), "rebar-bench-quality"))
    ap.add_argument("--archive", default="", help="existing archive for --corpora live")
    ap.add_argument("--live-queries", type=int, default=200)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    for p in (root, os.path.join(root, "model"), os.path.join(root, "organ"),
              os.path.join(root, "organ", "consumer")):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("REBAR_ORGAN_RS_BIN",
                          os.path.join(root, "organ-rs", "target", "release", "rebar-organ"))
    os.environ["REBAR_TOTEM"] = "0"
    want = [c.strip() for c in args.corpora.split(",") if c.strip()]
    out = {"root": root, "corpora": {}}

    import ingest
    from rust_organ import RustOrgan

    if "glossary" in want:
        folder = os.path.join(args.work, "glossary")
        archive = os.path.join(args.work, "glossary-archive")
        os.environ["REBAR_ORGAN_RS_ARCHIVE"] = archive
        pairs = glossary_corpus(root)
        cases = build_glossary_docs(folder, pairs)
        paths = sorted(os.path.join(folder, n) for n in os.listdir(folder))
        t0 = time.perf_counter()
        _doc, _L, ctx = ingest.ingest_files(paths)
        ingest_ms = (time.perf_counter() - t0) * 1000.0
        res = eval_cases(ctx["rust"], cases)
        res["ingest_ms"] = round(ingest_ms, 1)
        res["docs"] = len(pairs)
        out["corpora"]["glossary"] = res

    if "join" in want:
        sys.path.insert(0, os.path.join(root, "perf"))
        import bench_join
        folder = os.path.join(args.work, "join-docs")
        archive = os.path.join(args.work, "join-archive")
        os.environ["REBAR_ORGAN_RS_ARCHIVE"] = archive
        bench_join.build_corpus(folder, 200)
        paths = sorted(os.path.join(folder, n) for n in os.listdir(folder))
        t0 = time.perf_counter()
        _doc, _L, ctx = ingest.ingest_files(paths)
        ingest_ms = (time.perf_counter() - t0) * 1000.0
        topics = [("supplier", "delivery", "penalty clause", "warehouse"),
                  ("invoice", "reconciliation", "audit", "payment"),
                  ("maintenance", "schedule", "spare parts", "downtime"),
                  ("shipping", "carrier", "lead time", "customs"),
                  ("payroll", "overtime", "timesheet", "approval"),
                  ("inventory", "stock level", "reorder point", "shrinkage"),
                  ("customer", "escalation", "refund", "warranty"),
                  ("security", "badge access", "incident", "rotation")]
        cases = [("%s %s note %04d" % (topics[i % 8][0], topics[i % 8][3], i),
                  "note_%04d" % i) for i in range(200)]
        res = eval_cases(ctx["rust"], cases)
        res["ingest_ms"] = round(ingest_ms, 1)
        res["docs"] = 200
        out["corpora"]["join"] = res

    if "live" in want:
        if not args.archive:
            raise SystemExit("--archive is required for the live corpus")
        organ = RustOrgan(os.environ["REBAR_ORGAN_RS_BIN"], args.archive)
        secs = organ.sections()
        step = max(1, len(secs) // args.live_queries)
        cases = []
        for i in range(0, len(secs), step):
            s = secs[i]
            head = s["section"].split(">")[-1].strip()
            if len(head) < 3:
                continue
            # A heading alone is ambiguous (hundreds of docs share
            # "Overview"); add distinctive body words so the probe asks for
            # this passage, not for every section named like it.
            try:
                body = organ.fetch_bytes(s["doc_id"], s["version"],
                                         s["start"], s["end"]).decode("latin-1", "replace")
            except Exception:
                body = ""
            words, seen = [], set()
            for w in re.findall(r"[A-Za-z]{5,}", body.lower()):
                if w in seen:
                    continue
                seen.add(w)
                words.append(w)
                if len(words) >= 6:
                    break
            cases.append((head + " " + " ".join(words), s["doc_id"]))
            if len(cases) >= args.live_queries:
                break
        res = eval_cases(organ, cases)
        res["docs"] = len({s["doc_id"] for s in secs})
        res["sections"] = len(secs)
        out["corpora"]["live"] = res

    print(json.dumps(out, indent=2, sort_keys=True))
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(out, fh, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
