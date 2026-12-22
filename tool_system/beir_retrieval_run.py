#!/usr/bin/env python3
"""BEIR / MTEB-retrieval subsets scored against Rebar's own retrieval organ.

Why this file exists
--------------------
The popular retrieval leaderboard (MTEB's ``Retrieval`` task group) is BEIR.
Rebar cannot be an entry in most MTEB groups - it does not embed text into a
vector space - but its organ *is* a retriever (BM25, exact, field, date and
byte-trigram channels fused by RRF), and retrieval is scored by ranking, not
by generation.  So this runs the BEIR protocol unchanged - same corpus,
queries and qrels - with the organ as the retriever.

Protocol
--------
* Documents are ingested into one fresh organ archive per task, one file per
  corpus id named ``<id>.txt`` holding ``title + "\\n" + text``, so the organ's
  document id is the BEIR corpus id.
* Each query is one ``rebar-organ search <archive> <query> --k K --json``
  call.  Spans are deduplicated by document id keeping the best score, and
  documents are ranked by that score.
* Metrics are the standard BEIR ones: nDCG@10 (the headline MTEB number),
  Recall@10/100 and MRR@10, computed with graded relevance from qrels.
* ``--baselines`` adds the BM25 nDCG@10 numbers published with BEIR for the
  same task, so a lexical organ is compared to a lexical baseline, not to a
  dense retriever.

This is an adapted run, stated as such: Rebar is not a dense encoder, so its
numbers belong beside BM25-style baselines, not beside embedding models.

Run:
  python3 tool_system/beir_retrieval_run.py --task scifact --limit 20
  python3 tool_system/beir_retrieval_run.py --task scifact --task nfcorpus
  python3 tool_system/beir_retrieval_run.py --task scifact --k 50 --out r.json
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.environ.get("BEIR_DATA", "/data/agent-work/tmp/datasets")
WORK = os.environ.get("BEIR_WORK", "/data/agent-work/tmp/beir_work")
ORGAN = os.environ.get("REBAR_ORGAN_RS_BIN") or os.path.join(
    os.environ.get("CARGO_TARGET_DIR", os.path.join(ROOT, "target")),
    "release", "rebar-organ")
ZIP_URL = ("https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/"
           "datasets/%s.zip")
# nDCG@10 for BM25 on the BEIR test split, from Thakur et al. 2021
# (https://github.com/beir-cellar/beir, "BM25" column of the BEIR table).
BM25_NDCG10 = {"scifact": 0.665, "nfcorpus": 0.325,
               "fiqa": 0.236, "arguana": 0.315}


def ensure_task(task):
    """Unzipped task directory, downloading the official archive if needed."""
    base = os.path.join(DATA, task)
    if os.path.isdir(base):
        return base
    os.makedirs(DATA, exist_ok=True)
    zpath = os.path.join(DATA, task + ".zip")
    if not os.path.exists(zpath):
        import urllib.request
        print("downloading", ZIP_URL % task)
        urllib.request.urlretrieve(ZIP_URL % task, zpath)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(DATA)
    return base


def jsonl(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def read_qrels(path):
    qrels = {}
    with open(path, encoding="utf-8") as fh:
        next(fh, None)  # header: query-id corpus-id score
        for line in fh:
            parts = line.split()
            if len(parts) < 3:
                continue
            q, d, s = parts[0], parts[1], int(float(parts[2]))
            qrels.setdefault(q, {})[d] = s
    return qrels


def organ(*args, **kw):
    return subprocess.run([ORGAN] + list(args), capture_output=True,
                          text=True, timeout=kw.get("timeout", 600))


def build_archive(task_dir, archive, docs_dir, chunk=500):
    """Ingest the corpus once; returns the number of documents ingested."""
    if os.path.isdir(archive):
        stats = organ("stats", archive)
        m = re.search(r"documents=(\d+)", stats.stdout or "")
        if m and int(m.group(1)) > 0:
            print("archive already holds %s documents: %s"
                  % (m.group(1), archive))
            return int(m.group(1))
    shutil.rmtree(docs_dir, ignore_errors=True)
    os.makedirs(docs_dir)
    n = 0
    for doc in jsonl(os.path.join(task_dir, "corpus.jsonl")):
        text = "%s\n%s" % (doc.get("title") or "", doc.get("text") or "")
        with open(os.path.join(docs_dir, str(doc["_id"]) + ".txt"), "w",
                  encoding="utf-8") as fh:
            fh.write(text)
        n += 1
    os.makedirs(os.path.dirname(archive) or ".", exist_ok=True)
    r = organ("init", archive)
    if r.returncode != 0:
        raise SystemExit("organ init failed: %s" % (r.stderr or r.stdout))
    names = sorted(os.listdir(docs_dir))
    for i in range(0, len(names), chunk):
        batch = [os.path.join(docs_dir, x) for x in names[i:i + chunk]]
        r = organ("ingest", archive, *batch, timeout=1800)
        if r.returncode != 0:
            raise SystemExit("organ ingest failed at %d: %s"
                             % (i, r.stderr or r.stdout[-800:]))
    return n


def search(archive, query, k):
    r = organ("search", archive, query, "--k", str(k), "--json")
    if r.returncode != 0:
        return [], (r.stderr or r.stdout or "").strip()[-300:]
    try:
        hits = json.loads(r.stdout or "[]")
    except json.JSONDecodeError:
        return [], "unparseable search output"
    best = {}
    for h in hits:
        d = h.get("doc_id")
        s = float(h.get("score") or 0.0)
        if d is not None and s > best.get(d, -math.inf):
            best[d] = s
    return [d for d, _ in sorted(best.items(), key=lambda kv: -kv[1])], None

def ndcg(ranked, rel, k=10):
    dcg = 0.0
    for i, d in enumerate(ranked[:k]):
        g = rel.get(d, 0)
        if g:
            dcg += (2 ** g - 1) / math.log2(i + 2)
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2)
               for i, g in enumerate(ideal) if g)
    return dcg / idcg if idcg else 0.0


def recall(ranked, rel, k):
    total = sum(1 for g in rel.values() if g > 0)
    if not total:
        return 0.0
    return sum(1 for d in ranked[:k] if rel.get(d, 0) > 0) / total


def mrr(ranked, rel, k=10):
    for i, d in enumerate(ranked[:k]):
        if rel.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def run_task(task, k=100, limit=0, out=None):
    task_dir = ensure_task(task)
    archive = os.path.join(WORK, task, "archive")
    docs_dir = os.path.join(WORK, task, "docs")
    n_docs = build_archive(task_dir, archive, docs_dir)
    queries = list(jsonl(os.path.join(task_dir, "queries.jsonl")))
    qrels_path = os.path.join(task_dir, "qrels", "test.tsv")
    if not os.path.exists(qrels_path):
        qrels_path = os.path.join(task_dir, "qrels", "dev.tsv")
    qrels = read_qrels(qrels_path)
    # The organ stores document ids lowercased (BEIR's NFCorpus ids are
    # "MED-10" while the archive says "med-10"), so both sides of the
    # comparison are folded to lower case; BEIR ids are unique that way.
    qrels = {q: {d.lower(): s for d, s in rel.items()}
             for q, rel in qrels.items()}
    queries = [q for q in queries if str(q["_id"]) in qrels]
    if limit:
        queries = queries[:limit]
    rows, errors, lat = [], 0, []
    t0 = time.time()
    for i, q in enumerate(queries):
        q0 = time.perf_counter()
        ranked, err = search(archive, q["text"], k)
        lat.append((time.perf_counter() - q0) * 1000.0)
        ranked = [str(d).lower() for d in ranked]
        if err:
            errors += 1
        rel = qrels[str(q["_id"])]
        rows.append({"qid": str(q["_id"]), "query": q["text"],
                     "n_rel": sum(1 for g in rel.values() if g > 0),
                     "ndcg10": ndcg(ranked, rel, 10),
                     "r10": recall(ranked, rel, 10),
                     "r100": recall(ranked, rel, 100),
                     "mrr10": mrr(ranked, rel, 10),
                     "top": ranked[:10], "error": err})
    n = len(rows) or 1
    ordered = sorted(lat) if lat else [0.0]
    p50 = ordered[min(len(ordered) - 1, int(round(0.50 * (len(ordered) - 1))))]
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    summary = {
        "task": task, "documents": n_docs, "queries": len(rows),
        "k": k, "errors": errors,
        "ndcg10": sum(r["ndcg10"] for r in rows) / n,
        "recall10": sum(r["r10"] for r in rows) / n,
        "recall100": sum(r["r100"] for r in rows) / n,
        "mrr10": sum(r["mrr10"] for r in rows) / n,
        "latency_ms": {"p50": round(p50, 3), "p95": round(p95, 3),
                       "mean": round(sum(lat) / len(lat), 3) if lat else 0.0},
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("BEIR %-8s docs=%-6d queries=%-4d nDCG@10 %.4f  R@10 %.4f  "
          "R@100 %.4f  MRR@10 %.4f  p50=%.2fms p95=%.2fms  errors=%d  %.1fs"
          % (task, n_docs, len(rows), summary["ndcg10"], summary["recall10"],
             summary["recall100"], summary["mrr10"], p50, p95, errors,
             summary["elapsed_s"]))
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            json.dump({"summary": summary, "rows": rows}, fh, indent=1)
        print("wrote", out)
    return summary, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", action="append", default=None,
                    help="BEIR task name (repeatable); default scifact")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="first N queries")
    ap.add_argument("--out", default=None)
    ap.add_argument("--baselines", action="store_true",
                    help="print the published BM25 nDCG@10 beside the result")
    args = ap.parse_args(argv)
    tasks = args.task or ["scifact"]
    for task in tasks:
        out = args.out
        if out and len(tasks) > 1:
            stem, ext = os.path.splitext(out)
            out = "%s-%s%s" % (stem, task, ext or ".json")
        summary, _ = run_task(task, k=args.k, limit=args.limit, out=out)
        if args.baselines and task in BM25_NDCG10:
            print("  published BM25 nDCG@10 for %s: %.3f (delta %+.4f)"
                  % (task, BM25_NDCG10[task],
                     summary["ndcg10"] - BM25_NDCG10[task]))
    print("BEIR-RUN-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
