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
* Queries go through one long-lived ``rebar-organ serve`` daemon per task by
  default, so a query's latency is search-only: the archive is loaded once
  and ``load_ms`` reports that cost separately.  ``--engine cli`` keeps the
  old one-process-per-query path, where the number includes process start
  and archive load.  Spans are deduplicated by document id keeping the best
  score, and documents are ranked by that score.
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
  python3 tool_system/beir_retrieval_run.py --task fiqa --engine cli

Organ tuning is the organ's own environment (see organ-rs/src/retrieval.rs):
``ORG_GLOBAL_FUSION`` (global BM25 score fusion across shards instead of
per-shard RRF rank deltas), ``ORG_VARIANTS`` (auto|on|off query-side
cross-lingual variants), ``ORG_BM25_B``, ``ORG_BM25_K1``, ``ORG_EXPAND``.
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


class Daemon:
    """One long-lived ``rebar-organ serve`` per archive.

    The archive is opened once (that time is ``load_s``), then each request
    is one JSON line in and one out, so the per-query latency measured here
    is search-only: no process spawn and no sidecar load.
    """

    def __init__(self, binary, archive):
        self.binary = binary
        self.archive = archive
        self.proc = None
        self.caps = frozenset()
        self.load_s = 0.0

    def start(self):
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            [self.binary, "serve", self.archive],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1)
        hello = self._request({"op": "ping"})
        self.caps = frozenset(hello.get("ops") or ())
        self.load_s = time.perf_counter() - t0
        return self

    def _request(self, obj):
        if self.proc is None:
            raise RuntimeError("daemon not started")
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("organ daemon closed")
        resp = json.loads(line)
        if isinstance(resp, dict) and "error" in resp:
            raise RuntimeError(str(resp["error"]))
        return resp

    def search(self, query, k):
        t0 = time.perf_counter()
        hits = self._request({"op": "search", "query": query, "k": k,
                              "no_text": True})
        return hits, (time.perf_counter() - t0) * 1000.0

    def search_batch(self, queries, k):
        t0 = time.perf_counter()
        lists = self._request({
            "op": "search_batch", "k": k, "no_text": True,
            "queries": [{"query": q, "k": k} for q in queries]})
        return lists, (time.perf_counter() - t0) * 1000.0

    def close(self):
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.proc = None


def build_archive(task_dir, archive, docs_dir, chunk=500, shards=None):
    """Ingest the corpus once; returns the number of documents ingested."""
    if os.path.isdir(archive):
        stats = organ("stats", archive)
        m = re.search(r"documents=(\d+)", stats.stdout or "")
        if m and int(m.group(1)) > 0:
            print("archive already holds %s documents: %s"
                  % (m.group(1), archive))
            return int(m.group(1))
    if shards == "auto":
        # Cross-shard rank compression is what global fusion fixes, so the
        # shard count is no longer a quality knob; keep it proportional to
        # the corpus instead of paying 16 shards for 3k documents.
        n_docs = sum(1 for _ in jsonl(os.path.join(task_dir, "corpus.jsonl")))
        shards = 1 if n_docs <= 20000 else (8 if n_docs <= 100000 else 16)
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
    init_args = ["init", archive]
    if shards:
        init_args += ["--shards", str(shards)]
    r = organ(*init_args)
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


def rank_hits(hits):
    """Document ids by best span score: spans of one document collapse."""
    best = {}
    for h in hits:
        d = h.get("doc_id")
        s = float(h.get("score") or 0.0)
        if d is not None and s > best.get(d, -math.inf):
            best[d] = s
    return [d for d, _ in sorted(best.items(), key=lambda kv: -kv[1])]


def search_cli(archive, query, k):
    r = organ("search", archive, query, "--k", str(k), "--json")
    if r.returncode != 0:
        return [], (r.stderr or r.stdout or "").strip()[-300:]
    try:
        hits = json.loads(r.stdout or "[]")
    except json.JSONDecodeError:
        return [], "unparseable search output"
    return rank_hits(hits), None


def percentiles(values):
    """p50/p95/mean of a latency list, with the harness's own convention."""
    if not values:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0}
    ordered = sorted(values)
    def at(p):
        return ordered[min(len(ordered) - 1,
                           int(round(p * (len(ordered) - 1))))]
    return {"p50": round(at(0.50), 3), "p95": round(at(0.95), 3),
            "mean": round(sum(values) / len(values), 3)}


def row_for(q, ranked, rel, err=None):
    return {"qid": str(q["_id"]), "query": q["text"],
            "n_rel": sum(1 for g in rel.values() if g > 0),
            "ndcg10": ndcg(ranked, rel, 10),
            "r10": recall(ranked, rel, 10),
            "r100": recall(ranked, rel, 100),
            "mrr10": mrr(ranked, rel, 10),
            "top": ranked[:10], "error": err}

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


def run_task(task, k=100, limit=0, out=None, engine="auto", batch=1,
             shards=None):
    task_dir = ensure_task(task)
    archive = os.path.join(WORK, task, "archive")
    docs_dir = os.path.join(WORK, task, "docs")
    n_docs = build_archive(task_dir, archive, docs_dir, shards=shards)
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
    daemon = None
    engine_used = "cli"
    load_ms = None
    if engine in ("auto", "daemon"):
        probe = Daemon(ORGAN, archive)
        try:
            daemon = probe.start()
            engine_used = "daemon"
            load_ms = daemon.load_s * 1000.0
        except Exception as exc:          # no binary, old binary, no serve
            probe.close()
            if engine == "daemon":
                raise
            print("daemon unavailable (%s); falling back to per-query CLI"
                  % exc)
    rows, errors, search_ms, query_ms = [], 0, [], []
    t0 = time.time()
    try:
        step = max(1, int(batch)) if daemon is not None else 1
        for i in range(0, len(queries), step):
            group = queries[i:i + step]
            if daemon is not None and step > 1:
                lists, elapsed = daemon.search_batch(
                    [q["text"] for q in group], k)
                query_ms.extend([elapsed / len(group)] * len(group))
                search_ms.extend([elapsed / len(group)] * len(group))
                for q, hits in zip(group, lists):
                    ranked = [str(d).lower() for d in rank_hits(hits)]
                    rows.append(row_for(q, ranked, qrels[str(q["_id"])]))
                continue
            for q in group:
                t1 = time.perf_counter()
                if daemon is not None:
                    hits, elapsed = daemon.search(q["text"], k)
                    ranked = [str(d).lower() for d in rank_hits(hits)]
                    err = None
                    search_ms.append(elapsed)
                else:
                    ranked, err = search_cli(archive, q["text"], k)
                    ranked = [str(d).lower() for d in ranked]
                query_ms.append((time.perf_counter() - t1) * 1000.0)
                if err:
                    errors += 1
                rows.append(row_for(q, ranked, qrels[str(q["_id"])], err))
    finally:
        if daemon is not None:
            daemon.close()
    n = len(rows) or 1
    # The CLI path cannot split process/archive load from search (each query
    # spawns a process), so its search number is the end-to-end one; the
    # daemon path reports both, and only its search_ms is search-only.
    search_lat = percentiles(search_ms or query_ms)
    query_lat = percentiles(query_ms)
    summary = {
        "task": task, "documents": n_docs, "queries": len(rows),
        "k": k, "errors": errors,
        # `engine` says how the numbers were produced; `load_ms` is the
        # archive open + daemon handshake (None when it cannot be split),
        # `search_ms` is search-only for the daemon and end-to-end for the
        # CLI, `query_ms` is always the full per-query wall time.
        "engine": engine_used,
        "batch": step if daemon is not None else 1,
        "load_ms": round(load_ms, 3) if load_ms is not None else None,
        "search_ms": search_lat,
        "query_ms": query_lat,
        "latency_ms": query_lat,
        "ndcg10": sum(r["ndcg10"] for r in rows) / n,
        "recall10": sum(r["r10"] for r in rows) / n,
        "recall100": sum(r["r100"] for r in rows) / n,
        "mrr10": sum(r["mrr10"] for r in rows) / n,
        "elapsed_s": round(time.time() - t0, 1),
    }
    load = "" if load_ms is None else "  load=%.1fms" % load_ms
    print("BEIR %-8s docs=%-6d queries=%-4d nDCG@10 %.4f  R@10 %.4f  "
          "R@100 %.4f  MRR@10 %.4f  search p50=%.2fms p95=%.2fms%s  "
          "engine=%s  errors=%d  %.1fs"
          % (task, n_docs, len(rows), summary["ndcg10"], summary["recall10"],
             summary["recall100"], summary["mrr10"], search_lat["p50"],
             search_lat["p95"], load, engine_used, errors,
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
    ap.add_argument("--engine", choices=("auto", "daemon", "cli"),
                    default="auto",
                    help="daemon (one long-lived server per task), cli "
                         "(one process per query), or auto")
    ap.add_argument("--batch", type=int, default=1,
                    help="queries per daemon round trip for latency "
                         "amortization (default 1: per-query round trips)")
    ap.add_argument("--shards", default="auto",
                    help="shard count for a freshly built archive, or "
                         "'auto' to scale with corpus size")
    ap.add_argument("--baselines", action="store_true",
                    help="print the published BM25 nDCG@10 beside the result")
    args = ap.parse_args(argv)
    tasks = args.task or ["scifact"]
    shards = None
    if args.shards == "auto":
        shards = "auto"
    elif args.shards:
        shards = int(args.shards)
    for task in tasks:
        out = args.out
        if out and len(tasks) > 1:
            stem, ext = os.path.splitext(out)
            out = "%s-%s%s" % (stem, task, ext or ".json")
        summary, _ = run_task(task, k=args.k, limit=args.limit, out=out,
                              engine=args.engine, batch=args.batch,
                              shards=shards)
        if args.baselines and task in BM25_NDCG10:
            print("  published BM25 nDCG@10 for %s: %.3f (delta %+.4f)"
                  % (task, BM25_NDCG10[task],
                     summary["ndcg10"] - BM25_NDCG10[task]))
    print("BEIR-RUN-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
