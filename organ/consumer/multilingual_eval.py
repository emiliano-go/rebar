#!/usr/bin/env python3
"""Multilingual retrieval evaluation for the organ.

Runs a small, general corpus of Spanish/English (plus French, German,
Portuguese, mixed-language, unicode, date/number and code documents)
through the real `rebar-organ` binary and reports recall@k and MRR for
same-language and cross-language queries.

The corpus is data, not a lookup table: the harness only uses each
query's `gold` document id to score the ranking the engine produced. No
keyword in the corpus is special-cased by the engine.

Usage:
    python3 organ/consumer/multilingual_eval.py [--k 10] [--json OUT]
        [--before PATH] [--filter TAG] [--binary PATH] [--keep]

REBAR_ORGAN_RS_BIN selects the binary (default: the repo build output).
The archive lives under TMPDIR and is removed unless --keep.
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CORPUS = os.path.join(HERE, "multilingual_eval_corpus.json")


def binary_path(explicit=None):
    if explicit:
        return explicit
    env = os.environ.get("REBAR_ORGAN_RS_BIN")
    if env:
        return env
    return os.path.join(ROOT, "organ-rs", "target", "release", "rebar-organ")


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def build_archive(binary, corpus, workdir):
    archive = os.path.join(workdir, "archive")
    docs_dir = os.path.join(workdir, "docs")
    os.makedirs(docs_dir, exist_ok=True)
    run([binary, "init", archive, "--shards", "4"])
    paths = []
    for doc in corpus["docs"]:
        p = os.path.join(docs_dir, doc["id"] + ".md")
        with open(p, "w", encoding="utf-8") as f:
            f.write(doc["text"])
        paths.append(p)
    # one ingest call: the archive opens once and the shard routing sees
    # the whole collection, which is how a real workspace is indexed.
    run([binary, "ingest", archive] + paths)
    return archive


def search(binary, archive, query, k):
    t0 = time.perf_counter()
    r = run([binary, "search", archive, query, "--k", str(k), "--json"])
    elapsed = time.perf_counter() - t0
    try:
        hits = json.loads(r.stdout)
    except json.JSONDecodeError:
        hits = []
    return hits, elapsed


def first_rank(ids, gold):
    for i, d in enumerate(ids):
        if d == gold:
            return i + 1
    return None


def answer_hit(hits, must):
    """Rank of the first hit whose text carries one of the answer terms."""
    if not must:
        return None
    for i, h in enumerate(hits):
        text = h.get("text") or ""
        if any(m in text for m in must):
            return i + 1
    return None


def evaluate(binary, corpus, k=10, keep=False, workdir=None, verbose=True):
    own = workdir is None
    if own:
        workdir = tempfile.mkdtemp(prefix="org_ml_eval_")
    try:
        archive = build_archive(binary, corpus, workdir)
        rows = []
        for item in corpus["queries"]:
            hits, secs = search(binary, archive, item["q"], k)
            ids = [h.get("doc_id") for h in hits]
            rank = first_rank(ids, item["gold"])
            acceptable = [item["gold"]] + list(item.get("also") or [])
            ranks = [r for r in (first_rank(ids, d) for d in acceptable) if r]
            rank_any = min(ranks) if ranks else None
            rows.append({
                "q": item["q"], "lang": item.get("lang", ""),
                "gold": item["gold"], "tags": item.get("tags", []),
                "also": item.get("also") or [],
                "rank": rank, "rank_any": rank_any,
                "has_must": bool(item.get("must")),
                "answer": answer_hit(hits, item.get("must")),
                "ids": ids, "seconds": secs,
            })
        summary = summarize(rows, k)
        if verbose:
            print_report(summary, k)
        return {"rows": rows, "summary": summary, "k": k,
                "workdir": workdir if keep else None}
    finally:
        if own and not keep:
            shutil.rmtree(workdir, ignore_errors=True)


def _metrics(rows, k):
    rr = [1.0 / r["rank"] if r["rank"] else 0.0 for r in rows]
    rra = [1.0 / r["rank_any"] if r["rank_any"] else 0.0 for r in rows]
    must_rows = [r for r in rows if r.get("has_must")]

    def frac(items, pred):
        return sum(1 for r in items if pred(r)) / len(items) if items else 0.0
    return {
        "n": len(rows),
        "r1": frac(rows, lambda r: r["rank"] == 1),
        "r5": frac(rows, lambda r: r["rank"] and r["rank"] <= 5),
        "r10": frac(rows, lambda r: r["rank"] and r["rank"] <= k),
        "mrr": sum(rr) / len(rr) if rr else 0.0,
        "r1_any": frac(rows, lambda r: r["rank_any"] == 1),
        "r5_any": frac(rows, lambda r: r["rank_any"] and r["rank_any"] <= 5),
        "mrr_any": sum(rra) / len(rra) if rra else 0.0,
        "ans1": frac(must_rows, lambda r: r.get("answer") == 1),
        "ans5": frac(must_rows, lambda r: r.get("answer") and r["answer"] <= 5),
        "miss": sum(1 for r in rows if not r["rank"]),
        "miss_any": sum(1 for r in rows if not r["rank_any"]),
        "ms": 1000.0 * statistics.median([r["seconds"] for r in rows]) if rows else 0.0,
    }


def summarize(rows, k):
    out = {"all": _metrics(rows, k), "by_tag": {}, "by_lang": {},
           "by_pair": {
               "paired": _metrics([r for r in rows if r.get("also")], k),
               "solo": _metrics([r for r in rows if not r.get("also")], k),
           }}
    tags = sorted({t for r in rows for t in r["tags"]})
    for t in tags:
        sub = [r for r in rows if t in r["tags"]]
        out["by_tag"][t] = _metrics(sub, k)
    for lang in sorted({r["lang"] for r in rows if r["lang"]}):
        sub = [r for r in rows if r["lang"] == lang]
        out["by_lang"][lang] = _metrics(sub, k)
    return out


def print_report(summary, k):
    def line(name, m):
        print("%-22s n=%-3d R@1=%.3f R@5=%.3f R@%d=%.3f MRR=%.3f miss=%-2d "
              "| any R@1=%.3f R@5=%.3f MRR=%.3f | ans@1=%.3f ans@5=%.3f %6.1f ms"
              % (name, m["n"], m["r1"], m["r5"], k, m["r10"], m["mrr"],
                 m["miss"], m["r1_any"], m["r5_any"], m["mrr_any"],
                 m["ans1"], m["ans5"], m["ms"]))
    line("ALL", summary["all"])
    for name, m in summary["by_pair"].items():
        line("pair:" + name, m)
    for name, m in summary["by_tag"].items():
        line("tag:" + name, m)
    for name, m in summary["by_lang"].items():
        line("lang:" + name, m)


def diff(before, after):
    """Per-group metric deltas, before -> after."""
    groups = set(before["summary"]["by_tag"]) | set(after["summary"]["by_tag"])
    out = {}
    for g in sorted(groups):
        b = before["summary"]["by_tag"].get(g)
        a = after["summary"]["by_tag"].get(g)
        if not b or not a:
            continue
        out[g] = {key: round(a[key] - b[key], 4)
                  for key in ("r1", "r5", "r10", "mrr", "r1_any", "r5_any",
                              "mrr_any", "ans1", "ans5")}
    out["all"] = {key: round(after["summary"]["all"][key] - before["summary"]["all"][key], 4)
                  for key in ("r1", "r5", "r10", "mrr", "r1_any", "r5_any",
                              "mrr_any", "ans1", "ans5")}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--before", help="earlier --json output to diff against")
    ap.add_argument("--filter", action="append", default=[],
                    help="only queries carrying this tag (repeatable)")
    ap.add_argument("--binary")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--corpus", default=CORPUS)
    a = ap.parse_args(argv)
    binary = binary_path(a.binary)
    if not os.path.exists(binary):
        print("SKIP: rebar-organ binary not found at %s (set REBAR_ORGAN_RS_BIN)" % binary)
        return 0
    with open(a.corpus, encoding="utf-8") as f:
        corpus = json.load(f)
    if a.filter:
        corpus = dict(corpus)
        corpus["queries"] = [q for q in corpus["queries"]
                             if any(t in q.get("tags", []) for t in a.filter)]
    result = evaluate(binary, corpus, k=a.k, keep=a.keep)
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print("wrote", a.json_out)
    if a.before:
        with open(a.before, encoding="utf-8") as f:
            before = json.load(f)
        print("\ndelta before -> after (positive is better):")
        for g, d in diff(before, result).items():
            print("%-22s %s" % (g, " ".join("%s=%+.3f" % (k, v) for k, v in d.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
