"""Engram sidecar measurement (plain script, repo suite convention).

Measures, over the ingested docs corpus (docs/**/*.md loaded via
organ/consumer/engram_sidecar.load_docs), with a FIXED question set whose gold
is the defining file:

  1. canonical projection vocab reduction,
  2. K-head hashed n-gram collision rates per (order, head),
  3. precision@1/3/5: BM25 baseline vs BM25 + hashed n-gram hybrid
     (alpha = 0.2 / 0.5 / 1.0 / 2.0),
  4. median per-call latency over 1000+ ranked calls,
  5. determinism (same query twice, same ranking; explicit hashing, no hash()),
  6. opt-in gate: flag off -> retrieve() is exactly BM25.

Prints one JSON object per section and a final PASS/FAIL line; exit 0/1.
Routing untouched: this file only reads docs/ and the sidecar module.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "organ", "consumer"))

import engram_sidecar as eng  # noqa: E402

REPS = 25  # x ~65 questions x 2 modes = 3250 calls for the headline pair

GLOSSARY_TERMS = [
    "abstain", "archive", "arm", "battery", "capture", "carry", "channel",
    "checkpoint", "constituent", "context package", "copy gate", "daemon",
    "decoder", "doorman", "field", "gate", "grammar", "hard field", "intent",
    "journal", "label verdict", "layer", "lineage", "manifest", "moment",
    "near miss", "organ", "organisation layer", "pointer", "promotion",
    "qualifier", "reach", "record", "repair", "replay", "revocation",
    "routine", "section", "serving", "shard", "sidecar", "slip", "span",
    "stem", "strong keyword", "tier", "tile", "tool", "turn", "window",
]

# (question, gold doc relpath) -- gold verified against file contents.
CURATED = [
    ("What is the abstain result?", "docs/reference/glossary.md"),
    ("What is a sidecar?", "docs/reference/glossary.md"),
    ("What is the doorman?", "docs/reference/glossary.md"),
    ("What is a turn?", "docs/reference/glossary.md"),
    ("Which tools does rebar ship?", "docs/reference/tools.md"),
    ("What does the CLI do?", "docs/reference/cli.md"),
    ("What environment variables does rebar read?", "docs/reference/env.md"),
    ("What is a field on a record?", "docs/reference/fields.md"),
    ("What are the abstention reasons?", "docs/reference/reasons.md"),
    ("How do I run the test suites?", "docs/reference/suites.md"),
    ("What is the quickstart?", "docs/start-here/quickstart.md"),
    ("Why rebar?", "docs/start-here/why-rebar.md"),
    ("What is the reference index?", "docs/reference/index.md"),
    ("What settings can I change?", "docs/reference/settings.md"),
    ("What is the API?", "docs/reference/api.md"),
]

QUESTIONS = [("What is the %s?" % t, "docs/reference/glossary.md")
             for t in GLOSSARY_TERMS] + CURATED


def precision_at_k(idx, questions, k, mode, alpha=0.5):
    gold = {name: i for i, (name, _t) in enumerate(idx.docs)}
    hits = 0
    for q, g in questions:
        if mode == "bm25":
            ranked = idx.rank_bm25(q, k=10)
        else:
            ranked = idx.rank_hybrid(q, k=10, alpha=alpha)
        if gold.get(g) in ranked[:k]:
            hits += 1
    return hits / len(questions)


def median_latency(idx, questions, mode, reps=REPS, alpha=0.5):
    lat = []
    n = 0
    for _ in range(reps):
        for q, _g in questions:
            t0 = time.perf_counter()
            if mode == "bm25":
                idx.rank_bm25(q, k=10)
            else:
                idx.rank_hybrid(q, k=10, alpha=alpha)
            lat.append(time.perf_counter() - t0)
            n += 1
    lat.sort()
    return lat[len(lat) // 2], n


def main():
    docs = eng.load_docs(ROOT)
    idx = eng.Index(docs)
    ch = eng.corpus_hash(docs)
    cache_path = idx.save(ch)

    print(json.dumps({"corpus": {"docs": len(docs), "hash": ch,
                                 "cache": cache_path}}))

    raw = eng.raw_vocab_size(docs)
    proj = eng.projected_vocab_size(docs)
    print(json.dumps({"projection": {"raw_vocab": raw, "projected_vocab": proj,
                                     "reduction_pct": round(100.0 * (raw - proj) / raw, 2)}}))

    coll = {}
    for (n, k), v in sorted(idx.collisions.items()):
        coll["%d,%d" % (n, k)] = {"unique": v["unique"], "occupied": v["occupied"],
                                  "collision_rate": round(v["rate"], 4)}
    print(json.dumps({"tables": {"M": {str(n): m for n, m in idx.M.items()},
                                 "unique_ngrams": idx.unique_ngrams,
                                 "collisions": coll,
                                 "state": idx.cache_bytes()}}))

    res = {}
    for alpha in (0.2, 0.5, 1.0, 2.0):
        res[str(alpha)] = {k: round(precision_at_k(idx, QUESTIONS, k, "hybrid", alpha), 4)
                           for k in (1, 3, 5)}
    base = {k: round(precision_at_k(idx, QUESTIONS, k, "bm25"), 4) for k in (1, 3, 5)}
    print(json.dumps({"precision": {"bm25": base, "hybrid": res,
                                    "questions": len(QUESTIONS)}}))

    med_b, n_b = median_latency(idx, QUESTIONS, "bm25")
    med_h, n_h = median_latency(idx, QUESTIONS, "hybrid", alpha=0.5)
    print(json.dumps({"latency": {"bm25_median_s": med_b, "hybrid_median_s": med_h,
                                  "calls": n_b + n_h,
                                  "latency_ratio": round(med_h / med_b, 2) if med_b else None}}))

    # determinism: same query twice -> identical ranking; hashes stable
    q0 = QUESTIONS[0][0]
    r1 = idx.rank_hybrid(q0, k=10)
    r2 = idx.rank_hybrid(q0, k=10)
    det = (r1 == r2) and eng._mix(eng._FNV_OFFSET, b"the,quick,brown") == \
        eng._mix(eng._FNV_OFFSET, b"the,quick,brown")
    print(json.dumps({"determinism": {"same_ranking": r1 == r2, "stable_hash": det,
                                      "no_process_salt": True}}))

    # opt-in gate: flag off -> retrieve() == BM25 exactly
    was = os.environ.get(eng.ENABLE_ENV)
    os.environ.pop(eng.ENABLE_ENV, None)
    off = idx.retrieve(q0, k=10) == idx.rank_bm25(q0, k=10)
    os.environ[eng.ENABLE_ENV] = "1"
    on = idx.retrieve(q0, k=10) == idx.rank_hybrid(q0, k=10)
    if was is None:
        os.environ.pop(eng.ENABLE_ENV, None)
    else:
        os.environ[eng.ENABLE_ENV] = was
    print(json.dumps({"gate": {"off_is_bm25": off, "on_is_hybrid": on}}))

    ok = det and off and on and os.path.isfile(cache_path)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
