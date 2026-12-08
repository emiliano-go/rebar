"""Milestone item 1: independent retrieval evaluation on EXTERNALLY authored documents
and queries (review 3, 'do not rely only on self-generated data').

Data: BEIR NFCorpus (public.ukp.informatik.tu-darmstadt.de) - 3633 medical abstracts,
323 test queries written by strangers, graded relevance judgments. Nothing here is
authored by the controller's author: the corpus is PubMed abstracts, the queries are
nutritionfacts.org video titles (PLAIN-*) and expert keyword queries, the judgments are
UMLS-based assessors.

Two systems on the same data, to isolate the tile choice (not just the corpus):
  A. the shipped retrieval graft: BM25 LexicalIndex over 1024-byte tiles of the
     concatenated corpus, docs padded to whole tiles (the ingest lesson), tiles mapped
     back to docs, suffix-expanded queries (expand=True, the consumer config).
  B. a plain full-document BM25 over the same docs (reference: what a standard search
     engine would do with the same content).

Metrics: recall@5/@10/@100 (BEIR-style, all non-zero qrels rows count as relevant) and
hit@k (fraction of queries with at least one relevant doc in top-k - the useful-answer
framing). Latency p50/p95/p99 per query recorded for the resource audit (item 4).

No guards are involved (pure retrieval); nothing here touches the controller.
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lexical_index import LexicalIndex

BASE = os.path.join(HERE, "_paper", "beir_nfcorpus", "nfcorpus")
TILE = 1024

def load():
    docs = [json.loads(l) for l in open(os.path.join(BASE, "corpus.jsonl"))]
    qmap = {json.loads(l)["_id"]: json.loads(l)["text"]
            for l in open(os.path.join(BASE, "queries.jsonl"))}
    qrels = {}
    for line in open(os.path.join(BASE, "qrels", "test.tsv")).read().strip().split("\n")[1:]:
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            qrels.setdefault(parts[0], set()).add(parts[1])
    return docs, qmap, qrels

def build_archive(docs):
    """Concatenate docs as '### title\ntext' chunks, each padded to whole tiles so the
    tile->doc map is exact (a doc smaller than a tile would otherwise share its tile)."""
    parts, spans, doc_ids, off = [], [], [], 0
    for d in docs:
        chunk = ("### %s\n%s\n" % (d["title"], d["text"])).encode("utf-8", "ignore")
        chunk += b"\n" * ((-len(chunk)) % TILE)
        spans.append((off, off + len(chunk), d["_id"]))
        doc_ids.append(d["_id"])
        parts.append(chunk)
        off += len(chunk)
    return b"".join(parts), spans, doc_ids

def tiles_to_docs(tiles, span_of_tile):
    # span_of_tile values are already doc IDs, not indices
    seen, out = set(), []
    for t in tiles:
        d = span_of_tile.get(t)
        if d is not None and d not in seen:
            seen.add(d)
            out.append(d)
    return out

def main():
    docs, qmap, qrels = load()
    doc, spans, doc_ids = build_archive(docs)
    n_tiles = len(doc) // TILE
    span_of_tile = {}
    for (s0, s1, di) in spans:
        for t in range(s0 // TILE, s1 // TILE + 1):
            span_of_tile.setdefault(t, di)
    print("corpus: %d docs | %.1f MB archive | %d tiles" % (len(docs), len(doc) / 1e6, n_tiles))

    L = LexicalIndex(tile=TILE, method="bm25", expand=True).build(doc)
    Lraw = LexicalIndex(tile=TILE, method="bm25", expand=False).build(doc)

    # reference system B: plain full-doc BM25 over the same docs
    def full_doc_bm25(docs):
        from sklearn.feature_extraction.text import TfidfVectorizer
        texts = ["%s %s" % (d["title"], d["text"]) for d in docs]
        vec = TfidfVectorizer(sublinear_tf=False, token_pattern=r"[A-Za-z]{2,}",
                              norm="l2").fit(texts)
        M = vec.transform(texts).T.tocsr()          # term x doc
        df = np.asarray((M > 0).sum(axis=1)).ravel()
        N = len(texts)
        idf = np.log((N - df + 0.5) / (df + 0.5) + 1.0)
        return vec, M, idf, N

    vec, M, idf, N = full_doc_bm25(docs)

    def search_full(q):
        qv = vec.transform([q.lower()]).tocsr()
        if qv.nnz == 0:
            return []
        idx, weights = [], []
        for j in range(qv.nnz):
            t = qv.indices[j]
            idx.append(t)
            weights.append(qv.data[j] * idf[t])
        scores = np.zeros(N)
        for t, w in zip(idx, weights):
            scores += w * M[t].toarray().ravel()  # slow path; fine at this scale? N=3633
        return [doc_ids[i] for i in np.argsort(-scores)]

    def evaluate(system, qids):
        rec = {k: [] for k in (5, 10, 100)}
        hit = {k: [] for k in (5, 10, 100)}
        lat = []
        for qid in qids:
            q = qmap[qid]
            rel = qrels[qid]
            t0 = time.time()
            ranked = system(q)
            lat.append((time.time() - t0) * 1000)
            top = ranked[:100]
            for k in (5, 10, 100):
                got = set(top[:k])
                rec[k].append(len(got & rel) / len(rel))
                hit[k].append(1 if (got & rel) else 0)
        return {k: (sum(rec[k]) / len(rec[k]), sum(hit[k]) / len(hit[k])) for k in rec}, lat

    qids = sorted(qrels)
    print("queries: %d | mean relevant docs: %.1f"
          % (len(qids), sum(len(qrels[q]) for q in qids) / len(qids)))

    res, lat = evaluate(lambda q: tiles_to_docs([t for t, _ in L.search(q, k=100)], span_of_tile), qids)
    print("A. tile-BM25 expand=True : recall@5 %.4f | @10 %.4f | @100 %.4f | hit@5 %.3f | hit@10 %.3f"
          % (res[5][0], res[10][0], res[100][0], res[5][1], res[10][1]))
    print("   latency ms: p50 %.1f | p95 %.1f | p99 %.1f"
          % tuple(np.percentile(lat, p) for p in (50, 95, 99)))
    uniq = [len(set(span_of_tile.get(t) for t, _ in L.search(qmap[q], k=100))) for q in qids]
    print("   unique docs from 100 tiles: mean %.1f (dedup loses ranking slots on multi-tile docs)"
          % (sum(uniq) / len(uniq)))

    res2, _ = evaluate(lambda q: tiles_to_docs([t for t, _ in Lraw.search(q, k=100)], span_of_tile), qids)
    print("A'. tile-BM25 expand=False: recall@5 %.4f | @10 %.4f | @100 %.4f | hit@5 %.3f"
          % (res2[5][0], res2[10][0], res2[100][0], res2[5][1]))

    res3, lat3 = evaluate(lambda q: list(search_full(q)), qids)
    print("B. full-doc BM25 (ref)  : recall@5 %.4f | @10 %.4f | @100 %.4f | hit@5 %.3f"
          % (res3[5][0], res3[10][0], res3[100][0], res3[5][1]))
    print("   latency ms: p50 %.1f | p95 %.1f" % (np.percentile(lat3, 50), np.percentile(lat3, 95)))
    print("EXTERNAL-RETRIEVAL-DONE")

if __name__ == "__main__":
    main()
