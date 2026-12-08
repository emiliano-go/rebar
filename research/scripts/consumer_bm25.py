"""E1 follow-up: BM25 length normalization vs TF-IDF cosine on the consumer benchmark.

Diagnosis from the baseline: dense gold tiles lose cosine mass to sparse distractor tiles
(0.117 vs 0.252 on the warranty question). BM25 replaces the vector norm with a length-
saturation term, so a dense tile is not punished for containing many words the query lacks.
This measures whether that mechanism is the real cause: if it is, the two failing questions
should rank properly under BM25 on the same corpus, same questions, same gold spans.
"""
import math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from lexical_index import LexicalIndex

TILE = 1024
_here = os.path.dirname(os.path.abspath(__file__))
_bench = os.path.join(_here, "consumer_bench.py")
if not os.path.exists(_bench):
    _bench = os.path.join(_here, "..", "..", "model", "consumer_bench.py")
src = open(_bench).read()
corpus_code = src[src.index("DOCS = ["):src.index("L = LexicalIndex")]
ns = {"np": np, "re": re, "TILE": TILE, "rng": np.random.default_rng(7)}
exec(corpus_code, ns)
doc, BENCH, SPANS = ns["doc"], ns["BENCH"], ns["SPANS"]

# --- BM25 index over the same tokenization as LexicalIndex ---
TOK = re.compile(r"[A-Za-z]{2,}")
n_tiles = len(doc) // TILE
tiles = [doc[i * TILE:(i + 1) * TILE].decode("latin-1", "ignore") for i in range(n_tiles)]
tf = []
df = {}
dls = []
for t in tiles:
    toks = TOK.findall(t.lower())
    d = {}
    for w in toks:
        d[w] = d.get(w, 0) + 1
    tf.append(d)
    dls.append(len(toks))
    for w in d:
        df[w] = df.get(w, 0) + 1
avgdl = sum(dls) / len(dls)
N = n_tiles

def bm25_rank(q, k1=1.5, b=0.75):
    toks = TOK.findall(q.lower())
    scores = {}
    for w in set(toks):
        if w not in df:
            continue
        idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
        qw = toks.count(w)
        for ti in range(N):
            f = tf[ti].get(w, 0)
            if not f:
                continue
            s = idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dls[ti] / avgdl))
            scores[ti] = scores.get(ti, 0.0) + s * (1 + math.log(qw))
    order = sorted(scores, key=lambda t: -scores[t])
    return order

def expand(q):
    out = []
    for w in TOK.findall(q.lower()):
        out.append(w)
        for suf in ("s", "es", "ed", "d", "ing"):
            out.append(w + suf)
        for suf in ("s", "es", "ed", "d", "ing"):
            if w.endswith(suf) and len(w) > len(suf) + 2:
                out.append(w[:-len(suf)])
    return " ".join(out)

def gold_tiles(it):
    golds = set()
    for marker in it["gold_marker"]:
        pos = doc.find(marker.encode())
        if pos < 0:
            return set()
        for (s0, s1, _h) in SPANS:
            if s0 <= pos < s1:
                golds |= set(range(s0 // TILE, (s1 - 1) // TILE + 1))
                break
        else:
            golds.add(pos // TILE)
    return golds

L = LexicalIndex(TILE).build(doc)
def tfidf_rank(q):
    return [t for (t, _s) in L.search(q, k=5)]

def rank_of(golds, order):
    for i, t in enumerate(order):
        if t in golds:
            return i
    return None

retrieval_qs = [it for it in BENCH if not it.get("needs_model") and it.get("gold_marker")]
print("%-52s %-12s %-14s %-16s" % ("question", "tfidf@5", "bm25@5", "bm25+exp@5"), flush=True)
t_ok = b_ok = e_ok = 0
for it in retrieval_qs:
    g = gold_tiles(it)
    if not g:
        continue
    r_t = rank_of(g, tfidf_rank(it["q"]))
    r_b = rank_of(g, bm25_rank(it["q"])[:5])
    r_e = rank_of(g, bm25_rank(expand(it["q"]))[:5])
    t_ok += r_t is not None and r_t < 5
    b_ok += r_b is not None
    e_ok += r_e is not None
    print("%-52s %-12s %-14s %-16s" % (it["q"][:52],
          ("#%d" % r_t) if r_t is not None else "MISS",
          ("#%d" % r_b) if r_b is not None else "MISS",
          ("#%d" % r_e) if r_e is not None else "MISS"), flush=True)
print("\ntfidf cosine: %d/%d   bm25 raw: %d/%d   bm25 expanded: %d/%d"
      % (t_ok, len(retrieval_qs), b_ok, len(retrieval_qs), e_ok, len(retrieval_qs)), flush=True)
print("BM25-DONE", flush=True)
