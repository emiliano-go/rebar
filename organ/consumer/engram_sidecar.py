"""Engram sidecar: canonical projection + K-head hashed n-gram lookup.

A DOCUMENT-RETRIEVAL sidecar, never a routing authority: it scores documents
for a query beside the existing BM25 and can only rerank hits. Routing
(core_py/) is untouched; setting REBAR_ENGRAM_ENABLE=1 is the only way this
code path influences a ranking, and the default (unset) is off.

Two halves, mirroring the DeepSeek Engram study's canonical-vocabulary idea:

1. Projection. Every token is canonicalized with NFKC + casefold + whitespace
   collapse (plus "_" -> " " and punctuation stripped) before any indexing.
   The projection merges surface variants ("ReBAR_Organ" == "rebar organ")
   so the hashed lookup sees fewer, denser ids. The pre-projection vocabulary
   size minus the post-projection size is the measured reduction.

2. K-head hashed n-gram lookup. Bigrams and trigrams over projected token
   ids are hashed with a deterministic multiplicative-XOR (FNV-style)
   function -- deliberately NOT Python's hash(), which is salted per process
   -- into K independent prime-sized tables M[n][k]. M is the next prime
   after 2**ceil(log2(unique_ngrams)), so collisions are measured, not
   assumed. A query's n-gram overlap with a document's hashed slots is a
   cheap lookup signal beside BM25.

Persistent state (vocab ids, document frequencies, tables) lives under
.cache/engram/ (gitignored generated state), keyed by a corpus hash: a
stale cache is ignored, never silently trusted.
"""
import json
import math
import os
import re
import unicodedata

ENABLE_ENV = "REBAR_ENGRAM_ENABLE"
K_HEADS = 4
ORDERS = (2, 3)
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                         ".cache", "engram")

_FNV_OFFSET = 2166136261
_FNV_PRIME = 16777619
_MASK32 = 0xFFFFFFFF
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def enabled() -> bool:
    return os.environ.get(ENABLE_ENV, "0").strip().lower() in ("1", "true", "yes")


def canon(text: str) -> str:
    """Canonical projection: NFKC, casefold, whitespace collapse."""
    t = unicodedata.normalize("NFKC", text or "").casefold()
    t = t.replace("_", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def tokens(text: str):
    return _TOKEN_RE.findall(canon(text))


def raw_vocab_size(docs) -> int:
    """Surface-token vocabulary BEFORE the projection (case-sensitive).

    The projection merges orthographic variants ("ReBar_Organ", "rebar organ",
    "Rebar-Organ" -> one canonical id), so the honest baseline is the
    case-sensitive surface vocabulary, not the already-normalised BM25 tokens.
    """
    seen = set()
    for _name, text in docs:
        seen.update(re.findall(r"[A-Za-z0-9]+", text))
    return len(seen)


def projected_vocab_size(docs) -> int:
    seen = set()
    for _name, text in docs:
        seen.update(tokens(text))
    return len(seen)


def _next_prime(n: int) -> int:
    def is_prime(x):
        if x < 2:
            return False
        if x % 2 == 0:
            return x == 2
        d = 3
        while d * d <= x:
            if x % d == 0:
                return False
            d += 2
        return True
    n = max(2, n)
    while not is_prime(n):
        n += 1
    return n


def _head_seed(k: int) -> int:
    return (_FNV_OFFSET ^ (0x9E3779B9 * (k + 1))) & _MASK32


def _mix(seed: int, data: bytes) -> int:
    h = seed
    for b in data:
        h = ((h ^ b) * _FNV_PRIME) & _MASK32
    return h


def ngram_key(ids, n: int) -> bytes:
    return b",".join(str(i).encode() for i in ids[-n:])


def hash_slot(ids, n: int, k: int, m: int) -> int:
    return _mix(_head_seed(k), ngram_key(ids, n)) % m


class Index:
    """BM25 + hashed n-gram sidecar index over a fixed document list."""

    def __init__(self, docs, k=K_HEADS, orders=ORDERS):
        self.docs = docs  # [(name, text)]
        self.k = k
        self.orders = orders
        self.doctoks = [tokens(t) for _n, t in docs]
        # deterministic vocab ids (sorted projected vocab)
        vocab = sorted({tok for toks in self.doctoks for tok in toks})
        self.vocab = vocab
        self.vid = {tok: i for i, tok in enumerate(vocab)}
        self.docids = [[self.vid[t] for t in toks] for toks in self.doctoks]
        # BM25 stats (same formula as RoutingMixin._spec_bm25_rank)
        self.df = {}
        tf_l, dl_l = [], []
        for toks in self.doctoks:
            tf = {}
            for w in toks:
                tf[w] = tf.get(w, 0) + 1
            for w in tf:
                self.df[w] = self.df.get(w, 0) + 1
            tf_l.append(tf)
            dl_l.append(len(toks))
        self.tf = tf_l
        self.dl = dl_l
        self.N = len(docs)
        self.avgdl = (sum(dl_l) / len(dl_l)) if dl_l else 1.0
        # unique n-grams per order -> prime table sizes
        uniq = {}
        for n in orders:
            s = set()
            for ids in self.docids:
                for i in range(n, len(ids) + 1):
                    s.add(ngram_key(ids[i - n:i], n))
            uniq[n] = len(s)
        self.unique_ngrams = uniq
        self.M = {}
        for n in orders:
            need = max(2, uniq[n])
            pow2 = 1 << (need - 1).bit_length()  # 2**ceil(log2(need))
            self.M[n] = _next_prime(pow2)
        # per-doc hashed slot counts: counters[(n, kk)][slot] = count
        self.slot_counts = []
        self.collisions = {}
        for idx, ids in enumerate(self.docids):
            counters = {}
            for n in orders:
                for kk in range(self.k):
                    c = {}
                    m = self.M[n]
                    for i in range(n, len(ids) + 1):
                        sl = hash_slot(ids[i - n:i], n, kk, m)
                        c[sl] = c.get(sl, 0) + 1
                    counters[(n, kk)] = c
            self.slot_counts.append(counters)
        for n in orders:
            grams = set()
            for ids in self.docids:
                for i in range(n, len(ids) + 1):
                    grams.add(ngram_key(ids[i - n:i], n))
            canon = {}
            for g in grams:
                gids = [int(x) for x in g.split(b",")]
                for kk in range(self.k):
                    canon.setdefault(kk, set()).add(hash_slot(gids, n, kk, self.M[n]))
            for kk in range(self.k):
                occ = len(canon.get(kk, set()))
                self.collisions[(n, kk)] = {
                    "unique": len(grams),
                    "occupied": occ,
                    "rate": (len(grams) - occ) / max(1, len(grams)),
                }

    # ---- baseline BM25 (mirrors core_py/routing.py _spec_bm25_rank) ----
    def bm25_scores(self, query):
        toks = set(_TOKEN_RE.findall(query.lower()))
        scores = [0.0] * self.N
        df, N, avgdl = self.df, self.N, self.avgdl
        for i in range(self.N):
            tf, dl = self.tf[i], self.dl[i]
            s = 0.0
            for w in toks:
                f = tf.get(w, 0)
                if not f:
                    continue
                idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * (f * 2.2) / (f + 1.2 * (0.25 + 0.75 * dl / avgdl))
            scores[i] = s
        return scores

    def ngram_scores(self, query):
        """Per-doc hashed n-gram overlap with the query, per head, averaged."""
        qtoks = tokens(query)
        qids = [self.vid[t] for t in qtoks if t in self.vid]
        out = [0.0] * self.N
        for n in self.orders:
            if len(qids) < n:
                continue
            for k in range(self.k):
                m = self.M[n]
                qslots = [hash_slot(qids[i - n:i], n, k, m)
                          for i in range(n, len(qids) + 1)]
                if not qslots:
                    continue
                for i in range(self.N):
                    c = self.slot_counts[i][(n, k)]
                    hits = sum(1 for sl in qslots if sl in c)
                    out[i] += hits / len(qslots)
        denom = len(self.orders) * self.k
        return [x / denom for x in out] if denom else out

    def rank_bm25(self, query, k=10):
        sc = self.bm25_scores(query)
        order = sorted(range(self.N), key=lambda i: -sc[i])
        return order[:k]

    def rank_hybrid(self, query, k=10, alpha=0.5):
        bm = self.bm25_scores(query)
        ng = self.ngram_scores(query)
        peak = max(bm) if bm and max(bm) > 0 else 1.0
        fused = [(bm[i] / peak) + alpha * ng[i] for i in range(self.N)]
        order = sorted(range(self.N), key=lambda i: -fused[i])
        return order[:k]

    def retrieve(self, query, k=10, alpha=0.5):
        """Opt-in retrieval entry: hybrid when enabled, BM25 otherwise."""
        if enabled():
            return self.rank_hybrid(query, k=k, alpha=alpha)
        return self.rank_bm25(query, k=k)

    # ---- cache under .cache/engram/ ----
    def cache_bytes(self):
        total = sum(len(v) for doc in self.slot_counts for v in doc.values())
        return {"vocab": len(self.vocab), "df": len(self.df),
                "slot_entries": total,
                "tables": {str(n): self.M[n] for n in self.orders}}

    def save(self, corpus_hash):
        os.makedirs(CACHE_DIR, exist_ok=True)
        payload = {
            "corpus_hash": corpus_hash,
            "k": self.k, "orders": list(self.orders),
            "M": {str(n): m for n, m in self.M.items()},
            "unique_ngrams": {str(n): u for n, u in self.unique_ngrams.items()},
            "collisions": {"%d,%d" % kk: v for kk, v in self.collisions.items()},
            "stats": self.cache_bytes(),
        }
        path = os.path.join(CACHE_DIR, "engram-index.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1, sort_keys=True)
        return path


def corpus_hash(docs) -> str:
    import hashlib
    h = hashlib.sha256()
    for _n, t in docs:
        h.update(t.encode("utf-8", "replace"))
    return h.hexdigest()[:16]


def load_docs(root):
    """All markdown under docs/ as the ingested corpus (file = one document)."""
    docs = []
    for dirpath, _dirs, files in os.walk(os.path.join(root, "docs")):
        for fn in sorted(files):
            if fn.endswith(".md"):
                p = os.path.join(dirpath, fn)
                with open(p, "r", encoding="utf-8", errors="replace") as f:
                    docs.append((os.path.relpath(p, root), f.read()))
    docs.sort()
    return docs
