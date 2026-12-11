"""Word-level lexical tile index, stdlib-only rewrite of the sklearn version.

History: the original (kept as lexical_index_sk.py for the parity gate) used
sklearn TfidfVectorizer/CountVectorizer - the docs graft's only heavy dependency,
and the reason the API server needed the venv. This rewrite reproduces that
behavior with math/re/collections only:

- tokenization: re.findall(r"[A-Za-z]{2,}") on lowercased text - CountVectorizer's
  analyzer with lowercase=True and the same token_pattern, exactly.
- tfidf: sublinear tf (1+ln tf), smooth idf (ln((1+n)/(1+df))+1), l2-normalized
  document and query vectors, cosine = dot product - TfidfVectorizer defaults.
- bm25: postings from the same tokens, K1=1.5 B=0.75, idf=ln(1+(n-df+.5)/(df+.5)),
  summed over the SET of query tokens - the formula the sklearn version used.

Parity was gated query-by-query against the sklearn index (same tiles, scores to
1e-6) before the swap; the consumer batteries re-gate it end to end. Differences
allowed: f64 accumulation here vs f32 there (ranks proved stable), and unseen
query terms are dropped in tfidf exactly as sklearn's fitted-vocabulary transform
does. The default method stays "tfidf" for backward parity; the docs graft passes
"bm25".
"""
import math
import re
from collections import Counter

_TOKEN = re.compile(r"[A-Za-z]{2,}")


def _tokens(text: str):
    return _TOKEN.findall(text.lower())


class LexicalIndex:
    K1, B = 1.5, 0.75

    def __init__(self, tile: int = 1024, min_df: int = 1, max_features: int = 200_000,
                 method: str = "tfidf", expand: bool = False):
        self.tile = tile
        self.method, self.expand = method, expand
        self.min_df, self.max_features = min_df, max_features
        self.text = b""
        self._tf = []            # per-chunk raw term counts
        self._df = Counter()     # term -> chunks containing it
        self._keep = set()       # terms that survive min_df/max_features
        self._docw = None        # per-chunk l2-normalized tfidf weight dicts
        self._idf = {}           # tfidf smooth idf (fitted on the chunks)
        self._post = {}          # term -> {chunk: tf}   (bm25 postings)
        self._dl, self._avgdl = [], 1.0
        self._b25_idf = {}
        self._built_bm25 = False

    def build(self, doc: bytes):
        self.text = doc
        t = self.tile
        n = max(1, -(-len(doc) // t))  # ceil: the tail tile is indexed too
        chunks = [doc[i * t:(i + 1) * t].decode("latin-1", "ignore")
                  for i in range(n)] or [""]
        self._tf = [Counter(_tokens(c)) for c in chunks]
        self._df = Counter()
        for c in self._tf:
            for term in c:
                self._df[term] += 1
        keep = {term for term, d in self._df.items() if d >= self.min_df}
        if len(keep) > self.max_features:
            freq = {term: sum(c.get(term, 0) for c in self._tf) for term in keep}
            order = sorted(keep, key=lambda x: (-freq[x], x))
            keep = set(order[:self.max_features])
        self._keep = keep
        self._docw, self._idf = None, {}
        self._post, self._dl, self._avgdl, self._b25_idf = {}, [], 1.0, {}
        self._built_bm25 = False
        return self

    # ---- tfidf path (TfidfVectorizer defaults: sublinear_tf, smooth_idf, l2) ----

    def _ensure_tfidf(self):
        if self._docw is not None:
            return
        n = len(self._tf)
        self._idf = {term: math.log((1.0 + n) / (1.0 + d)) + 1.0
                     for term, d in self._df.items() if term in self._keep}
        self._docw = []
        for c in self._tf:
            w = {term: (1.0 + math.log(tf)) * self._idf[term]
                 for term, tf in c.items() if term in self._keep}
            norm = math.sqrt(sum(v * v for v in w.values())) or 1.0
            self._docw.append({term: v / norm for term, v in w.items()})

    # ---- bm25 path ----

    def _ensure_bm25(self):
        if self._built_bm25:
            return
        for i, c in enumerate(self._tf):
            for term, tf in c.items():
                if term in self._keep:
                    self._post.setdefault(term, {})[i] = tf
        self._dl = [sum(c.values()) for c in self._tf]
        if self._dl:
            self._avgdl = float(sum(self._dl)) / len(self._dl) or 1.0
        n = len(self._tf)
        self._b25_idf = {term: math.log(1.0 + (n - d + 0.5) / (d + 0.5))
                         for term, d in self._df.items() if term in self._keep}
        self._built_bm25 = True

    def search(self, query: str, k: int = 5, method=None, expand=None):
        """Top-k (tile, score). Default path is cosine TF-IDF for backward parity."""
        method = self.method if method is None else method
        expand = self.expand if expand is None else expand
        toks = _tokens(query)
        if expand:
            toks = list(self._expand_tokens(toks))
        if method == "bm25":
            return self._bm25(toks, k)
        self._ensure_tfidf()
        qtf = Counter(toks)
        # fitted-vocabulary transform: unseen terms are dropped, idf comes from the fit
        qw = {t: (1.0 + math.log(qtf[t])) * self._idf.get(t, 0.0)
              for t in qtf if t in self._keep}
        qnorm = math.sqrt(sum(v * v for v in qw.values())) or 1.0
        qw = {t: v / qnorm for t, v in qw.items()}
        sims = []
        for i, dw in enumerate(self._docw):
            s = 0.0
            for t, v in qw.items():
                dv = dw.get(t)
                if dv is not None:
                    s += v * dv
            sims.append((i, s))
        sims.sort(key=lambda x: (-x[1], x[0]))
        return [(i, float(s)) for i, s in sims[:k]]

    def _bm25(self, tokens, k: int):
        self._ensure_bm25()
        scores = {}
        for t in set(tokens):
            post = self._post.get(t)
            if not post:
                continue
            idf = self._b25_idf[t]
            for i, tf in post.items():
                dl = self._dl[i]
                add = (idf * (tf * (self.K1 + 1.0))
                       / (tf + self.K1 * (1.0 - self.B + self.B * dl / self._avgdl)))
                scores[i] = scores.get(i, 0.0) + add
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        out = [(i, float(s)) for i, s in ranked[:k]]
        if len(out) < k:
            have = set(scores)
            for i in range(len(self._tf)):
                if i not in have:
                    out.append((i, 0.0))
                    if len(out) >= k:
                        break
        return out

    @staticmethod
    def _expand_tokens(tokens):
        """Inflection variants of the query's own tokens, both directions."""
        out = set()
        for t in tokens:
            out.add(t)
            for suf in ("s", "es", "ed", "d", "ing"):
                out.add(t + suf)
            if t.endswith("ing"):
                out.add(t[:-3])
            if t.endswith("ed"):
                out.add(t[:-2]); out.add(t[:-1])
            if t.endswith("es"):
                out.add(t[:-2]); out.add(t[:-1])
            if t.endswith("s") and not t.endswith("ss"):
                out.add(t[:-1])
        out.discard("")
        return out

    def footprint(self):
        n = len(self._tf)
        vocab = len(self._keep)
        nnz = sum(len(c) for c in self._tf)
        return {"tiles": int(n), "vocab": int(vocab), "nnz": int(nnz),
                "mb": round((nnz * 8 + (n + 1) * 4) / 1e6, 2)}
