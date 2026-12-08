"""Word-level lexical tile index, to replace the hashed-trigram key the review criticised.

The trigram key is a bag of 3-byte shingles: fast and dependency-free, but it cannot tell "Ram"
from "ram" as a WORD, and it has no IDF, so common phrases dominate. This is the standard
alternative: word tokens, sublinear TF, IDF weighting, cosine at query time, all in sparse
matrices.

Scorers (measured, 06/12/26, on the consumer benchmark where cosine failed):
- tfidf  : cosine over TF-IDF, the original. Fails dense gold tiles: a planted document carries
           many terms the query lacks, and cosine divides by the whole vector norm, so sparse
           distractor tiles win (gold 0.117 vs distractor 0.252 on the warranty question).
- bm25   : length-saturated scoring. Fixes the dilution failure (warranty question MISS -> rank 1).
           BM25 postings are derived from a CountVectorizer with the SAME tokenization as the
           TF-IDF one, so both scorers always see identical tokens.
- expand : generic inflection expansion of the QUERY (charge -> charged/charges/...). Fixes the
           morphology failure ("What did the plumber charge?" vs "Charged 40 dollars", with ~70
           distractor tiles containing literal "charge"). The relation-form expansion in
           retrieve_tiles is scripture-shaped and does not cover ordinary verbs.

Defaults stay ("tfidf", expand=False) so the shipped behaviour is bit-identical until the
scripture gates are re-run with a flipped default.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer


class LexicalIndex:
    K1, B = 1.5, 0.75

    def __init__(self, tile: int = 1024, min_df: int = 1, max_features: int = 200_000,
                 method: str = "tfidf", expand: bool = False):
        self.tile = tile
        self.method, self.expand = method, expand
        self.vec = TfidfVectorizer(lowercase=True, sublinear_tf=True, min_df=min_df,
                                   max_features=max_features, token_pattern=r"[A-Za-z]{2,}",
                                   dtype=np.float32)
        self._cv = CountVectorizer(lowercase=True, min_df=min_df, max_features=max_features,
                                   token_pattern=r"[A-Za-z]{2,}", dtype=np.float32)

    def build(self, doc: bytes):
        self.text = doc
        n = max(1, len(doc) // self.tile)      # a short document still needs one chunk
        chunks = [doc[i * self.tile:(i + 1) * self.tile].decode("latin-1", "ignore")
                  for i in range(n)] or [""]
        self.mat = self.vec.fit_transform(chunks)          # sparse [n_tiles, vocab]
        # BM25 structures build lazily (first bm25 query): the default tfidf path pays neither
        # the build time nor the ~2x index memory. A CSC copy is kept for query-time column
        # access: a CSC column slice's .indices are ROW indices. A CSR column slice returns
        # column positions instead (all zero for one column), which once silently scored every
        # query onto tile 0 - verify_lexical.py traps that now.
        self._csc = None
        return self

    def _ensure_bm25(self):
        if self._csc is not None:
            return
        doc = self.text
        n = max(1, len(doc) // self.tile)
        chunks = [doc[i * self.tile:(i + 1) * self.tile].decode("latin-1", "ignore")
                  for i in range(n)] or [""]
        self._counts = self._cv.fit_transform(chunks)
        self._csc = self._counts.tocsc()
        self._dl = np.asarray(self._counts.sum(axis=1)).ravel()
        self._avgdl = float(self._dl.mean()) or 1.0
        df = np.bincount(self._counts.indices, minlength=self._counts.shape[1])
        self._idf = np.log(1.0 + (self._counts.shape[0] - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 5, method=None, expand=None):
        """Top-k (tile, score). Default path is unchanged cosine TF-IDF for backward parity."""
        method = self.method if method is None else method
        expand = self.expand if expand is None else expand
        toks = self._cv.build_analyzer()(query)
        if expand:
            toks = list(self._expand_tokens(toks))
        if method == "bm25":
            return self._bm25(toks, k)
        # tfidf path: without expansion, transform the original query string exactly as before.
        q = self.vec.transform([query if not expand else " ".join(toks)])
        sims = (self.mat @ q.T).toarray().ravel()
        idx = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(int(i), float(sims[i])) for i in idx]

    def _bm25(self, tokens, k: int):
        self._ensure_bm25()
        scores = np.zeros(self.mat.shape[0], dtype=np.float32)
        vocab = self._cv.vocabulary_
        for t in set(tokens):
            j = vocab.get(t)
            if j is None:
                continue
            col = self._csc[:, j]
            tiles, tf = col.indices, col.data
            dl = self._dl[tiles]
            scores[tiles] += (self._idf[j] * (tf * (self.K1 + 1.0))
                               / (tf + self.K1 * (1.0 - self.B + self.B * dl / self._avgdl)))
        idx = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i])) for i in idx]

    @staticmethod
    def _expand_tokens(tokens):
        """Inflection variants of the query's own tokens, both directions (build and strip)."""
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
        return {"tiles": int(self.mat.shape[0]), "vocab": int(self.mat.shape[1]),
                "nnz": int(self.mat.nnz),
                "mb": round((self.mat.data.nbytes + self.mat.indices.nbytes
                             + self.mat.indptr.nbytes) / 1e6, 2)}
