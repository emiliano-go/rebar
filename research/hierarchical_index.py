"""Two-level retrieval: section -> tile, versus flat tile retrieval.

The review asked for a hierarchy (document / tile / span) instead of one flat key per tile. This
implements the first two levels and measures whether narrowing actually helps: faster, but does it
keep recall? A flat TF-IDF over 32,768 tiles is already only 7 ms, so the hierarchy must earn its place
on recall, not speed.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

class HierIndex:
    def __init__(self, tile: int = 1024, tiles_per_section: int = 64):
        self.tile, self.tps = tile, tiles_per_section
        self.tile_vec = TfidfVectorizer(lowercase=True, sublinear_tf=True,
                                        token_pattern=r"[A-Za-z]{2,}", dtype=np.float32)
        self.sect_vec = TfidfVectorizer(lowercase=True, sublinear_tf=True,
                                        token_pattern=r"[A-Za-z]{2,}", dtype=np.float32)

    def build(self, doc: bytes):
        self.doc = doc
        n = len(doc) // self.tile
        self.n_tiles = n
        chunks = [doc[i * self.tile:(i + 1) * self.tile].decode("latin-1", "ignore") for i in range(n)]
        self.tiles = self.tile_vec.fit_transform(chunks)

        secs = []
        for s in range(0, n, self.tps):
            secs.append(" ".join(chunks[s:s + self.tps]))
        self.sections = self.sect_vec.fit_transform(secs)
        self.n_sections = len(secs)
        return self

    def search_flat(self, q: str, k: int = 5):
        qv = self.tile_vec.transform([q])
        sims = (self.tiles @ qv.T).toarray().ravel()
        idx = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        return [int(i) for i in idx[np.argsort(-sims[idx])]]

    def search_hier(self, q: str, k: int = 5, top_sections: int = 4):
        sq = self.sect_vec.transform([q])
        ssims = (self.sections @ sq.T).toarray().ravel()
        ns = min(top_sections, len(ssims))
        sec_idx = np.argpartition(-ssims, ns - 1)[:ns]
        # candidate tiles from the winning sections only
        cand = []
        for s in sec_idx:
            lo = s * self.tps
            cand.extend(range(lo, min(lo + self.tps, self.n_tiles)))
        tq = self.tile_vec.transform([q])
        sub = self.tiles[cand]
        sims = (sub @ tq.T).toarray().ravel()
        order = np.argsort(-sims)[:k]
        return [int(cand[i]) for i in order]
