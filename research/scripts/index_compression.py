"""P2c: can the index be made smaller without losing recall?

The review asked for the dense key footprint to come down (product quantisation, supervised
projection, sparse lexical index). The TF-IDF index is the one that works, so compress IT: project the
33.6 MB-worth of tile vectors down to k dimensions with truncated SVD and measure what recall that
costs. A supervised projection is the ideal; this is the unsupervised upper bound on what dimensionality
reduction can preserve.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.decomposition import TruncatedSVD
from common import build_doc, gold_tile
from lexical_index import LexicalIndex

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
tile = 1024
L = LexicalIndex(tile).build(doc)
n_tiles = L.mat.shape[0]
print("base index: %d tiles x %d terms, %.1f MB sparse"
      % (n_tiles, L.mat.shape[1], L.footprint()["mb"]), flush=True)

pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:150]

def evaluate(matrix, projector=None, label=""):
    hit1 = hit5 = tot = 0
    for it in pairs:
        g = gold_tile(doc, it, tile)
        if g is None: continue
        q = L.vec.transform([it["q"]])
        if projector is not None:
            q = projector.transform(q)
        sims = np.asarray(matrix @ q.T.toarray().ravel() if hasattr(q, "toarray")
                          else matrix @ q.T).ravel()
        top = np.argpartition(-sims, 4)[:5]
        top = top[np.argsort(-sims[top])]
        hit1 += int(top[0] == g); hit5 += int(g in top); tot += 1
    return hit1, hit5, tot

h1, h5, n = evaluate(L.mat, None, "sparse")
print("%-12s %-10s %-10s %s" % ("index", "dims", "recall@1", "recall@5"), flush=True)
print("%-12s %-10s %-10s %s" % ("sparse", L.mat.shape[1],
      "%d/%d=%.0f%%" % (h1, n, 100*h1/n), "%d/%d=%.0f%%" % (h5, n, 100*h5/n)), flush=True)

for k in (64, 128, 256, 512):
    t0 = time.perf_counter()
    svd = TruncatedSVD(n_components=k, random_state=0)
    dense = svd.fit_transform(L.mat)                 # [n_tiles, k], dense float
    h1, h5, n = evaluate(dense, svd, "svd%d" % k)
    mb = dense.nbytes / 1e6
    print("%-12s %-10s %-10s %s   (%.1f MB dense, %.0fs build)"
          % ("svd", k, "%d/%d=%.0f%%" % (h1, n, 100*h1/n), "%d/%d=%.0f%%" % (h5, n, 100*h5/n),
             mb, time.perf_counter() - t0), flush=True)
print("COMPRESSION-DONE", flush=True)
