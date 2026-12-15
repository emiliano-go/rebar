"""Flat vs two-level retrieval: recall and latency on question queries."""
import json
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import build_doc, gold_tile
from hierarchical_index import HierIndex

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
tile = 1024
t0 = time.perf_counter()
H = HierIndex(tile, 64).build(doc)
build_s = time.perf_counter() - t0
print("built: %d tiles, %d sections in %.1f s" % (H.n_tiles, H.n_sections, build_s), flush=True)

pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:150]

def score(fn, k, label):
    hit = tot = 0
    for it in pairs:
        g = gold_tile(doc, it, tile)
        if g is None:
            continue
        got = fn(it["q"], k)
        hit += int(g in got)
        tot += 1
    return hit, tot

print("\n%-22s %-10s %s" % ("method", "recall@1", "recall@5"), flush=True)
for label, fn in (("flat tf-idf", H.search_flat),
                  ("hierarchical (4 sec)", lambda q, k: H.search_hier(q, k, 4)),
                  ("hierarchical (8 sec)", lambda q, k: H.search_hier(q, k, 8))):
    h1, n = score(fn, 1, label)
    h5, _ = score(fn, 5, label)
    print("%-22s %-10s %s" % (label, "%d/%d=%.0f%%" % (h1, n, 100*h1/n),
                              "%d/%d=%.0f%%" % (h5, n, 100*h5/n)), flush=True)

print("\n=== latency (50 queries) ===", flush=True)
for label, fn in (("flat", H.search_flat), ("hier 4", lambda q, k: H.search_hier(q, k, 4))):
    t0 = time.perf_counter()
    for it in pairs[:50]:
        fn(it["q"], 5)
    print("  %-8s %.1f ms" % (label, (time.perf_counter()-t0)/50*1000), flush=True)
print("HIER-DONE", flush=True)
