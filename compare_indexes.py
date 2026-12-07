"""Trigram keys vs TF-IDF word keys on the two query types the review distinguishes.

  quoted-span queries  a sentence copied out of the document      (easy, optimistic)
  question queries     a real question that must find the passage (what users type)

The review's warning was that 100% recall@5 on quoted spans says nothing about question retrieval.
This measures both, on the same document and the same tiles.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tile_index import TileIndex, _hash_trigrams
from lexical_index import LexicalIndex
from common import build_doc, gold_tile

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
tile = 1024
n_tiles = len(doc) // tile
print("document %.1f MB, %d tiles" % (len(doc) / 1e6, n_tiles), flush=True)

t0 = time.perf_counter(); tri = TileIndex(tile, 256).build(doc); tri_s = time.perf_counter() - t0
t0 = time.perf_counter(); lex = LexicalIndex(tile).build(doc); lex_s = time.perf_counter() - t0
print("trigram index %.2f MB in %.1f s | tf-idf index %.2f MB in %.1f s (%d words)"
      % (tri.keys.nbytes / 1e6, tri_s, lex.footprint()["mb"], lex_s, lex.footprint()["vocab"]), flush=True)

pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:150]

def recall(index_name, query_kind, k, n=150):
    """index_name in {tri, tfidf}; query_kind in {quote, question}. Both were previously collapsed
    into one argument, so the 'quoted span' rows were secretly measuring questions as well."""
    hit = 0
    tot = 0
    # The gold tile is the one holding the QUESTION'S PASSAGE (common.gold_tile), not the first
    # occurrence of the answer name anywhere in the document: those differ in 94 of 150 cases (63%).
    for it in pairs:
        want = gold_tile(doc, it, tile)
        if want is None:
            continue
        q = it["passage"] if query_kind == "quote" else it["q"]
        got = [t for t, _ in (tri.search(q, k=k) if index_name == "tri" else lex.search(q, k=k))]
        hit += int(want in got)
        tot += 1
    return hit, tot

print("\n%-10s %-8s %-16s %s" % ("index", "query", "recall@1", "recall@5"), flush=True)
for kind, label in (("tri", "trigram"), ("tfidf", "tf-idf")):
    for qkind, qlabel in (("quote", "quoted span"), ("question", "question")):
        h1, n = recall(kind, qkind, 1)
        h5, _ = recall(kind, qkind, 5)
        print("%-10s %-8s %-16s %s" % (label, qlabel,
              "%d/%d = %.0f%%" % (h1, n, 100 * h1 / n),
              "%d/%d = %.0f%%" % (h5, n, 100 * h5 / n)), flush=True)

print("\n=== latency over 50 queries ===", flush=True)
for name, fn in (("trigram", lambda q: tri.search(q, 5)), ("tf-idf", lambda q: lex.search(q, 5))):
    t0 = time.perf_counter()
    for it in pairs[:50]:
        fn(it["q"])
    print("  %-8s %.1f ms/query" % (name, (time.perf_counter() - t0) / 50 * 1000), flush=True)
print("COMPARE-DONE", flush=True)
