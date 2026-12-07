import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from lexical_index import LexicalIndex
TILE = 1024
src = open(os.path.join(HERE, "consumer_bench.py")).read()
ns = {"TILE": TILE, "re": re, "np": np}
exec(src[src.index("DOCS = ["):src.index("L = LexicalIndex")], ns)
doc, BENCH, SPANS = ns["doc"], ns["BENCH"], ns["SPANS"]
L = LexicalIndex(TILE, method="bm25", expand=True).build(doc)
import math
for q in ("What did I say about the meeting last week?",
          "Find the document where I discussed the warranty.",
          "How much is the renovation budget in total?"):
    print("=" * 100); print("Q:", q)
    res = L.search(q, k=10)
    rank_of = {t: r for r, (t, s) in enumerate(res)}
    score_of = {t: s for t, s in res}
    for s0, s1, hdr in SPANS:
        tiles = range(s0 // TILE, max(s0 // TILE + 1, math.ceil(s1 / TILE)))
        hits = [(rank_of[t], score_of[t]) for t in tiles if t in rank_of]
        if hits:
            tx = doc[s0:s1].decode("latin-1")
            print("  span %-28s best-rank %2d  score-sum %.3f" % (hdr[:28], min(r for r, _ in hits), sum(s for _, s in hits)))
            print("    text: %s" % tx[:130].replace("\n", " | "))
print("=" * 100)
print("--- electrician / carpenter notes verbatim ---")
for s0, s1, hdr in SPANS:
    tx = doc[s0:s1].decode("latin-1")
    if "carpenter" in tx or "electrician" in tx:
        print("[%s] %s" % (hdr, tx[:200].replace("\n", " | ")))
