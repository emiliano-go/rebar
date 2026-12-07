"""Consumer benchmark through the SHIPPED LexicalIndex flags (parity check for the bm25 work)."""
import re, sys
import numpy as np
sys.path.insert(0, ".")
from lexical_index import LexicalIndex

TILE = 1024
src = open("consumer_bench.py").read()
exec(src[src.index("DOCS = ["):src.index("L = LexicalIndex")])

def golds_for(it):
    golds = set()
    for m in it["gold_marker"]:
        pos = doc.find(m.encode())
        for s0, s1, _ in SPANS:
            if s0 <= pos < s1:
                golds.update(range(s0 // TILE, (s1 - 1) // TILE + 1))
    return golds

def recall(L, expand=None, method=None):
    hit1 = hit5 = tot = 0
    for it in BENCH:
        if it.get("gold_marker") is None:
            continue
        golds = golds_for(it)
        if not golds:
            continue
        got = [t for t, s in L.search(it["q"], k=5, method=method, expand=expand)]
        hit1 += int(got and got[0] in golds); hit5 += int(any(g in golds for g in got)); tot += 1
    return hit1, hit5, tot

L_def = LexicalIndex(TILE).build(doc)                     # shipped default: tfidf, no expand
L_bm  = LexicalIndex(TILE, method="bm25", expand=True).build(doc)
for label, L, kw in (("tfidf (default)", L_def, {}),
                    ("bm25+expand (flag)", L_bm, {})):
    h1, h5, n = recall(L, **kw)
    print("%-22s recall@1 %d/%d   recall@5 %d/%d" % (label, h1, n, h5, n))
print("CONSUMER-FLAG-DONE")
