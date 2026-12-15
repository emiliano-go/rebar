"""The realistic configuration: range taken from the TOP RETRIEVED TILE, not from an oracle.

Points already measured:
  no hint                      21.0% correct,  5.0% wrong
  guessed free-text hint       38.5% correct, 41.5% wrong   <- unsafe
  oracle passage range         75.0% correct,  2.5% wrong   <- upper bound

This fills the missing point: an actual retrieval step produces a 1 KB byte range, and the controller
disambiguates inside it. Because the range is verified, a miss must produce a refusal, never a wrong
answer - so the question is only how much recall the tile index contributes.
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from rebar_system import RebarSystem

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
S = RebarSystem(doc)
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:200]
TILE = 1024

def top_tile_range(q, k=1):
    hits = S.lex.search(q, k=k)
    if not hits:
        return None
    i = hits[0][0]
    return (i * TILE, min((i + 1) * TILE, len(doc)))

def top_k_union(q, k):
    hits = S.lex.search(q, k=k)
    if not hits:
        return None
    lo = min(i for i, _ in hits) * TILE
    hi = min((max(i for i, _ in hits) + 1) * TILE, len(doc))
    return (lo, hi)

for label, fn in (("top-1 tile range", lambda q: top_tile_range(q, 1)),
                  ("top-5 span range", lambda q: top_k_union(q, 5)),
                  ("top-20 span range", lambda q: top_k_union(q, 20))):
    ok = wrong = abst = 0
    for it in pairs:
        a = S.answer(it["q"], within=fn(it["q"]))
        if a.abstained:
            abst += 1
        elif a.text and a.text.lower() == it["a"].lower():
            ok += 1
        else:
            wrong += 1
    n = len(pairs)
    answered = ok + wrong
    print("%-20s correct %3d (%.1f%%)  wrong %3d (%.1f%%)  abstain %3d (%.1f%%)  precision %.1f%%"
          % (label, ok, 100*ok/n, wrong, 100*wrong/n, abst, 100*abst/n,
             100*ok/answered if answered else 0), flush=True)
print("RETRIEVED-RANGE-DONE", flush=True)
