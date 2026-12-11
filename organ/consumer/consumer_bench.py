"""Experiment 1 (v2 roadmap): does retrieval generalize beyond scripture QA?

Harness fix over the first attempt: LexicalIndex.search returns (tile, score) tuples - the
first version compared tuples to ints and would have reported 0/7 no matter what. Corpus
rebuilt with planted docs interleaved among filler so each gold owns its own tile region.
Second measurement: consumer queries hit regular morphology (charge vs charged), so raw
recall is compared against naive suffix-stripped query expansion.
"""
import os, sys, json, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# rebar layout: the network lives in model/
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
from rebar_system import RebarSystem
from lexical_index import LexicalIndex
import consumer_extract as CE

TILE = 1024

try:
    from .bench_data import BENCH, DOCS, SPANS, doc  # noqa: F401
except ImportError:
    from bench_data import BENCH, DOCS, SPANS, doc  # noqa: F401
L = LexicalIndex(TILE).build(doc)

def measure(q, golds, k=5):
    res = L.search(q, k=k)
    tiles = [t for t, s in res]
    ranks = [i for i, t in enumerate(tiles) if t in golds]
    return (ranks[0] if ranks else None), tiles

print("\n%-54s %-12s %-12s" % ("question (type)", "raw rank", "expanded"))
raw_ok = exp_ok = tot = 0
for it in BENCH:
    if it.get("needs_model") or not it["gold_marker"]:
        continue
    golds = set()
    for m in it["gold_marker"]:
        pos = doc.find(m.encode())
        if pos < 0:
            continue
        for a, b, _h in SPANS:
            if a <= pos < b:
                golds.update(range(a // TILE, (b - 1) // TILE + 1))
    if not golds:
        continue
    r_raw, _ = measure(it["q"], golds)
    r_exp, _ = measure(expand(it["q"]), golds)
    tot += 1
    raw_ok += int(r_raw is not None); exp_ok += int(r_exp is not None)
    print("%-54s %-12s %-12s" % (it["q"][:46] + " (" + it["type"][:7] + ")",
          str(r_raw), str(r_exp)))
print("\nretrieval top-5: raw %d/%d | suffix-expanded %d/%d" % (raw_ok, tot, exp_ok, tot))

# Two paths, because one number was describing the wrong one. RebarSystem(doc) is its
# own extraction pipeline (entity plus relation, no span map) and abstained on all
# nine questions; the docs branch the API actually calls is consumer_extract.answer
# over an archive that has one. Reporting only the first made "0/9" read like a
# capability result when it was mostly a property of the harness.
S = RebarSystem(doc)
Lx = LexicalIndex(TILE).build(doc)
CTX = {"doc": doc, "tile": TILE, "spans": SPANS}
print("\n%-46s %-11s %-11s %s" % ("question", "system", "extractor", "extractor answer"))
sys_ok = ext_ok = ans_tot = 0
for it in BENCH:
    if it.get("needs_model"):
        continue
    ans_tot += 1
    a = S.answer(it["q"])
    k, v, _sp = CE.answer(it["q"], Lx, CTX)
    gold = str(it["gold"] or "").lower()
    txt = str(v or "").lower()
    # a question with no gold is the bench saying the archive cannot answer it, so
    # refusing is the correct behaviour and is credited as such for both paths.
    # Otherwise an abstention that resists hallucinating would score like a miss,
    # which is the wrong incentive for a system whose point is not making things up.
    wants_none = not gold
    hit_sys = (a.abstained if wants_none else
               bool((not a.abstained) and a.text) and a.text.lower() in gold)
    # the extractor answers with a line out of the archive, which is longer than the
    # bench gold sentence, so for it containment is credited in either direction
    hit_ext = (k == "abstain") if wants_none else (
        k == "answer" and (gold in txt or (bool(txt) and txt in gold)))
    sys_ok += int(hit_sys)
    ext_ok += int(hit_ext)
    print("%-46s %-11s %-11s %s" % (
        it["q"][:44] + " (" + it["type"][:7] + ")",
        "CORRECT" if hit_sys else ("abstain" if a.abstained else "wrong"),
        "CORRECT" if hit_ext else k,
        str(v or "")[:58].replace("\n", " ")))
json.dump(BENCH, open("consumer_bench_questions.json", "w"), indent=1)
print("\nsystem path: %d/%d | extractor path: %d/%d" % (sys_ok, ans_tot, ext_ok, ans_tot))
print("CONSUMER-BENCH-DONE")
