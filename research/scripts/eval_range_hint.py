"""Byte-range hints: the safe form.

A range that is RIGHT should raise the answer rate. A range that is WRONG must only produce refusals,
never confident wrong answers - that is the property free-text hints broke (wrong answers 5% -> 41.5%).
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

def true_range(it):
    p = doc.find(it["passage"].encode()[:80])
    return (p, p + len(it["passage"])) if p >= 0 else None

def wrong_range(it):
    # deliberately a different verse: an honest test of what a bad hint costs
    k = (pairs.index(it) + 37) % len(pairs)
    return true_range(pairs[k])

for label, fn in (("no hint", lambda it: None),
                  ("TRUE range", true_range),
                  ("WRONG range", wrong_range)):
    ok = wrong = abst = 0
    for it in pairs:
        a = S.answer(it["q"], within=fn(it))
        if a.abstained:
            abst += 1
        elif a.text and a.text.lower() == it["a"].lower():
            ok += 1
        else:
            wrong += 1
    n = len(pairs)
    answered = ok + wrong
    print("%-14s correct %3d (%.1f%%)  wrong %3d (%.1f%%)  abstain %3d (%.1f%%)  precision %.1f%%"
          % (label, ok, 100*ok/n, wrong, 100*wrong/n, abst, 100*abst/n,
             100*ok/answered if answered else 0), flush=True)
print("RANGE-DONE", flush=True)
