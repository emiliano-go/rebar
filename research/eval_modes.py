"""Strict abstention vs majority-vote on conflicts: the accuracy/precision trade-off, measured."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from rebar_system import RebarSystem

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
S = RebarSystem(doc)
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:200]
for strict in (True, False):
    ok = wrong = abst = 0
    for it in pairs:
        a = S.answer(it["q"], strict=strict)
        if a.abstained: abst += 1
        elif a.text and a.text.lower() == it["a"].lower(): ok += 1
        else: wrong += 1
    n = len(pairs)
    answered = ok + wrong
    print("strict=%-5s correct %3d (%.1f%%)  wrong %3d (%.1f%%)  abstain %3d (%.1f%%)  precision %.1f%%"
          % (strict, ok, 100*ok/n, wrong, 100*wrong/n, abst, 100*abst/n,
             100*ok/answered if answered else 0), flush=True)
