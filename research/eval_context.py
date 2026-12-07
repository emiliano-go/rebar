"""Does a context hint recover the ambiguity the bare question cannot resolve?

32 MB document; the question's passage is supplied as a hint, as a caller with a search hit or a
chapter would. This is the composable behaviour the review asked for, and it tests whether 21% -> 84%
is reachable WITHOUT handing the system a tiny document.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from rebar_system import RebarSystem

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
S = RebarSystem(doc)
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:200]

for label, use_ctx in (("no context", False), ("passage as context", True)):
    ok = wrong = abst = 0
    for it in pairs:
        a = S.answer(it["q"], context=it["passage"] if use_ctx else None)
        if a.abstained: abst += 1
        elif a.text and a.text.lower() == it["a"].lower(): ok += 1
        else: wrong += 1
    n = len(pairs)
    answered = ok + wrong
    print("%-20s correct %3d (%.1f%%)  wrong %3d (%.1f%%)  abstain %3d (%.1f%%)  precision %.1f%%"
          % (label, ok, 100*ok/n, wrong, 100*wrong/n, abst, 100*abst/n,
             100*ok/answered if answered else 0), flush=True)
print("CONTEXT-DONE", flush=True)
