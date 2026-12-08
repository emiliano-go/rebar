"""Abstention quality: when the system refuses, is the refusal justified?

An abstention can be right (the document genuinely does not determine the answer) or wrong (the answer
was there and the system missed it). Counting them together hides which one dominates, and the review
asked specifically for abstention to be measured rather than assumed correct.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from rebar_system import RebarSystem, parse_question

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
S = RebarSystem(doc)
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:200]

ambiguous = no_candidate = verify_fail = other = 0
for it in pairs:
    a = S.answer(it["q"])
    if not a.abstained:
        continue
    r = a.reason.lower()
    if "ambiguous" in r:
        ambiguous += 1
    elif "no span" in r or "no entity" in r:
        no_candidate += 1
    elif "verif" in r:
        verify_fail += 1
    else:
        other += 1

n = len(pairs)
abst = ambiguous + no_candidate + verify_fail + other
print("questions: %d | abstained: %d (%.0f%%)" % (n, abst, 100*abst/n))
print("  justified (document genuinely ambiguous) : %3d (%.0f%% of abstentions)"
      % (ambiguous, 100*ambiguous/abst))
print("  extraction miss (answer was there)       : %3d (%.0f%% of abstentions)"
      % (no_candidate, 100*no_candidate/abst))
print("  verification failure                     : %3d" % verify_fail)
print("  other                                    : %3d" % other)
print("ABSTENTION-DONE", flush=True)
