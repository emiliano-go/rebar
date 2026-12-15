"""Evidence accuracy: when the system answers, is the cited span the RIGHT source?

The review distinguishes four things and asks for evidence correctness separately. An answer can be
correct while citing the wrong passage - the same name occurs in several verses - and that is a
different failure from answering wrongly. This separates them.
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

right_right = right_wrong_src = wrong = abst = 0
for it in pairs:
    a = S.answer(it["q"])
    if a.abstained:
        abst += 1
        continue
    pstart = doc.find(it["passage"].encode()[:80])
    pend = pstart + len(it["passage"]) if pstart >= 0 else -1
    evidence_ok = any(pstart <= sp.start < pend for sp in a.spans) if pstart >= 0 else False
    answer_ok = a.text and a.text.lower() == it["a"].lower()
    if answer_ok and evidence_ok:
        right_right += 1
    elif answer_ok:
        right_wrong_src += 1
    else:
        wrong += 1

n = len(pairs)
print("of %d held-out questions:" % n)
print("  correct answer AND correct source : %3d (%.1f%%)" % (right_right, 100*right_right/n))
print("  correct answer, WRONG source      : %3d (%.1f%%)  <- evidence failure, not answer failure"
      % (right_wrong_src, 100*right_wrong_src/n))
print("  wrong answer                      : %3d (%.1f%%)" % (wrong, 100*wrong/n))
print("  abstained                         : %3d (%.1f%%)" % (abst, 100*abst/n))
answered = right_right + right_wrong_src + wrong
print("\n  evidence accuracy among answers   : %d/%d = %.1f%%"
      % (right_right, answered, 100*right_right/answered if answered else 0))
print("EVIDENCE-DONE", flush=True)
