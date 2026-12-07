"""Among questions with exactly ONE valid answer, where does the system still fail?

Those failures are real bugs, not ambiguity. Anything fixed here is a genuine accuracy gain.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from rebar_system import RebarSystem, parse_question

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
S = RebarSystem(doc)
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:200]

shown = 0
tot_uni = ok_uni = 0
seen = set()
for it in pairs:
    p = parse_question(it["q"])
    if not p["subject"]:
        continue
    vals = []
    for off in S.search_entity(p["subject"]):
        g = S.extract_at(off, p["subject"], p["verbs"], p["kin"])
        if g: vals.append(g[0])
    if len(set(vals)) != 1:
        continue
    key = (p["subject"], it["a"])
    if key in seen:            # same fact asked several ways: count once
        continue
    seen.add(key)
    tot_uni += 1
    a = S.answer(it["q"])
    if not a.abstained and a.text and a.text.lower() == it["a"].lower():
        ok_uni += 1
        continue
    if shown < 8:
        shown += 1
        print("Q: %-40s want %-11s" % (it["q"][:40], it["a"]))
        print("   unique extracted value: %-11s | system said: %r (%s)"
              % (list(set(vals))[0], a.text, "abstained: " + a.reason if a.abstained else a.method))
        for off in S.search_entity(p["subject"])[:2]:
            print("     %r" % doc[off:off + 64].decode("latin-1").replace("\n", " "))
        print()

print("unique-fact questions: %d | correct: %d (%.0f%%)" % (tot_uni, ok_uni, 100*ok_uni/tot_uni if tot_uni else 0))
