"""The 17% with no extractable candidate: why?"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from rebar_system import RebarSystem, parse_question

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
S = RebarSystem(doc)
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:200]

shown = 0
for it in pairs:
    p = parse_question(it["q"])
    if not p["subject"]:
        continue
    occ = S.search_entity(p["subject"])
    vals = [S.extract_at(o, p["subject"], p["verbs"], p["kin"]) for o in occ]
    if any(vals):
        continue
    if shown >= 8:
        break
    shown += 1
    print("Q: %-42s want %-11s" % (it["q"][:42], it["a"]))
    print("   subject=%r verbs=%s kin=%s | occurrences=%d"
          % (p["subject"], (p["verbs"] or ["-"])[0], p["kin"], len(occ)))
    for o in occ[:2]:
        print("     %r" % doc[o:o + 70].decode("latin-1").replace("\n", " "))
    print()
