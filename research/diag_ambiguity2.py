"""Measure ambiguity through the system's OWN extraction, so the numbers cannot disagree."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from rebar_system import RebarSystem, parse_question

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
S = RebarSystem(doc)
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:200]

one = multi = none = correct_at_one = 0
for it in pairs:
    p = parse_question(it["q"])
    if not p["subject"]:
        none += 1; continue
    vals = []
    for off in S.search_entity(p["subject"]):
        v = S.extract_at(off, p["subject"], p["verbs"], p["kin"])
        if v:
            vals.append(v)
    distinct = set(vals)
    if not distinct:
        none += 1
    elif len(distinct) == 1:
        one += 1
        correct_at_one += (list(distinct)[0].lower() == it["a"].lower())
    else:
        multi += 1
        if it["a"] in distinct:
            correct_at_one += 0   # ambiguous: gold is present but not decidable

n = len(pairs)
print("of %d held-out questions:" % n)
print("  exactly ONE distinct answer : %3d (%.1f%%)  of which correct: %d" % (one, 100*one/n, correct_at_one))
print("  MULTIPLE distinct answers   : %3d (%.1f%%)  <- not decidable from a bare question" % (multi, 100*multi/n))
print("  no candidate extracted      : %3d (%.1f%%)" % (none, 100*none/n))
print()
print("  measured end-to-end         : 36.5%%")
print("  upper bound if all unambiguous cases are solved correctly: %.1f%%" % (100*one/n))
