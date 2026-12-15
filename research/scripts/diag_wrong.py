"""Which questions does the tile-fallback path answer WRONGLY, and why?"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from rebar_system import RebarSystem, parse_question

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:200]
S = RebarSystem(doc)
ok = wrong = abst = 0
for it in pairs:
    a = S.answer(it["q"])
    if a.abstained:
        abst += 1
        continue
    good = a.text and a.text.lower() == it["a"].lower()
    ok += good
    if not good:
        wrong += 1
        p = parse_question(it["q"])
        ent_in_doc = len(S.search_entity(p["subject"])) if p["subject"] else -1
        print("WRONG  %-42s gold=%-12s got=%-12s method=%-13s entity-hits=%d"
              % (it["q"][:42], it["a"], a.text, a.method, ent_in_doc), flush=True)
print("\nok %d | wrong %d | abstain %d" % (ok, wrong, abst), flush=True)
