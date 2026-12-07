"""Why do 78.5% of questions abstain? Show the actual reason for the first ten."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from rebar_system import RebarSystem, parse_question

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
S = RebarSystem(doc)
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:40]

shown = 0
for it in pairs:
    a = S.answer(it["q"])
    if a.abstained and shown < 10:
        p = parse_question(it["q"])
        occ = S.search_entity(p["subject"]) if p["subject"] else []
        print("Q: %-40s want %-11s" % (it["q"][:40], it["a"]))
        print("   subject=%r verbs=%s kin=%s | entity occurrences in doc: %d"
              % (p["subject"], (p["verbs"] or ["-"])[0], p["kin"], len(occ)))
        print("   reason: %s" % a.reason)
        for off in occ[:3]:
            print("     at %d: %r" % (off, doc[off:off + 60].decode("latin-1").replace("\n", " ")))
        print()
        shown += 1
