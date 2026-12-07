"""Break accuracy down by relation type, so a single number does not hide which patterns work."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from rebar_system import RebarSystem, parse_question

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
S = RebarSystem(doc)
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:200]

buckets = {}
for it in pairs:
    p = parse_question(it["q"])
    if p["kin"]:
        kind = "kinship (%s)" % p["kin"]
    elif p["verbs"]:
        kind = "verb: " + p["verbs"][0]
    else:
        kind = "unparsed"
    a = S.answer(it["q"])
    ok = (not a.abstained) and a.text and a.text.lower() == it["a"].lower()
    b = buckets.setdefault(kind, [0, 0, 0])   # correct, answered, total
    b[2] += 1
    if not a.abstained:
        b[1] += 1
        if ok: b[0] += 1

print("%-22s %-8s %-10s %s" % ("relation", "asked", "answered", "correct"))
for kind, (c, ans, tot) in sorted(buckets.items(), key=lambda kv: -kv[1][2])[:10]:
    print("%-22s %-8d %-10d %d/%d = %.0f%%" % (kind, tot, ans, c, tot, 100*c/tot))
print("RELATION-DONE", flush=True)
