"""Is the 41.5-point retrieval gap closable, or irreducible?

For each held-out question, count how many DISTINCT answers the document actually contains for that
subject and relation. If two Seraiahs each begat a different son, no retrieval algorithm can choose
between them from a bare question - the information is not present. That fraction is the floor.
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from rebar_system import parse_question, VERB_FAMILY

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
low = doc.lower()
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:200]

def values_for(subject, verbs, kin):
    vals = []
    pat = (" " + subject + " ").encode()
    i = 0
    while True:
        j = low.find(pat, i)
        if j < 0: break
        i = j + 1
        seg = doc[j:j + 200]              # ORIGINAL case: names are capitalised, low is not
        segl = seg.lower()
        for f in (verbs or []):
            m = re.search(rb"\b" + f.encode() + rb"\s+([A-Za-z]+)", segl)
            if m:
                v = seg[m.start(1):m.end(1)].decode("latin-1")
                if v[:1].isupper():
                    vals.append(v)
                break
    return vals

uniq1 = mult = zero = 0
for it in pairs:
    p = parse_question(it["q"])
    if not p["subject"]:
        zero += 1; continue
    vals = values_for(p["subject"], p["verbs"], p["kin"])
    n = len(set(vals))
    if n == 0: zero += 1
    elif n == 1: uniq1 += 1
    else: mult += 1

print("of %d held-out questions:" % len(pairs))
print("  exactly ONE distinct answer in the document : %3d (%.0f%%)  <- solvable" % (uniq1, 100*uniq1/len(pairs)))
print("  MULTIPLE distinct answers (ambiguous)       : %3d (%.0f%%)  <- needs context" % (mult, 100*mult/len(pairs)))
print("  no answer found                             : %3d (%.0f%%)" % (zero, 100*zero/len(pairs)))
print()
print("  current end-to-end accuracy                 : 36.5%")
print("  ceiling if every solvable case were solved  : %.0f%%" % (100*(uniq1+zero*0)/len(pairs)))
