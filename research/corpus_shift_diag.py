"""Was the corpus-shift test actually hard? Break the 129 down by what the guards had to do."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebar_system import RebarSystem, parse_question, ROLE_STOP

book = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_paper/bom.txt")
doc = open(book, "rb").read()
S = RebarSystem(doc)
qs = json.load(open("corpus_shift_questions.json"))
print("questions: %d" % len(qs), flush=True)

buckets = {"role-guard": [0, 0], "frequent>=20": [0, 0], "mid 5-19": [0, 0], "rare <5": [0, 0]}
reasons = {}
for it in qs:
    p = parse_question(it["q"])
    subj = p["subject"]
    a = S.answer(it["q"])
    ok = (not a.abstained) and a.text and a.text.lower() == it["a"].lower()
    if subj and subj.lower() in ROLE_STOP:
        k = "role-guard"
    else:
        h = len(S.search_entity(subj)) if subj else 0
        k = "frequent>=20" if h >= 20 else ("mid 5-19" if h >= 5 else "rare <5")
    buckets[k][0] += 1
    if ok:
        buckets[k][1] += 1
    if a.abstained:
        r = (getattr(a, "reason", None) or "abstain")[:60]
        reasons[r] = reasons.get(r, 0) + 1

print("%-14s %-6s %-6s" % ("subject class", "asked", "correct"), flush=True)
for k, (n, ok) in buckets.items():
    print("%-14s %-6d %-6d" % (k, n, ok), flush=True)
print("\nabstain reasons (top):", flush=True)
for r, c in sorted(reasons.items(), key=lambda x: -x[1])[:8]:
    print("  %3d  %s" % (c, r), flush=True)
