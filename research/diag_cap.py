"""Which abstentions are genuinely cap-blocked, and what does lifting the cap do?

Compares the REAL answer() decision logic with search_entity capped at 200 (shipped) versus
uncapped, question by question. The point is to see flips in BOTH directions before
touching the code: cap-blocked golds we would gain, and new spurious extractions that
could turn into wrong answers (the 0-wrong gate decides, not this preview).
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rebar_system
from rebar_system import RebarSystem

qs = json.load(open("corpus_shift_questions.json"))
raw = open("_paper/bom.txt", encoding="utf-8", errors="ignore").read()
doc = raw.encode("utf-8", errors="ignore")
S = RebarSystem(doc)

orig = RebarSystem.search_entity
def full(self, name, limit=200):
    hit = self._name_pos.get(name.lower())
    return list(hit) if hit is not None else []

def outcome(a):
    if a.abstained:
        return "abstain:" + (a.reason or "?")[:28]
    if a.text and a.spans:
        return ("correct" if a.text.lower() == GOLD.lower() else "wrong:" + a.text)
    return "abstain:none"

flips_gain, flips_risk, unchanged = [], [], []
for it in qs:
    GOLD = it["a"]
    RebarSystem.search_entity = orig
    a1 = S.answer(it["q"])
    RebarSystem.search_entity = full
    t0 = time.perf_counter()
    a2 = S.answer(it["q"])
    dt = (time.perf_counter() - t0) * 1000
    RebarSystem.search_entity = orig
    o1, o2 = outcome(a1), outcome(a2)
    if o1 == o2:
        unchanged.append((o1, it["q"], dt))
        continue
    row = (it["q"], o1, o2, "%.0fms" % dt)
    if o2.startswith("correct"):
        flips_gain.append(row)
    else:
        flips_risk.append(row)

print("questions: %d | unchanged: %d | gain: %d | risk/other: %d" %
      (len(qs), len(unchanged), len(flips_gain), len(flips_risk)))
print("\n=== GAIN (abstain -> correct) ===")
for q, o1, o2, dt in flips_gain:
    print("  %s\n    %s -> %s (%s)" % (q, o1, o2, dt))
print("\n=== RISK (anything else that changed) ===")
for q, o1, o2, dt in flips_risk:
    print("  %s\n    %s -> %s (%s)" % (q, o1, o2, dt))
lat = sorted((u[2] for u in unchanged), reverse=True)
if lat:
    print("\nuncapped answer() latency: max %.1f ms | p90 %.1f ms" % (lat[0], lat[int(0.9*len(lat))]))
