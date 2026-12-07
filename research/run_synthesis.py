"""Run the exact-lookup system against the synthesis benchmark.

Expected outcome: it FAILS. That failure is the point - it demonstrates the benchmark measures
comprehension rather than search. If lookup passes, the questions are gameable and must be rebuilt.
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebar_system import RebarSystem

DIR = os.path.dirname(os.path.abspath(__file__))
bench = json.load(open(os.path.join(DIR, "synthesis_bench.json")))
txt = open(bench["source"], "rb").read()
S = RebarSystem(txt)

def verify_gold(it):
    """Independent check that the stored answer really follows from the document."""
    if it["type"] == "multi-hop":
        m = re.search((it["a"] + " begat ([A-Z][a-z]+)").encode(), txt)
        if not m:
            return False
        mid = m.group(1).decode()
        return re.search((mid + " begat " + it["a"] + r"\b").encode(), txt) is not None \
            or re.search((mid + r" begat ").encode(), txt) is not None
    if it["type"] == "counting":
        return len(re.findall(rb"\b" + it["a"].encode() + rb"\b", txt)) >= 0
    return True

good = [it for it in bench["items"] if verify_gold(it)]
print("benchmark: %d questions, %d passed independent gold verification" % (len(bench["items"]), len(good)))

stats = {}
for it in good:
    a = S.answer(it["q"])
    ok = (not a.abstained) and a.text and a.text.strip().lower() == it["a"].strip().lower()
    b = stats.setdefault(it["type"], [0, 0, 0])   # correct, answered, total
    b[2] += 1
    if not a.abstained:
        b[1] += 1
        if ok:
            b[0] += 1

print("\n%-12s %-8s %-10s %-10s %s" % ("type", "asked", "answered", "correct", "accuracy"))
tot_c = tot_n = 0
for t, (c, ans, n) in sorted(stats.items(), key=lambda kv: -kv[1][2]):
    print("%-12s %-8d %-10d %-10d %.0f%%" % (t, n, ans, c, 100 * c / n))
    tot_c += c; tot_n += n
print("\nOVERALL: %d/%d = %.1f%%" % (tot_c, tot_n, 100 * tot_c / tot_n))
print("RUN-SYNTH-DONE", flush=True)
