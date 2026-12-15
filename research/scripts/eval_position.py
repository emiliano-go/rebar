"""P9 part two: does WHERE the facts sit in the document change the answer rate?

The review listed position (beginning / middle / end / randomly distributed) as a required variation.
The 32 MB document is rebuilt with the KJV at three placements and the same questions are asked.
A byte-search retriever should be position invariant; this tests that claim rather than assuming it.
"""
import json
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebar_system import RebarSystem
from common import build_doc

DIR = os.path.dirname(os.path.abspath(__file__))

pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:100]

print("%-8s %-12s %-8s %-9s %-9s %s" % ("position", "kjv offset", "correct", "wrong", "abstain", "p99 ms"), flush=True)
rows = []
for where in ("start", "middle", "end"):
    doc, meta = build_doc(32, where)
    off = meta["kjv_offset"]
    S = RebarSystem(doc)
    ok = wrong = abst = 0
    lat = []
    for it in pairs:
        t0 = time.perf_counter()
        a = S.answer(it["q"])
        lat.append((time.perf_counter() - t0) * 1000)
        if a.abstained:
            abst += 1
        elif a.text and a.text.lower() == it["a"].lower():
            ok += 1
        else:
            wrong += 1
    lat.sort()
    p99 = lat[int(0.99 * len(lat)) - 1]
    n = len(pairs)
    print("%-8s %-12s %-8s %-9s %-9s %.1f"
          % (where, "%d MB" % round(off / 1e6), "%d/%d=%.0f%%" % (ok, n, 100*ok/n),
             "%d (%.0f%%)" % (wrong, 100*wrong/n), "%d (%.0f%%)" % (abst, 100*abst/n), p99), flush=True)
    rows.append(dict(position=where, offset_mb=off / 1e6, correct=ok, wrong=wrong, abstain=abst))
json.dump(rows, open("eval_position.json", "w"), indent=1)
spread = max(r["correct"] for r in rows) - min(r["correct"] for r in rows)
print("\n  spread across positions: %d questions out of %d" % (spread, len(pairs)), flush=True)
print("POSITION-DONE", flush=True)
