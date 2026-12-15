"""P9: does the system degrade as the document grows?

The review asked for context lengths of 1 / 4 / 8 / 16 / 32 MB with latency and memory reported. The
KJV is always embedded so the facts are present at every size; stories fill the rest.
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

print("%-8s %-8s %-10s %-8s %-8s %-9s %-9s %s"
      % ("size", "tiles", "index MB", "build s", "correct", "wrong", "abstain", "p99 ms"), flush=True)
rows = []
for mb in (1, 4, 8, 16, 32):
    doc, _ = build_doc(mb)
    t0 = time.perf_counter()
    S = RebarSystem(doc)
    bt = time.perf_counter() - t0
    ok = wrong = abst = 0
    lat = []
    for it in pairs:
        t1 = time.perf_counter()
        a = S.answer(it["q"])
        lat.append((time.perf_counter() - t1) * 1000)
        if a.abstained:
            abst += 1
        elif a.text and a.text.lower() == it["a"].lower():
            ok += 1
        else:
            wrong += 1
    lat.sort()
    p99 = lat[min(len(lat) - 1, int(0.99 * len(lat)))]
    n = len(pairs)
    print("%-8s %-8d %-10.1f %-8.1f %-8s %-9s %-9s %.1f"
          % ("%d MB" % mb, S.index.keys.shape[0],
             (S.index.keys.nbytes + S.lex.footprint()["mb"] * 1e6) / 1e6, bt,
             "%d/%d=%.0f%%" % (ok, n, 100 * ok / n), "%d (%.0f%%)" % (wrong, 100 * wrong / n),
             "%d (%.0f%%)" % (abst, 100 * abst / n), p99), flush=True)
    rows.append(dict(size=mb, tiles=int(S.index.keys.shape[0]), correct=ok, wrong=wrong,
                     abstain=abst, p99=p99, build_s=bt))
json.dump(rows, open("eval_sizes.json", "w"), indent=1)
print("\nSIZE-SWEEP-DONE", flush=True)
