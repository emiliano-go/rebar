"""Is the confidence score calibrated?

The controller returns confidence = (agreeing verified spans)/(all verified spans). If that number
means anything, accuracy should rise with it, and a threshold should be defensible. If it does not,
the field is decoration and should not be used to gate answers.
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from rebar_system import RebarSystem

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
S = RebarSystem(doc)
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:200]

bins = {}
for it in pairs:
    a = S.answer(it["q"], strict=False)        # allow majority decisions so confidence varies
    if a.abstained:
        continue
    band = round(a.confidence, 2)
    b = bins.setdefault(band, [0, 0])
    b[1] += 1
    if a.text and a.text.lower() == it["a"].lower():
        b[0] += 1

print("%-12s %-8s %-10s %s" % ("confidence", "answers", "correct", "accuracy"))
for band in sorted(bins):
    c, n = bins[band]
    print("%-12.2f %-8d %-10d %.0f%%" % (band, n, c, 100*c/n))
print("\n  calibration is meaningful if accuracy rises with confidence")
print("CONFIDENCE-DONE", flush=True)
