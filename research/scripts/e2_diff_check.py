"""E2 follow-up: the consumer diff question, answered by the controller's new diff type.

The three regression graders skip this item (it is flagged needs_model, so it was never
graded). This script grades it directly against its gold keys. Context: E2 measured the
model path at 0 - a 24-byte continuation surfaces neither 450 nor 'five' - while the gold
("300->450, 3->5 weeks") is two extractions plus a comparison, which is the controller's job.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import consumer_extract as CE
from lexical_index import LexicalIndex

L = LexicalIndex(CE.TILE, method="bm25", expand=True).build(CE.doc)
ctx = {"doc": CE.doc, "tile": CE.TILE, "spans": CE.SPANS}
q = "What changed between proposal v1 and v2?"
kind, val, span = CE.answer(q, L, ctx)
keys = ["300", "450", "3", "5"]
hit = all(k in str(val) for k in keys)
print("q:     %s" % q)
print("kind:  %s" % kind)
print("val:   %s" % val)
print("gold keys 300/450/3/5 present: %s" % hit)
print("DIFF-CHECK %s" % ("PASS" if hit and kind == "answer" else "FAIL"))
