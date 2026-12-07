"""Which corpus-1 item does the v5 grader mark wrong? Print the grader's own verdict per item."""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import consumer_extract as CE
from lexical_index import LexicalIndex
L = LexicalIndex(CE.TILE, method="bm25", expand=True).build(CE.doc)
for it in CE.BENCH:
    if it.get("needs_model"): continue
    kind, val, span = CE.answer(it["q"], L, {"doc": CE.doc, "tile": CE.TILE, "spans": CE.SPANS})
    g = it["gold"] or ""
    gpart = g.split("=")[-1] if it["type"] == "inference" else g
    keys = re.findall(r"\d{2}/\d{2}/\d{2}|\d+", gpart)
    if kind in ("abstain", "conflict"):
        good = (it["type"] == "unanswerable" and kind == "abstain") or \
               (it["type"].endswith("(conflict)") and kind == "conflict")
    else:
        good = all(k in str(val) for k in keys) if keys else str(val) in g
    print("%-5s type=%-16s keys=%-28s kind=%-8s val=%s" %
          ("OK" if good else "FAIL", it["type"], keys, kind, str(val)[:40]))
    if not good:
        print("      gold=%r" % g)
