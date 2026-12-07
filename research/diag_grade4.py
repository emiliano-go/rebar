"""Diagnostic: grade every corpus-1 row explicitly to find which one the full-anchor guard broke."""
import re, sys

sys.path.insert(0, ".")
import consumer_extract as CE

L = CE.LexicalIndex(CE.TILE, method="bm25", expand=True).build(CE.doc)
ctx = {"doc": CE.doc, "tile": CE.TILE, "spans": CE.SPANS}
for it in CE.BENCH:
    if it.get("needs_model"):
        continue
    kind, val, span = CE.answer(it["q"], L, ctx)
    g = it["gold"] or ""
    gpart = g.split("=")[-1] if it["type"] == "inference" else g
    keys = re.findall(r"\d{2}/\d{2}/\d{2}|\d+", gpart)
    if kind in ("abstain", "conflict"):
        good = (it["type"] == "unanswerable" and kind == "abstain")
        mark = "OK" if good else "ABST"
    else:
        good = all(k in str(val) for k in keys) if keys else (str(val) in g or g in str(val))
        mark = "OK" if good else "WRONG"
    print("%-11s %-56s %-13s gold=%r val=%r" % (mark, it["q"][:56], it["type"], gpart[:34], str(val)[:34]))
