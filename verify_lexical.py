"""Regression checks for the lexical index scorers.

L1 exists because of a real bug: a CSR column slice returns COLUMN positions, so bm25 scored
every query onto tile 0 and retrieval read 0/150 while tfidf read 45%. A control tile that MUST
rank first catches that class of failure in one line.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lexical_index import LexicalIndex

TILE = 64
MARKER = b"zzuniquezz"
plain = (b"filler words about daily things\n" * 20)
doc = plain + b"alpha beta gamma\n" * 20 + MARKER + b" target words here\n" + b"more filler text\n" * 20
gold = doc.index(MARKER) // TILE

fails = 0
total = 0
def check(name, ok, detail=""):
    global fails, total
    total += 1
    if not ok:
        fails += 1
    print("%-46s %-4s %s" % (name, "ok" if ok else "FAIL", detail))

L_bm = LexicalIndex(TILE, method="bm25", expand=True).build(doc)
L_tf = LexicalIndex(TILE).build(doc)

got = L_bm.search("zzuniquezz target", k=3)
check("L1 bm25 control tile ranks first", got and got[0][0] == gold,
      "gold %d got %s" % (gold, [t for t, s in got]))
got = L_tf.search("zzuniquezz target", k=3)
check("L2 tfidf control tile ranks first", got and got[0][0] == gold,
      "gold %d got %s" % (gold, [t for t, s in got]))
exp = LexicalIndex._expand_tokens(["charge"])
check("L3 expansion adds inflections", "charged" in exp and "charges" in exp,
      "charge -> %s" % sorted(exp)[:5])
back = LexicalIndex._expand_tokens(["charged"])
check("L3b expansion strips back", "charge" in back, "charged -> contains charge")
check("L4 defaults unchanged", L_tf.method == "tfidf" and not L_tf.expand,
      "method=%s expand=%s" % (L_tf.method, L_tf.expand))
print("%d checks, %d failed" % (total, fails), flush=True)
raise SystemExit(1 if fails else 0)
