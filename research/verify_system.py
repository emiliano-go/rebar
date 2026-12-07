"""Checks for the composable controller. Each one can fail.

  C1 provenance    every returned span's bytes match the document at its offsets
  C2 abstention    an entity absent from the document must abstain, never invent
  C3 determinism   the same question twice gives the same answer and offsets
  C4 ambiguity     when two entities share a name the system must not silently pick one
  C5 exactness     a known sentence is returned byte-for-byte from the supplied offset
  C6 footprint     index size matches tiles x dims x 2 bytes
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebar_system import RebarSystem
from eval_system import build_doc

fails = 0
total = 0
def check(name, ok, detail=""):
    global fails, total
    total += 1
    if not ok: fails += 1
    print("%-14s %-52s %s" % (name, detail, "ok" if ok else "FAIL"), flush=True)

doc, info = build_doc(32)
S = RebarSystem(doc)

# C1
qs = ["Who did Ram beget?", "Who did Cush beget?", "Who did Nahshon beget?"]
bad = 0
for q in qs:
    a = S.answer(q)
    if not a.abstained:
        bad += sum(0 if S.verify(s) else 1 for s in a.spans)
check("C1 provenance", bad == 0, "0 mismatched spans across %d answers" % len(qs))

# C2
a = S.answer("Who did Zorobabelthethird beget?")
check("C2 abstention", a.abstained and a.text is None, "absent entity -> %s" % a.reason)

# C3
a1, a2 = S.answer("Who did Ram beget?"), S.answer("Who did Ram beget?")
same = (a1.text == a2.text) and ([s.start for s in a1.spans] == [s.start for s in a2.spans])
check("C3 determinism", same, "identical answer and offsets on repeat")

# C4: 'Seraiah' has two distinct beget-children in the KJV
a = S.answer("Who did Seraiah beget?")
check("C4 ambiguity", a.abstained and "ambiguous" in a.reason,
      "two Seraiahs -> %s" % (a.reason or "ANSWERED %r" % a.text))

# C5: extract a name we can verify by hand
a = S.answer("Who did Cush beget?")
if not a.abstained:
    sp = a.spans[0]
    check("C5 exactness", doc[sp.start:sp.end].decode("latin-1") == a.text,
          "doc[%d:%d] == %r" % (sp.start, sp.end, a.text))
else:
    check("C5 exactness", False, "abstained unexpectedly")

# C7: the span must sit exactly where the relation was read, not at any later occurrence of the name
import re as _re
from rebar_system import parse_question, VERB_FAMILY
ok_adj = tot_adj = 0
for it in S.doc and [
    {"q": "Who did Ram beget?", "passage": None},
    {"q": "Who did Cush beget?", "passage": None},
    {"q": "Who did Nahshon beget?", "passage": None},
]:
    a = S.answer(it["q"])
    if a.abstained:
        continue
    p = parse_question(it["q"])
    for sp in a.spans:
        before = S.doc[max(0, sp.start - 20):sp.start].lower()
        tot_adj += 1
        ok_adj += any(f.encode() in before for f in (p["verbs"] or []))
check("C7 adjacency", tot_adj > 0 and ok_adj == tot_adj,
      "%d/%d spans sit directly after the relation verb" % (ok_adj, tot_adj))

# C8: a verified-range hint that is wrong must cause refusal, never a confident wrong answer
p_true = S.doc.find("And Cush begat Nimrod".encode())
a_ok = S.answer("Who did Cush beget?", within=(p_true, p_true + 60))
a_bad = S.answer("Who did Cush beget?", within=(p_true + 5000, p_true + 6000))
check("C8 range safety", (not a_ok.abstained) and a_bad.abstained,
      "true range answers %r | wrong range abstains (%s)" % (a_ok.text, a_bad.reason))

# C6
expect = S.index.keys.shape[0] * S.index.keys.shape[1] * 2
check("C6 footprint", expect == S.index.keys.nbytes,
      "%d tiles x %d dims x 2 B = %.1f MB" % (S.index.keys.shape[0], S.index.keys.shape[1],
                                              S.index.keys.nbytes / 1e6))
print("\n%d checks, %d failed" % (total, fails), flush=True)
raise SystemExit(1 if fails else 0)
