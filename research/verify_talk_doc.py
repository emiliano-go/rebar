"""Verify TALK-ANSWER-THINK.md against report.md.

Why this exists: the note quotes measurements from report sections and cites six
arXiv identifiers that were checked on 30/11/26. Both are the kind of claim that
rots silently — a section gets revised, a number moves, and the note keeps
quoting the old one. So every quoted number must still appear in report.md, every
section reference must still be a heading, and every identifier the note leans on
for a claim must be one that was actually resolved.

    REBAR_DEV=cpu python verify_talk_doc.py
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(ROOT, "TALK-ANSWER-THINK.md")
REPORT = os.path.join(ROOT, "report.md")

checks = 0
fails = []


def check(cond, msg):
    global checks
    checks += 1
    if not cond:
        fails.append(msg)


doc = open(DOC).read()
rep = open(REPORT).read()

# ---- 1. every measurement the note quotes must still be in the report -------
for num in ("0.109", "1.000", "0.9375", "1,023", "1,152", "8,541,952"):
    check(num in doc, "note does not quote %r" % num)
    check(num in rep, "report no longer contains %r, so the note is stale" % num)

# The two speed figures come from a bench run, not from a report section, so they
# are checked for provenance instead: the row that carries them must say so.
speeds = [ln for ln in doc.splitlines() if "kB/s" in ln or "B/s" in ln]
check(len(speeds) == 1, "expected exactly one speeds row, found %d" % len(speeds))
check(speeds and "bench" in speeds[0], "the speeds row does not name its source")
for num in ("135 B", "35 kB"):
    check(num in doc, "note lost the speed %r" % num)

# ---- 2. every section the note points at must still be a heading ------------
for sec in ("75", "79", "81", "87", "90", "92"):
    check(("### %s." % sec) in rep, "report has no section %s" % sec)
    check(("§%s" % sec) in doc, "note does not cite section %s" % sec)

# ---- 3. the six identifiers resolved on 30/11/26 ------------------------------
for aid in ("1502.05698", "2112.00114", "2210.10749",
            "2301.11796", "2502.05171", "2412.06769"):
    check(aid in doc, "note lost its citation of %s" % aid)

# the two older ones the note says are already in the report's ledger
for aid in ("2305.11206", "2502.02737"):
    check(aid in rep, "%s is not in the report source ledger" % aid)

# ---- 4. the structure the reader navigates by -------------------------------
for h in ("## 1. What is already measured", "## 2. The literature",
          "## 3. The finding, stated once", "## 4. What this says to stop doing",
          "## 5. Falsifiers", "## 6. The plan", "## 7. Verified vs assumed"):
    check(h in doc, "note is missing the heading %r" % h)

# three falsifiers, each with a condition and a consequence
check(doc.count("If ") >= 3, "the falsifiers section lost its conditions")

# the corpus name in the plan must be a file name, not prose
check("rebar/xqa.py" in doc, "the plan does not name the corpus file")
check("xbab i" not in doc, "the typo came back")

# ---- 5. the note must not present an untested thing as measured -------------
uncertain = doc[doc.index("## 7. Verified vs assumed"):]
check("Assumed" in uncertain, "the note does not separate assumptions")
for word in ("that bAbI's task shape transfers", "five phrasings is enough"):
    check(word in uncertain, "the note drops the assumption %r" % word)

print("TALK-ANSWER-THINK.md: %d checks" % checks)
if fails:
    for f in fails:
        print("FAIL %s" % f)
    sys.exit(1)
print("OK %d checks" % checks)
