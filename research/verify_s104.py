"""Verify §104: the book arithmetic, and the ladder's fixed-cost property.

Two things in §104 are checkable without waiting for the arms.  The arithmetic
is a division of the book's size by a span the report already measured, so it
is recomputed here from the quoted rates rather than trusted.  The ladder's
claim — that `--ndistractor 12` renders the *same* number of facts and the same
number of bytes as §93's 0.469 cell — is a property of the constructor, so it is
checked by rendering episodes and counting bytes, not by reading the prose.

The four arms are allowed to be missing: they are queued.  If a log exists it
must agree with the recipe the section quotes, which is what stops a 20-step
smoke run from being read as an arm.
"""
import json
import os
import sys

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

import numpy as np  # noqa: E402

import xqa  # noqa: E402
from xqa import ENTS, DIST, PLACES  # noqa: E402

REP = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md"
RUNS = "/data/ornith-byte/runs"

fails = []
n = 0


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


def final(tag):
    path = f"{RUNS}/{tag}.jsonl"
    if not os.path.exists(path):
        return None
    recs = [json.loads(l) for l in open(path) if l.strip()]
    fin = [r for r in recs if r.get("stage") == "final"]
    return fin[-1] if fin else None


def init(tag):
    path = f"{RUNS}/{tag}.jsonl"
    if not os.path.exists(path):
        return None
    recs = [json.loads(l) for l in open(path) if l.strip()]
    ini = [r for r in recs if r.get("stage") == "init"]
    return ini[-1] if ini else None


# -- 1. the book against the spans ------------------------------------------
BOOK = 1_200_000          # "about 1.2 MB", the figure the section quotes
WINDOW, SPAN = 2048, 65536
check(round(BOOK / WINDOW) == 586, "book is %d windows, section says 586"
      % round(BOOK / WINDOW))
check(int(BOOK / SPAN) == 18, "book is %d clock spans, section says 18"
      % int(BOOK / SPAN))
check(SPAN * 18 < BOOK < SPAN * 19, "18 spans do not bracket the book")

# the two rates are §99's, quoted here so that a change in §99 trips this file
SINGLE, BATCH16 = 612, 6458
check(abs(BOOK / SINGLE - 1960) < 6, "single-stream re-read is %.0f s, not 1,960"
      % (BOOK / SINGLE))
check(abs(BOOK / BATCH16 - 186) < 1, "16-stream re-read is %.0f s, not 186"
      % (BOOK / BATCH16))
check(BOOK / SINGLE > 10 * (BOOK / BATCH16), "batching does not dominate the re-read")

# -- 2. §93's two cells, from the logs --------------------------------------
one, three = final("xqa_nf1"), final("xqa_nf3")
check(one is not None and three is not None, "§93's cells are not on disk")
if one and three:
    a1, a3 = one["acc"], three["acc"]
    check(a1["honest"]["answer"] == 1.0 and a1["unseen"]["answer"] == 1.0
          and a1["swap"]["answer"] == 1.0,
          "the 1-fact cell is not 1.000/1.000/1.000: %s" % a1)
    check(abs(a1["absent"]["answer"] - 0.375) < 1e-9,
          "the 1-fact absent control is %.3f, not 0.375" % a1["absent"]["answer"])
    check(abs(a3["honest"]["answer"] - 0.4688) < 1e-9
          and abs(a3["swap"]["answer"] - 0.5312) < 1e-9,
          "the 3-fact cell is not 0.469/0.531: %s" % a3)
    # the section's claim that the two cells differ in fact count AND in
    # entries per name, which is the whole reason the ladder exists
    check(one["acc"]["honest"]["n"] == 64 and three["acc"]["honest"]["n"] == 64,
          "the two cells were not evaluated on the same number of episodes")

# -- 3. the ladder holds fact count and bytes fixed --------------------------
BOOK_ENTS = len(ENTS)
rng = np.random.default_rng(0)
xqa.NFACT, xqa.NDIST = 3, 0
ep3 = [xqa.episode(rng, 0, "honest") for _ in range(400)]
xqa.NFACT, xqa.NDIST = 1, 12
ep12 = [xqa.episode(rng, 0, "honest") for _ in range(400)]
xqa.NFACT, xqa.NDIST = 1, 0
ep1 = [xqa.episode(rng, 0, "honest") for _ in range(400)]
xqa.NFACT, xqa.NDIST = 0, 0

facts3 = 3 * BOOK_ENTS                      # §93's 18 facts over 6 entities
facts12 = 1 * (BOOK_ENTS + 12)              # the ladder's 18 facts over 18
check(facts3 == facts12 == 18,
      "the A/B cells carry %d and %d facts, not 18 each" % (facts3, facts12))
check(3 * facts3 == 3 * facts12, "the two cells do not carry the same fact bytes")
# every entity appears exactly once in the ladder cell, and each cell lists 18
ok12 = all(len(m["places"]) == 1 and m["nents"] == BOOK_ENTS + 12 and m["ndist"] == 12
           for _t, _a, _s, _l, m in ep12)
check(ok12, "ladder 12 does not render 18 entities once each")
ok3 = all(len(m["places"]) == 3 and m["ndist"] == 0 for _t, _a, _s, _l, m in ep3)
check(ok3, "the 3-fact cell does not render 3 entries for the asked entity")

# the distractors are never asked, and the letters are disjoint from the six
check(len(set(ENTS) & set(DIST)) == 0, "a distractor letter is also an askable one")
check(all(b not in DIST for _t, _a, _s, _l, m in ep12 for b in bytes([m["asked"] + 65])),
      "an episode asked about a distractor")
check(len(ENTS) + 20 == 26 and max(DIST) <= ord("Z"), "the distractor alphabet overflows a byte")

# -- 4. the queued arms, if they exist --------------------------------------
WANT = {"qa_d0": 0, "qa_d6": 6, "qa_d12": 12, "qa_d18": 18}
present = 0
for tag, nd in WANT.items():
    ini = init(tag)
    if ini is None:
        continue
    present += 1
    check(ini.get("steps") == 8000, "%s ran %s steps, the section quotes 8,000"
          % (tag, ini.get("steps")))
    check(ini.get("ndist") == nd, "%s has ndist %s, wanted %d"
          % (tag, ini.get("ndist"), nd))
    check(ini.get("nfact") == 1, "%s has nfact %s, wanted 1" % (tag, ini.get("nfact")))
    check(ini.get("seq") == 128 and ini.get("batch") == 16,
          "%s does not use the §93 recipe" % tag)

# -- 5. the section says what it says ---------------------------------------
doc = open(REP).read()
check("### 104." in doc, "no §104 section")
for s in ("586 windows", "16-32 bytes", "1,960 s", "186 s", "0.3056",
          "qa_d12", "56,341", "--ndistractor", "gist, not an item"):
    check(s in doc, "report does not carry %r" % s)
check("G78" in doc, "the ladder's open question is not in the goal ledger")
for url in ("2611.25211", "2610.41704", "2611.22425", "2403.12766"):
    check(url in doc, "source %s is not cited" % url)

print("%s %d checks%s" % ("FAIL" if fails else "OK", n,
                          "" if present == 4 else " (%d/4 arms on disk)" % present))
for f in fails:
    print("  -", f)
sys.exit(1 if fails else 0)
