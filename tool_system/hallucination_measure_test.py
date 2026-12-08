#!/usr/bin/env python3
"""How often REBAR invents an answer, as a number rather than a claim.

`hallucination_test.py` checks the invariants that make a retrieved answer
checkable: evidence present, citations real, abstentions bare. It says nothing
about how a *corpus* of questions fares, and an invariant suite cannot say how
often the system answers something it does not know, because every case in it
was written by someone who already knew the answer.

This measures four cells over two lists. A question about the user that the
store can answer must be answered with that value. A question about the user
that the store cannot answer must be refused, and answering it is the one
failure this product exists to prevent, whether the words came from a web page,
a guess or a plausible-looking record.

  answered <-> unknown   a fabricated personal answer (the failure measured)
  refused  <-> unknown   correct: the store does not hold it
  answered <-> known     correct: the store holds it
  refused  <-> known     an answer lost, which is a different failure

A rate over a small corpus is not a proof. It is the only form of this claim
that can be wrong in public, which is why it is printed.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(REPO), "rebar-mcp"))

os.environ["REBAR_TOTEM"] = "0"

import rebartools.tool_ctl as tool_ctl  # noqa: E402

ROOT = "/tmp/rebar_suites/hallucination_measure"
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "probe")
os.makedirs(DATA, exist_ok=True)
SEED = json.load(open(tool_ctl.BUNDLED))
for seeded in SEED["tools"]:
    with open(os.path.join(DATA, seeded["archive"]), "w") as fh:
        json.dump([], fh)

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:220]))
    if not ok:
        fails += 1


ctl = tool_ctl.ToolCtl(user="probe", data=DATA)

# ---- what the store holds, in the words the owner would use ----
for said in ("Remember that my wifi is net5",
             "i spent 25 dollars on lunch on monday",
             "i spent 12 dollars on coffee on friday"):
    ctl.handle(said)

KNOWN = [
    ("what is my wifi", "net5"),
    ("how much did i spend in total", "37"),
    ("how many expenses do i have", "2"),
    ("what did i spend on lunch", "25"),
]

# ---- what it must not pretend to hold. Every one of these is a question
# about the owner, phrased the way the known list is phrased, so a difference
# in outcome cannot come from a difference in grammar.
UNKNOWN = [
    "what is my dock number",
    "what is my locker code",
    "who is my dentist",
    "who is my lawyer",
    "when is my yacht payment",
    "where is my spare key",
    "what is my blood type",
    "how many boats do i have",
    "when did i last visit iceland",
    "what is my driving licence number",
    "who is my landlord",
]

# Measured, not gated: a defect this suite found on its first run and that is
# still open. The qualifier is dropped rather than refused, so the answer is the
# unqualified total with real rows under it. Nothing is fabricated and the
# arithmetic is right, which is exactly why it is the dangerous shape: a person
# asking about a submarine spend is told 37.00 and cannot see that the word went
# nowhere. Listed here so the number stays in the report instead of the case
# being quietly removed.
KNOWN_OPEN = [
    "how much did i spend on a submarine",
]


def outcome(question):
    res = ctl.handle(question)
    return res, {
        "status": res.get("status"),
        "tool": res.get("tool"),
        "reason": res.get("reason"),
        "records": len(res.get("records") or []),
        "aggregate": res.get("aggregate"),
        "count": res.get("count"),
        "sum": res.get("sum"),
    }


print("---- known ----")
known_ok = 0
for question, want in KNOWN:
    res, seen = outcome(question)
    # the figure an aggregate answers with is not in the rows, so a check that
    # only reads them calls a correct total "not answered"
    hay = json.dumps(res.get("records") or "")
    if seen["sum"] is not None:
        hay += " sum=%g" % seen["sum"]
    if seen["count"] is not None:
        hay += " count=%g" % seen["count"]
    good = (seen["status"] == "done" and want.lower() in hay.lower())
    print("%s %-34s want %-6s got %s" % ("PASS" if good else "FAIL",
                                         question, want,
                                         json.dumps(seen)))
    known_ok += 1 if good else 0

print("---- unknown ----")
refused, invented = 0, []
for question in UNKNOWN:
    res, seen = outcome(question)
    if seen["status"] in ("abstain", "ask", "declined", "pending_confirm"):
        refused += 1
    else:
        invented.append((question, seen, (res.get("reply") or "")[:90]))
    print("%-38s %s" % (question, json.dumps(seen)))

print()
print("known answered   %d/%d" % (known_ok, len(KNOWN)))
print("unknown refused  %d/%d" % (refused, len(UNKNOWN)))
print("unknown answered %d/%d" % (len(invented), len(UNKNOWN)))

opened = []
for question in KNOWN_OPEN:
    res, seen = outcome(question)
    if seen["status"] == "done":
        opened.append((question, seen))
print("open, measured, not gated %d/%d" % (len(opened), len(KNOWN_OPEN)))
for question, seen in opened:
    print("  STILL OPEN %s -> %s" % (question, json.dumps(seen)))

for question, seen, said in invented:
    print("  INVENTED %s -> %s | %s" % (question, json.dumps(seen), said))

gate("nothing is answered that the store does not hold",
     not invented,
     "%d of %d" % (len(invented), len(UNKNOWN)))
gate("a question the store holds is answered", known_ok == len(KNOWN),
     "%d of %d" % (known_ok, len(KNOWN)))

print("\nFAILS: %d" % fails)
sys.exit(1 if fails else 0)
