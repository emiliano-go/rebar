#!/usr/bin/env python3
"""facts-vs-archive precedence gates: a taught personal fact outranks the
loaded document archive for possessive what-is questions, and only those."""
import os
import json
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = tempfile.mkdtemp(prefix="rebar_prio_")
os.environ["REBAR_DATA_ROOT"] = TMP
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_TOTEM_PROJECT"] = TMP
import rebartools.tool_ctl as tool_ctl

FOLDER = os.path.join(TMP, "docs")
os.makedirs(FOLDER)
open(os.path.join(FOLDER, "office-policy.md"), "w").write(
    "Office policy: the office is open from 9 to 18. The office kitchen "
    "closes at 17. Office keys are held by the front desk.\n")

P = F = 0
def gate(name, ok, detail=""):
    global P, F
    print("%-4s %s%s" % ("PASS" if ok else "FAIL", name,
                         (" | " + detail) if detail and not ok else ""))
    if ok:
        P += 1
    else:
        F += 1

alice = tool_ctl.ToolCtl(user="alice", data=TMP)

r0 = alice.handle("read the documents in %s" % FOLDER)
gate("P0 archive loaded",
     r0.get("status") == "done" and r0.get("tool") == "docs", str(r0))

# a document answer for a bare (non-possessive) supported question shape
rd = alice.handle("what is the office policy")
gate("P1 doc question still answers from archive",
     rd.get("status") == "done" and rd.get("tool") == "docs", str(rd))

# teach a personal fact whose topic also appears in the archive
rt = alice.handle("remember that my office is on floor 3")
gate("P2 personal fact taught",
     rt.get("status") == "done" and rt["record"]["title"] == "office",
     str(rt))

rp = alice.handle("what is my office")
gate("P3 possessive what-is answers from facts, not archive",
     rp.get("status") == "done" and rp.get("tool") == "facts"
     and "floor 3" in str(rp).lower(), str(rp))

rn = alice.handle("what is the office")
gate("P4 bare subject still answers from archive",
     rn.get("status") == "done" and rn.get("tool") == "docs", str(rn))

rq = alice.handle("when is my office lunch")
# The store must not answer a question about the lunch with the office floor. It
# declines, and a declined fact subject is handed to the documents; this corpus
# says nothing about lunch either, so the turn ends as the honest refusal. That
# pair is the point of P5 and P6 together: the hand-off fires on what the archive
# holds and never manufactures an answer for what it does not.
gate("P5 a subject neither store nor archive holds refuses",
     rq.get("status") == "abstain" and rq.get("reason") == "nonexistent",
     str(rq))

# untaught possessive topic whose subject the archive does hold: the archive
# answers, never a fabricated facts answer
ru = alice.handle("what is my office kitchen")
gate("P6 untaught possessive topic is answered by the archive",
     ru.get("status") == "done" and ru.get("tool") == "docs"
     and "17" in str(ru.get("value") or ""), str(ru)[:160])

# and it says where the answer came from: an answer from the documents is never
# passed off as the store's own
gate("P8 the handed-over answer says where it came from",
     (ru.get("handoff") or {}).get("from") == "facts"
     and "from the documents" in (ru.get("note") or ""),
     str(ru.get("handoff")) + " | " + str(ru.get("note")))

# the precision claim behind both: whatever the answer is, it does not carry the
# value that belongs to a different question
gate("P7 a different subject is never answered with the stored value",
     "floor 3" not in str(rq.get("records") or "")
     and "floor 3" not in str(ru.get("records") or ""),
     str(rq.get("records")) + " | " + str(ru.get("records")))

# the subject is the thing, not the aspect of it. "what is my sister's name"
# asks about the sister and calls the name the part wanted; reading "name" as
# the subject refused a fact the store was holding (measured 08/12/26)
ra = alice.handle("what is my office number")
gate("P9 an aspect word still asks about the thing it belongs to",
     ra.get("status") == "done" and "floor 3" in json.dumps(ra), str(ra)[:120])

rb = alice.handle("remember that my sister is Maria")
rc = alice.handle("what is my sister's name")
gate("P10 an apostrophe names the owner, not what is owned",
     rc.get("status") == "done" and "Maria" in json.dumps(rc), str(rc)[:120])

print("prio: %d/%d" % (P, P + F))
print("FACTS-PRIO-DONE" if F == 0 else "FACTS-PRIO-FAILED")
shutil.rmtree(TMP, ignore_errors=True)
sys.exit(0 if F == 0 else 1)
