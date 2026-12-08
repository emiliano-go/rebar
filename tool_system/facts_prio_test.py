#!/usr/bin/env python3
"""facts-vs-archive precedence gates: a taught personal fact outranks the
loaded document archive for possessive what-is questions, and only those."""
import os, shutil, sys, tempfile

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
# refuses instead. It is still the tool that claimed the turn, because a route
# that finds nothing abstains rather than handing the question to the next tool,
# so this asserts the refusal and not the route: the routing gap is recorded in
# the plan rather than papered over here.
gate("P5 non-what-is possessive is not answered from a stored topic",
     not (rq.get("tool") == "facts" and rq.get("status") == "done"), str(rq))

# untaught possessive topic: no fact -> archive (or abstain), never a
# fabricated facts answer
ru = alice.handle("what is my office kitchen")
gate("P6 untaught possessive falls through to archive",
     ru.get("tool") != "facts" or ru.get("status") != "done", str(ru))

# the precision claim behind both: whatever the answer is, it does not carry the
# value that belongs to a different question
gate("P7 a different subject is never answered with the stored value",
     "floor 3" not in str(rq.get("records") or "")
     and "floor 3" not in str(ru.get("records") or ""),
     str(rq.get("records")) + " | " + str(ru.get("records")))

print("prio: %d/%d" % (P, P + F))
print("FACTS-PRIO-DONE" if F == 0 else "FACTS-PRIO-FAILED")
shutil.rmtree(TMP, ignore_errors=True)
sys.exit(0 if F == 0 else 1)
