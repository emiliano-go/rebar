#!/usr/bin/env python3
"""facts compound-topic gates: consecutive nouns form one topic so a bare
noun fact can never collide with (or supersede) a compound one."""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = tempfile.mkdtemp(prefix="rebar_compound_")
os.environ["REBAR_DATA_ROOT"] = TMP
os.environ["REBAR_TOTEM"] = "0"
import rebartools.tool_ctl as tool_ctl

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

r1 = alice.handle("remember that my office wifi is net5")
gate("C1 compound topic stored",
     r1.get("status") == "done" and r1["record"]["title"] == "office wifi",
     str(r1))
gate("C1b value intact", r1.get("record", {}).get("value") == "net5", str(r1))

# a bare-noun fact with the SAME first noun must NOT collide or supersede
r2 = alice.handle("remember that my office is on floor 3")
gate("C2 bare office fact is separate",
     r2.get("status") == "done" and r2["record"]["title"] == "office",
     str(r2))

rq1 = alice.handle("what is my office wifi")
qtxt = str(rq1).lower()
gate("C3 wifi query returns net5",
     rq1.get("status") == "done" and "net5" in qtxt, str(rq1))
rq2 = alice.handle("what is my office")
gate("C4 office query returns floor 3",
     rq2.get("status") == "done" and "floor 3" in str(rq2).lower(), str(rq2))

# THE REGRESSION: re-teaching the compound must supersede the wifi fact,
# not the bare office fact (before the fix this cited 'floor 3')
r3 = alice.handle("remember that my office wifi is netgear ax")
note = (r3.get("note") or "").lower()
gate("C5 re-teach pends on the compound topic",
     r3.get("status") == "pending_confirm" and "net5" in note
     and "floor 3" not in note, str(r3))
r4 = alice.handle("confirm")
gate("C6 confirm updates wifi, office untouched",
     r4.get("status") == "done"
     and str(r4.get("record", {})).lower().find("netgear") >= 0, str(r4))
recs = tool_ctl.json.load(open(os.path.join(
    TMP, "users", "alice", "facts.json"))) if False else None
facts = alice._load("facts")
tf = {r.get("title"): r.get("value") for r in facts}
gate("C7 both records distinct on disk",
     tf.get("office wifi") == "netgear ax" and tf.get("office") == "on floor 3",
     str(tf))

r5 = alice.handle("remember that my dentist is Dra. Rodriguez")
gate("C8 single-noun topics unchanged",
     r5.get("status") == "done" and r5["record"]["title"] == "dentist",
     str(r5))

# reverse-order phrasing: not consecutive -> first noun by position
r6 = alice.handle("remember that my wifi at the office is down")
gate("C9 non-consecutive falls back to first noun",
     r6.get("status") == "done" and r6["record"]["title"] == "wifi",
     str(r6))

print("compound: %d/%d" % (P, P + F))
print("FACTS-COMPOUND-DONE" if F == 0 else "FACTS-COMPOUND-FAILED")
shutil.rmtree(TMP, ignore_errors=True)
sys.exit(0 if F == 0 else 1)
