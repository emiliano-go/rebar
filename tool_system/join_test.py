"""The knowledge-join gates.

The docs layer answers from the loaded archive; the join model appends
what the user personally put on record when the QUESTION's subject
words overlap a taught fact's topic - cited, never mixed into the
document text, and silent when nothing relates. Another user's facts
never join into someone else's docs answer.
"""

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
import rebartools.tool_ctl as tool_ctl

TMP = "/tmp/rebar_join"
FOLDER = os.path.join(TMP, "docs")
GATES = []


def gate(name, cond, detail=""):
    GATES.append((name, bool(cond)))
    print("%-40s %s %s" % (name, "PASS" if cond else "FAIL", detail),
          flush=True)


shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(FOLDER)
open(os.path.join(FOLDER, "office.md"), "w").write(
    "### the office network\n\n"
    "The office wifi is called acme-corp. Guest devices join the "
    "visitor ssid instead.\n")
open(os.path.join(FOLDER, "parking.md"), "w").write(
    "### parking\n\nParking permits hang from the rearview mirror. "
    "Visitors register at the desk.\n")

alice = tool_ctl.ToolCtl(user="alice", data=TMP)
r = alice.handle("read the documents in %s" % FOLDER)
gate("ingest done", r.get("status") == "done"
     and r.get("action") == "ingest", json.dumps(r)[:100])

# alice teaches her own facts
r = alice.handle("remember that my office wifi is net5")
gate("fact taught", r.get("status") == "done"
     and r.get("tool") == "facts", json.dumps(r)[:100])
r = alice.handle("remember that my dentist is Dra. Rodriguez")
gate("fact 2 taught", r.get("status") == "done", json.dumps(r)[:100])

# --- 1. the join fires: question subject overlaps a taught topic ------
r = alice.handle("what is the office wifi")
v = r.get("value", "")
note = r.get("note") or ""
gate("docs answer", r.get("status") == "done" and r.get("tool") == "docs"
     and "acme-corp" in v, json.dumps(r)[:120])
gate("join attached", "Related from your notes:" in note,
     json.dumps(note)[:200])
gate("join cited", "office wifi = net5" in note and "(facts" in note,
     note[-160:] if note else "")
gate("join never edits the doc text",
     "Related from your notes:" not in v and "acme-corp" in v, "")

# --- 2. silence when nothing relates ----------------------------------
r = alice.handle("what is parking")
v = r.get("value", "")
note = r.get("note") or ""
gate("no-match stays silent",
     "Related from your notes:" not in note, json.dumps(note)[:160])

# --- 3. isolation: bob's answer carries alice's docs but not her facts
bob = tool_ctl.ToolCtl(user="bob", data=TMP)
r = bob.handle("read the documents in %s" % FOLDER)
gate("bob ingest", r.get("status") == "done", "")
r = bob.handle("what is the office wifi")
v = r.get("value", "")
note = r.get("note") or ""
gate("bob never sees alice's facts",
     "net5" not in v and "Related from your notes:" not in note,
     json.dumps(note or v)[:160])
r = bob.handle("remember that my office wifi is bob-home")
r = bob.handle("what is the office wifi")
v = r.get("value", "")
note = r.get("note") or ""
gate("bob's own facts join", "bob-home" in note, json.dumps(note)[-160:])

# --- 4. the tool pipeline is untouched: possessive what-is still
#        answers from facts first, not from the archive -----------------
r = alice.handle("what is my office wifi")
gate("facts-first still owns possessives",
     r.get("tool") == "facts" and "net5" in json.dumps(r), json.dumps(r)[:120])

n_pass = sum(1 for _, ok in GATES if ok)
print("JOIN-TEST-DONE %d/%d gates pass" % (n_pass, len(GATES)))
sys.exit(0 if n_pass == len(GATES) else 1)
