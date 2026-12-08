"""Recall of a taught fact whose topic the shared registry has never heard of.

The facts tool lists specific nouns (wifi, motto, plate and so on) and the
doorman uses them to recognise a topic. A topic a person invents has no such
noun, so recall used to require one that could never be there: the question
fell through to an unrelated answer while the record sat on disk. A
possessive what-is question was also only asked of the store when a documents
archive happened to be loaded, which meant the store was skipped precisely
when it was the only evidence there was.

This pins the two rules that fixed it: a taught title is itself the evidence,
and the store is asked before the archive whether or not an archive is loaded.

Every probe prints a verdict line; exit 0 only if all pass.
"""

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = "/tmp/rebar_suites/facts_recall_test"  # isolated: suites never touch production workspaces
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)

import rebartools.tool_ctl as tool_ctl

fail = 0


def seed():
    if os.path.exists(DATA):
        shutil.rmtree(DATA)
    os.makedirs(DATA)
    reg = json.load(open(tool_ctl.BUNDLED))
    for t in reg["tools"]:
        with open(os.path.join(DATA, t["archive"]), "w") as fh:
            json.dump([], fh)


def verdict(label, desc, cond, detail=""):
    global fail
    tag = "PASS" if cond else "FAIL"
    if not cond:
        fail += 1
    print("%-4s %-40s %s %s" % (label, desc, tag, detail))


seed()
ctl = tool_ctl.ToolCtl(data=ROOT)

# --- R1 a topic no registry noun names can be taught ----------------------
out = ctl.handle("Remember that my probe marker is zeta nine")
verdict("R1", "novel topic teaches", out.get("status") == "done"
        and (out.get("record") or {}).get("title") == "probe marker",
        json.dumps(out)[:110])

# --- R2 and it is recalled from the store alone ---------------------------
# no archive is loaded, which is the case the old gate skipped entirely
verdict("R2a", "no archive is loaded", ctl.docs is None)
out = ctl.handle("What is my probe marker?")
rows = out.get("records", [])
verdict("R2b", "novel topic recalls", out.get("status") == "done"
        and len(rows) == 1 and rows[0].get("value") == "zeta nine",
        json.dumps(out)[:130])

# --- R3 a registered noun answers exactly as it always did ---------------
out = ctl.handle("Remember that my wifi is net5")
verdict("R3a", "registered topic teaches", out.get("status") == "done"
        and (out.get("record") or {}).get("title") == "wifi",
        json.dumps(out)[:110])
out = ctl.handle("What is my wifi?")
rows = out.get("records", [])
verdict("R3b", "registered topic recalls", out.get("status") == "done"
        and bool(rows) and rows[0].get("value") == "net5",
        json.dumps(out)[:130])

# --- R4 a near miss is not nominated by a shared head word ---------------
# "probe toolkit" shares its first word with the stored "probe marker";
# the last word is the one that has to appear, so this must not hit.
hits = ctl._facts_first("what is my probe toolkit?")
verdict("R4", "near miss does not match", hits is None, str(hits)[:110])

# --- R5 a personal question with nothing on record abstains --------------
# "what is my locker code" was never taught. The store is the only source a
# personal question may draw on, so the turn has to abstain instead of
# leaving for the open internet.
out = ctl.handle("What is my locker code?")
verdict("R5a", "untaught personal ask abstains",
        out.get("status") == "abstain"
        and out.get("reason") == "no_record", json.dumps(out)[:130])
verdict("R5b", "and it is not a web answer",
        out.get("tool") not in ("web", "search"), json.dumps(out)[:90])

# --- R6 a question that merely mentions "my" still leaves for the web ----
# refusing every sentence with a possessive would kill real questions; the
# rule covers the asks that can only be answered from the user's store.
verdict("R6a", "how-to with a possessive is not personal",
        ctl._personal_ask("how do I fix my bike chain") is False)
verdict("R6b", "a general question is not personal",
        ctl._personal_ask("who won the world cup in 2022") is False)

# --- R7 an invented topic can be forgotten by voice ----------------------
# the same title that made it readable names the tool for a delete, so a
# taught topic is removable and not only addressable
out = ctl.handle("forget my probe marker")
verdict("R7a", "forget routes to facts delete",
        out.get("status") == "pending_confirm" and out.get("tool") == "facts"
        and out.get("action") == "delete", json.dumps(out)[:130])
out = ctl.handle("confirm")
verdict("R7b", "confirm removes it", out.get("status") == "done"
        and out.get("tool") == "facts", json.dumps(out)[:130])
out = ctl.handle("What is my probe marker?")
verdict("R7c", "and it is gone from the store",
        out.get("status") == "abstain", json.dumps(out)[:120])

print("\n%d unexpected" % fail)
sys.exit(1 if fail else 0)
