#!/usr/bin/env python3
"""A required name field is checked after the colon label can fill it.

"add a task: call mom", "add a document: lease agreement" and "add an
approval: anvil" all refused with "<tool> needs title" because the
required-field gate ran before _create_names read the label the sentence
stated. The label is now read first; an unnamed create still refuses.

Run: python3 tool_system/create_required_name_test.py
Hermetic: temp data root under TMPDIR, REBAR_TOTEM off.
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ["REBAR_TOTEM"] = "0"
ROOT = tempfile.mkdtemp(prefix="rebar_required_name_")
os.environ["REBAR_DATA_ROOT"] = ROOT

from rebartools.tool_ctl import ToolCtl  # noqa: E402

FAIL = 0


def gate(name, cond, detail=""):
    global FAIL
    print("%-58s %s %s" % (name, "PASS" if cond else "FAIL", detail))
    if not cond:
        FAIL += 1


ctl = ToolCtl(user="reqname", data=ROOT)
for tool, text, want in [
        ("tasks", "add a task: call mom", "call mom"),
        ("documents", "add a document: lease agreement", "lease agreement"),
        ("approvals", "add an approval: anvil", "anvil")]:
    r = ctl.handle(text)
    got = (r.get("record") or {}).get("title")
    gate("%s colon label names the record" % tool,
         r.get("status") == "done" and got == want, (r.get("status"), got,
                                                    r.get("note")))

r = ctl.handle("add a task")
gate("a create with no name still refuses",
     r.get("status") == "abstain" and r.get("reason") == "no_value", r)

shutil.rmtree(ROOT, ignore_errors=True)
print("\n%s: %d" % ("REQUIRED-NAME-DONE" if not FAIL
                   else "REQUIRED-NAME-FAIL", FAIL))
sys.exit(1 if FAIL else 0)
