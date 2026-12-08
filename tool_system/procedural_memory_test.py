#!/usr/bin/env python3
"""Procedural memory: a named set of steps, related to the tools it uses.

The review asks for four systems. Last round the memory map said procedural was
absent because there was nowhere to put a procedure, which was true and
useless. This checks the store is real, that a procedure is taught and answered
by name, that a correction keeps the step it replaced, and that the relation to
the tools a procedure names is resolved against the registry rather than
captured as a loose string.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(REPO), "rebar-mcp"))

import rebartools.tool_ctl as tool_ctl  # noqa: E402

ROOT = "/tmp/rebar_suites/procedural_memory_test"
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)
SEED = json.load(open(tool_ctl.BUNDLED))
for seeded in SEED["tools"]:
    with open(os.path.join(DATA, "%s.json" % seeded["archive"]), "w") as fh:
        json.dump([], fh)

ctl = tool_ctl.ToolCtl(data=ROOT)
fail = 0


def verdict(name, ok, detail=""):
    global fail
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                       "" if ok else " - " + str(detail)[:180]))
    if not ok:
        fail += 1


reg = json.load(open(tool_ctl.BUNDLED))
mem = (reg.get("memory") or {}).get("procedural") or {}
tools = dict((t["name"], t) for t in reg["tools"])

verdict("P1 procedural memory is declared present with a store",
        mem.get("status") == "present"
        and mem.get("store") == "procedures.json", mem)
verdict("P2 the store is a real archive with declared fields",
        (tools.get("procedures") or {}).get("archive") == "procedures.json"
        and bool((tools.get("procedures") or {}).get("fields")),
        tools.get("procedures"))

out = ctl.handle(
    "remember the procedure for descaling the kettle is rinse with vinegar "
    "then boil twice")
recs = ctl._read("procedures")
verdict("P3 a procedure is taught and stored", len(recs) == 1, out)
rec = recs[0] if recs else {}
verdict("P4 it keeps the steps that were spoken",
        "vinegar" in str(rec.get("value", "")), rec)
verdict("P5 it carries when it became true", bool(rec.get("valid_from")), rec)

out = ctl.handle("what is the procedure for descaling the kettle")
found = out.get("records") or []
verdict("P6 it is answered by name",
        bool(found) and "vinegar" in str(found[0].get("value", "")), out)

ctl.handle("remember the procedure for restocking is add it to my inventory "
           "and check my meds and the teleporter")
two = [r for r in ctl._read("procedures")
       if "inventory" in str(r.get("value", "")).lower()]
if two:
    uses = two[0].get("uses") or []
    verdict("P7 the tools it names become a resolved relation",
            "inventory" in uses and "meds" in uses, uses)
    verdict("P8 a name the registry does not declare is not a relation",
            "teleporter" not in uses and all(u in tools for u in uses), uses)
else:
    verdict("P7 the tools it names become a resolved relation", False,
            ctl._read("procedures"))
    verdict("P8 a name the registry does not declare is not a relation", False,
            ctl._read("procedures"))

if rec:
    ctl.do_edit("procedures", rec,
                {"value": "rinse with vinegar then boil once"})
    after = ctl._read("procedures")[0]
    was = after.get("was") or []
    verdict("P9 correcting a step keeps the step it replaced",
            bool(was)
            and "twice" in str((was[0].get("changed") or {}).get("value")),
            was)
    verdict("P10 the procedure answers with the corrected step",
            "once" in str(after.get("value")), after)

separation = (reg.get("memory") or {}).get("separation") or {}
verdict("P11 procedural memory is not the engineering store",
        separation.get("engineering_memory") != separation.get("personal_root"),
        separation)

print("\nFAILS: %d" % fail)
shutil.rmtree(ROOT, ignore_errors=True)
sys.exit(1 if fail else 0)
