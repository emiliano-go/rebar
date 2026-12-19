#!/usr/bin/env python3
"""The memory contract: four systems declared, corrections kept as data.

The review asks for memory that can say what was true and when, and for the
store that holds a person's life to be separate from the coding agent's
engineering memory. This checks the declaration against the store, then drives
one correction through the engine: the old value survives with the window it
was valid for, the current answer is the correction, and saying the same thing
twice grows nothing.

Run:  REBAR_TOTEM=0 python3 memory_contract_test.py
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)),
                                "rebar-mcp"))

import rebartools.tool_ctl as tool_ctl  # noqa: E402
from core_py import sqlite_store  # noqa: E402

# TMPDIR, not /tmp: the suite runner points TMPDIR at the run's own scratch
# and the tool server only serves configured roots, so a hardcoded /tmp path
# was outside them and the suite failed on its own fixture, not on the code.
ROOT = tempfile.mkdtemp(prefix="rebar_memory_contract_")
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)
SEED = json.load(open(tool_ctl.BUNDLED))
for seeded in SEED["tools"]:
    sqlite_store.save_records(DATA, seeded["name"], [])

ctl = tool_ctl.ToolCtl(data=ROOT)
fail = 0


def verdict(name, ok, detail=""):
    """One line per property, with the evidence when it does not hold."""
    global fail
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                       "" if ok else " - " + str(detail)[:160]))
    if not ok:
        fail += 1


REG = json.load(open(tool_ctl.BUNDLED))
MEM = REG.get("memory") or {}
SYSTEMS = ("factual", "episodic", "procedural", "documentary")

# --- M1 to M5 the declaration is complete, honest and separate -------------
verdict("M1 the four systems are declared",
        all(k in MEM for k in SYSTEMS), sorted(MEM))
verdict("M2 each system declares a status",
        all((MEM.get(k) or {}).get("status") in ("present", "partial", "absent")
            for k in SYSTEMS), MEM)
AGREED = True
for _system in SYSTEMS:
    _declared = MEM.get(_system) or {}
    if _declared.get("status") == "absent" and _declared.get("store") is not None:
        AGREED = False
    if _declared.get("status") == "present" and not _declared.get("store"):
        AGREED = False
verdict("M3 each system's status agrees with its store", AGREED, MEM)
SEP = MEM.get("separation") or {}
verdict("M4 personal memory is not the engineering store",
        bool(SEP.get("engineering_memory"))
        and SEP.get("engineering_memory") != SEP.get("personal_root")
        and "totem" in str(SEP.get("engineering_memory")), SEP)
ARCHIVES = [t["archive"] for t in REG["tools"]]
STORES = []
for _system in SYSTEMS:
    _store = (MEM.get(_system) or {}).get("store")
    if isinstance(_store, list):
        STORES.extend(_store)
    elif _store:
        STORES.append(_store)
# the documentary store is a directory of ingested documents, not a tool
# archive, so it is named by the surface that owns it rather than by a tool
MISSING = [x for x in STORES if x not in ARCHIVES and x != "docs.txt"]
verdict("M5 every declared store is a real archive", not MISSING,
        {"missing": MISSING, "declared": STORES})

# --- M6 to M12 a correction is data, not an overwrite ----------------------
ctl.handle("remember that my wifi is net5")
first = ctl._read("facts")[0]
verdict("M6 a record carries when it became true",
        bool(first.get("valid_from")), first)

ctl.do_edit("facts", first, {"value": "net6"})
second = ctl._read("facts")[0]
verdict("M7 the current value is the correction",
        second.get("value") == "net6", second)
WAS = second.get("was") or []
verdict("M8 the old value is kept with its window",
        len(WAS) == 1
        and (WAS[0].get("changed") or {}).get("value") == "net5"
        and bool(WAS[0].get("at")), WAS)
verdict("M9 the correction opens a new window",
        second.get("valid_from") == (WAS[0].get("at") if WAS else None),
        second.get("valid_from"))

ctl.do_edit("facts", second, {"value": "net6"})
third = ctl._read("facts")[0]
verdict("M10 restating the same value grows nothing",
        len(third.get("was") or []) == 1, third.get("was"))

ctl.do_edit("facts", third, {"value": "net7"})
fourth = ctl._read("facts")[0]
CHAIN = [(w.get("changed") or {}).get("value")
         for w in (fourth.get("was") or [])]
verdict("M11 history keeps the chain in order",
        CHAIN == ["net5", "net6"], CHAIN)

out = ctl.handle("what is my wifi")
RECS = out.get("records") or []
verdict("M12 a question answers the current value",
        bool(RECS) and RECS[0].get("value") == "net7", out)

shutil.rmtree(ROOT, ignore_errors=True)
print("\n%d unexpected" % fail)
sys.exit(1 if fail else 0)
