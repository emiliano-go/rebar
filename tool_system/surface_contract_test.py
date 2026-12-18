"""The surfaces outside the record registry, declared and obeyed.

The registry describes the record tools, which all own an archive. Three
answer paths live outside it: the open web, the documentary archive, and
smalltalk. They were the last place where an answer's provenance was an
assumption in code rather than a declaration: whether the web could answer a
question about the person's own records was spelled in the fallback, and the
fallback also decided on its own that it was allowed to run at all.

S1 to S3 police the declarations. S4 to S6 prove the fallback obeys them,
including the case where a surface is not declared at all, which has to fail
closed. S7 keeps the closed set honest: a level nobody uses is decoration.

Every probe prints a verdict line; exit 0 only if all pass.
"""

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = "/tmp/rebar_suites/surface_contract_test"
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)

# the engine in this process: the suite stubs the web lookup and flips
# auto-web, which the MCP proxy cannot carry into the server child
import engine_inproc as tool_ctl
from core_py import sqlite_store

LEVELS = ("store", "compute", "external")
fail = 0


def seed():
    if os.path.exists(DATA):
        shutil.rmtree(DATA)
    os.makedirs(DATA)
    reg = json.load(open(tool_ctl.BUNDLED))
    for t in reg["tools"]:
        sqlite_store.save_records(DATA, t["name"], [])


def verdict(label, desc, cond, detail=""):
    global fail
    tag = "PASS" if cond else "FAIL"
    if not cond:
        fail += 1
    print("%-4s %-46s %s %s" % (label, desc, tag, detail))


seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
surfaces = ctl.registry.get("surfaces") or {}

# --- S1 the surfaces are declared at all -------------------------------
verdict("S1a", "registry declares surfaces", bool(surfaces),
        ",".join(sorted(surfaces)))
verdict("S1b", "the three answer paths are declared",
        set(surfaces) >= {"web", "docs", "smalltalk"},
        ",".join(sorted(surfaces)))

# --- S2 every declaration is complete and inside the closed set --------
bad = []
for name, s in sorted(surfaces.items()):
    if s.get("level") not in LEVELS:
        bad.append("%s level %r" % (name, s.get("level")))
    if not isinstance(s.get("evidence"), str) or not s["evidence"]:
        bad.append("%s evidence %r" % (name, s.get("evidence")))
    if not isinstance(s.get("may_answer_personal"), bool):
        bad.append("%s may_answer_personal %r"
                   % (name, s.get("may_answer_personal")))
verdict("S2", "every surface declares level, evidence, personal", not bad,
        "; ".join(bad)[:120])

# --- S3 the web is external and may not answer a personal question -----
web = surfaces.get("web") or {}
verdict("S3", "web is external, source-url, not personal",
        web.get("level") == "external"
        and web.get("evidence") == "source-url"
        and web.get("may_answer_personal") is False, json.dumps(web)[:100])

# --- S4 a personal question never reaches the web ----------------------
called = []


def stub(q, resort=False):
    called.append(q)
    return {"status": "done", "tool": "web", "answer": "stub answer"}


ctl._auto_web = True
ctl._web_lookup = stub
out = ctl.handle("What is my locker code?")
verdict("S4a", "personal ask abstains as no_record",
        out.get("status") == "abstain" and out.get("reason") == "no_record",
        json.dumps(out)[:100])
verdict("S4b", "and the web was never consulted", called == [], str(called)[:80])

# A sentence naming a thing a store declares keeps the routing reason: the
# store does hold it, so "nothing in your records mentions that" would be a
# claim about the records that is false.
out = ctl.handle("how much have i blown on taxis")
verdict("S4c", "a named store subject keeps no_tool",
        out.get("status") == "abstain" and out.get("reason") == "no_tool",
        json.dumps(out)[:100])
verdict("S4d", "and the web was never consulted for it", called == [],
        str(called)[:80])

# --- S5 a general question still uses the declared external surface ----
called.clear()
out = ctl.handle("who won the world cup in 2022")
verdict("S5a", "general ask uses the web surface", len(called) == 1,
        str(called)[:80])
verdict("S5b", "and returns its answer",
        out.get("status") == "done" and out.get("answer") == "stub answer",
        json.dumps(out)[:100])

# --- S6 an undeclared surface fails closed -----------------------------
saved = ctl.registry.get("surfaces")
ctl.registry["surfaces"] = {}
called.clear()
out = ctl.handle("What is my locker code?")
verdict("S6a", "undeclared web still cannot answer a personal ask",
        called == [], str(called)[:80])
called.clear()
out = ctl.handle("who won the world cup in 2022")
verdict("S6b", "and an undeclared web is not used at all",
        called == [], str(called)[:80])
ctl.registry["surfaces"] = saved

# --- S7 every declared level is actually in use ------------------------
used = set()
for t in ctl.tools.values():
    lv = (t.get("capability") or {}).get("level")
    if lv:
        used.add(lv)
for s in surfaces.values():
    used.add(s.get("level"))
verdict("S7", "each level in the closed set is exercised",
        set(LEVELS) <= used, ",".join(sorted(used)))

print("\n%d unexpected" % fail)
sys.exit(1 if fail else 0)
