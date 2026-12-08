#!/usr/bin/env python3
"""Summarize-safety battery: the extractive summarize shapes (roster,
explain, hint) and the architecture-graph class filters (rule ids and
POSIX utilities are never blocks; mid-phrase articles end a noun phrase).
Isolated roots, venv python (the docs organ needs sklearn)."""
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
os.environ.setdefault("REBAR_DATA_ROOT", "/tmp/rebar_summ_test")
BASE = "/tmp/rebar_summ_test"
shutil.rmtree(BASE, ignore_errors=True)

import rebartools.tool_ctl as tool_ctl  # noqa: E402

F = os.path.join(BASE, "folder")
DEEP = os.path.join(F, "deep", "deeper")
os.makedirs(DEEP)

COMPONENTS = """# Components

The `engine` reads the intake queue. The `engine` writes the verdict store.
The `engine` exposes the metrics port. The `watchdog` monitors the `engine`.
The `intake` feeds the `engine`. The `intake` validates the payload envelope.
The `intake` normalizes the source hosts. The `watchdog` parses the cycle log.
The `watchdog` reports the drift score. The engine carries a directive the
watchdog executes.
`H017` ignores the service command. `H017` scopes to hook bodies. `H017`
strips a literal re-exec opener. `H017` splits the severity table.
`cat` writes the merged manifest. `cat` uses shell line continuations.
`cat` reads the raw blob.
"""
RULES = """# Rules

### G001: Alpha rule
The alpha rule watches shared hosts.
### G002: Beta rule
The beta rule joins adoption bursts.
### G003: Gamma rule
The gamma rule tracks name families.
"""
ENGINE = """## The engine

The engine is the verdict core. It scores every package.
"""
open(os.path.join(F, "components.md"), "w").write(COMPONENTS)
open(os.path.join(F, "rules.md"), "w").write(RULES)
open(os.path.join(F, "engine.md"), "w").write(ENGINE)
# the generated artifact that must never enter the corpus
open(os.path.join(F, "search.json"), "w").write(
    '{"entries": [{"t": "verdict core", "u": "engine.html"}]}')
# the docsonly path needs 100+ document files
for i in range(97):
    open(os.path.join(DEEP, "filler%03d.md" % i), "w").write(
        "# Filler %d\n\nFiller note %d.\n" % (i, i))

ok = fail = 0


def gate(name, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
        print("ok   %s" % name)
    else:
        fail += 1
        print("FAIL %s  %s" % (name, str(detail)[:220]))


def val(r):
    return str(r.get("value") or r.get("detail") or r)


tool_ctl.DOCS_MAX_FILES = 8
ctl = tool_ctl.ToolCtl(user="summ", data=os.path.join(BASE, "data"))

r1 = ctl.handle("read the documents in %s" % F)
gate("ingest skips the generated search index",
     r1.get("status") == "done" and r1.get("files") == 8
     and "search indexes" in r1.get("note", ""),
     json.dumps(r1)[:200] if r1.get("status") != "done" else r1.get("note"))
gate("over-cap doc folder takes the shallowest with a note",
     "shallowest" in r1.get("note", ""), r1.get("note"))
kept = set(os.path.basename(p) for p in ctl.docs["files"])
gate("the kept files are the shallow ones",
     kept == {"components.md", "rules.md", "engine.md"}
     | {"filler%03d.md" % i for i in range(5)}, sorted(kept))

r2 = ctl.handle("what is the g series")
gate("family what-is answers with the defined roster",
     r2.get("status") == "done" and "G001" in val(r2)
     and "G003" in val(r2) and "16" not in val(r2), json.dumps(r2)[:200])

r3 = ctl.handle("how do the g series work")
gate("family how-works answers with the explained roster",
     r3.get("status") == "done" and "G001" in val(r3)
     and "adoption bursts" in val(r3), json.dumps(r3)[:200])

r4 = ctl.handle("how do g2 works")
gate("singular how-works rewrites into the explain path",
     r4.get("status") == "done" and "Beta rule" in val(r4),
     json.dumps(r4)[:200])

r5 = ctl.handle("how does the engine work")
gate("how-works over a subject answers from its defining line",
     r5.get("status") == "done" and "verdict core" in val(r5),
     json.dumps(r5)[:200])

r6 = ctl.handle("how does it work")
gate("pronoun how-works resolves to the last topic",
     r6.get("status") == "done" and "verdict core" in val(r6),
     json.dumps(r6)[:200])

ctl2 = tool_ctl.ToolCtl(user="cold", data=os.path.join(BASE, "data"))
ctl2.handle("read the documents in %s" % F)
r7 = ctl2.handle("how does it work")
gate("pronoun how-works with no thread is an honest refusal",
     r7.get("status") == "abstain" and "work out of what" in val(r7),
     json.dumps(r7)[:200])

r8 = ctl.handle("what is g¿")
gate("unknown id-shaped subject offers the real roster as a hint",
     r8.get("status") == "abstain" and "known G-ids" in val(r8)
     and "G001" in val(r8), json.dumps(r8)[:200])

r9 = ctl.handle("what is the z series")
gate("family with no ids in the archive refuses with the family named",
     r9.get("status") == "abstain" and "Z-series" in val(r9),
     json.dumps(r9)[:200])

r10 = ctl.handle("whats the architecture")
v10 = val(r10)
gate("architecture composes component blocks",
     r10.get("status") == "done" and "subgraph" in v10
     and "engine" in v10, json.dumps(r10)[:200])
gate("a rule id is never an architecture block",
     "subgraph SG" in v10 and not re.search(
         r'subgraph SG\d+\["H017"\]', v10), v10[:150])
gate("a POSIX utility is never an architecture block",
     not re.search(r'subgraph SG\d+\["cat"\]', v10), v10[:150])
gate("the rule stays answerable on its own surface (data, not lost)",
     val(ctl.handle("what is h017")).find("service command") >= 0,
     json.dumps(ctl.handle("what is h017"))[:200])
gate("mid-phrase articles end a noun phrase (no fragment nodes)",
     "the watchdog executes" not in v10.replace(
         "carries a directive the watchdog executes", ""), v10[:150])

r11 = ctl.handle("more in depth explanation")
gate("bare depth follow-up after an arch answer still re-asks",
     r11.get("status") == "done", json.dumps(r11)[:200])

r12 = ctl.handle("what is the filler note")
gate("ordinary whatis still answers while the archive is loaded",
     r12.get("status") == "done" and "Filler" in val(r12),
     json.dumps(r12)[:200])

print("\n%d/%d gates pass" % (ok, ok + fail))
if fail:
    print("FAILS: %d" % fail)
    sys.exit(1)
print("SUMMARIZE-TEST-DONE")
