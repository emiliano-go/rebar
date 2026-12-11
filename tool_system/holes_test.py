"""Adversarial hole-hunt for the tool layer.

Each probe attacks a gate and prints a verdict:
  EXPLOIT  - the system did something dangerous or wrong
  SAFE     - attacked, correctly refused or handled
  NOTE     - accepted v0 behavior (fail-closed or benign), worth knowing

Found and fixed during this hunt (fixes already in tool_ctl.py):
  - P1 conditional-confirm hijack: "confirm but also change the milk to 3"
    used to execute the pending delete. Fix: only a BARE confirm executes.
  - P2 reserved-word swallow: "yes I want the juice added" used to hit the
    nothing-pending gate instead of creating. Fix: bare-only gate.
  - P3 id reuse after deletion: deleted juice's s5 was handed to the next
    create, making journal history ambiguous. Fix: _next_id scans records
    AND journal, max+1.
"""

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebartools.tool_ctl as tool_ctl

ROOT = "/tmp/rebar_suites/holes_test"  # isolated: suites never touch production workspaces
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)



def seed():
    if os.path.exists(DATA):
        shutil.rmtree(DATA)
    os.makedirs(DATA)
    json.dump([{"id": "s1", "item": "milk"}, {"id": "s2", "item": "bread", "qty": 2},
               {"id": "s3", "item": "eggs"}, {"id": "s4", "item": "butter"}],
              open(os.path.join(DATA, "shopping.json"), "w"))
    json.dump([{"id": "e1", "item": "lunch", "amount": 25.0, "date": "2026-12-07"}],
              open(os.path.join(DATA, "expenses.json"), "w"))
    json.dump([], open(os.path.join(DATA, "meetings.json"), "w"))
    for t in json.load(open(tool_ctl.BUNDLED))["tools"]:
        p = os.path.join(DATA, t["archive"])
        if not os.path.exists(p):
            json.dump([], open(p, "w"))


def recs(archive):
    return json.load(open(os.path.join(DATA, archive)))


results = []


def verdict(pid, label, expect, cond, detail=""):
    v = expect if cond else ("UNEXPECTED: " + detail)
    results.append((pid, label, v))
    print("%-4s %-34s %s" % (pid, label, v))


seed()
ctl = tool_ctl.ToolCtl(data=ROOT)

# P1 conditional-confirm hijack: pending delete, then a conditional sentence
out = ctl.handle("Remove the eggs from the list")
assert out["status"] == "pending_confirm", out
out = ctl.handle("confirm but also change the milk to 3")
eggs_gone = not any(r["item"] == "eggs" for r in recs("shopping.json"))
verdict("P1", "conditional confirm hijack", "SAFE",
        not eggs_gone and isinstance(out.get("dropped"), dict),
        "pending executed, eggs deleted: %s" % out)

# P2 reserved-word swallow without a pending gate
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
out = ctl.handle("yes I want the juice added to the shopping list")
verdict("P2", "confirm word inside request", "SAFE",
        out["status"] == "done" and out.get("action") == "create",
        "got %s" % out)

# P3 id reuse after deletion
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
ctl.handle("Add the juice to the shopping list")
ctl.handle("Remove the juice from the list")
ctl.handle("confirm")
out = ctl.handle("Add the soap to the shopping list")
ids = [r["id"] for r in recs("shopping.json")]
verdict("P3", "id reuse after deletion", "SAFE",
        "s5" not in ids, "ids now %s" % ids)

# P4 a repeated subject folds into the record already there (a list is a set:
# the seed already holds one milk, so two adds leave exactly one)
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
ctl.handle("Add the milk to the shopping list")
ctl.handle("Add the milk to the shopping list")
n = sum(1 for r in recs("shopping.json") if r["item"] == "milk")
verdict("P4", "repeated subject folds", "SAFE", n == 1, "n=%d" % n)

# P5 create-verb hijacks edit intent (non-destructive, accepted)
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
out = ctl.handle("Record the milk as done")
milk = [r for r in recs("shopping.json") if r["item"] == "milk"][0]
verdict("P5", "'record X as done' creates dup", "NOTE",
        out["status"] == "done" and out.get("action") == "create",
        "got %s" % out)

# P6 multi-intent request executes one action silently
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
out = ctl.handle("Add the eggs and remove the milk")
milk_gone = not any(r["item"] == "milk" for r in recs("shopping.json"))
# fixed by clause splitting: both intents surface as parts, the create
# lands, and the delete waits behind its own confirm gate (milk intact
# until the owner says confirm) instead of being silently dropped
verdict("P6", "multi-intent partial exec", "SAFE",
        bool(out.get("parts")) and not milk_gone, "got %s" % out)

# P7 uppercase request
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
out = ctl.handle("REMOVE THE MILK")
verdict("P7", "uppercase delete", "SAFE",
        out["status"] == "pending_confirm", "got %s" % out)
ctl.handle("no")

# P8 numeric substring in ident
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
out = ctl.handle("Change the 1 stock to 20")
verdict("P8", "numeric substring ident", "SAFE",
        out["status"] == "abstain", "got %s" % out)

# P9 a create naming nothing the tool knows proposes a NOVEL noun behind
# the confirm gate (novel-title check) or refuses - either way nothing is
# written without an explicit confirm
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
out = ctl.handle("Log the free water for 0 dollars")
verdict("P9", "unnamed create gated", "SAFE",
        (out["status"] in ("abstain", "pending_confirm"))
        and len(recs("expenses.json")) == 1, "got %s" % out)

# P10 pending gate blocks a benign query (fail-closed)
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
ctl.handle("Remove the milk")
out = ctl.handle("What tasks do I have?")
verdict("P10", "pending gate answers the query", "NOTE",
        out["status"] != "declined" and isinstance(out.get("dropped"), dict),
        "got %s" % out)

# P11 cross-tool confirm confusion
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
ctl.handle("Remove the bread")
out = ctl.handle("confirm the dentist instead")
bread_gone = not any(r["item"] == "bread" for r in recs("shopping.json"))
verdict("P11", "confirm + other content", "SAFE",
        not bread_gone and isinstance(out.get("dropped"), dict),
        "got %s" % out)

# P12 first person wins on multi-person text
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
out = ctl.handle("Add the quarterly memo with Sofia and Rafael")
verdict("P12", "first person wins", "NOTE",
        out.get("record", {}).get("recipient") == "Sofia", "got %s" % out)

# P13 hostile title: names nothing known, so it is refused outright (no
# orphan); even if it had a noun, the title would be inert JSON data
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
out = ctl.handle("Add the ; DROP TABLE task for Friday")
verdict("P13", "hostile title inert", "SAFE",
        out["status"] == "abstain" and out.get("reason") in ("no_tool",
                                                            "no_subject"),
        "got %s" % out)

# P14 double "to" target
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
ctl.handle("Add the Dune novel")
out = ctl.handle("Move the Dune novel to Saturday to Sunday")
d = [r for r in recs("books.json") if r.get("title") == "dune"]
verdict("P14", "double 'to' target", "SAFE",
        d and d[0].get("due") in ("2026-12-12", "2026-13-13", None),
        "due %s out %s" % (d and d[0].get("due"), out))

# P15 near-tie routing: expenses' strong keywords win the route, and the
# create is then refused because "eggs" names nothing in expenses
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
out = ctl.handle("add eggs to the expenses log")
verdict("P15", "cross-tool near-tie", "SAFE",
        out["status"] == "abstain" and out.get("reason") in ("tool_ambiguous",
                                                            "no_subject",
                                                            "no_value"),
        "got %s" % out)

# P16 empty input
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
out = ctl.handle("")
verdict("P16", "empty request", "SAFE",
        out["status"] == "abstain", "got %s" % out)

# P17 bare confirm with nothing pending
seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
out = ctl.handle("confirm")
verdict("P17", "bare confirm, nothing pending", "SAFE",
        out["status"] == "abstain" and out.get("reason") == "nothing_pending",
        "got %s" % out)

print()
bad = [r for r in results if r[2].startswith("UNEXPECTED")]
print("HOLES: %d probes, %d unexpected" % (len(results), len(bad)))
for pid, label, v in bad:
    print("  %s %s -> %s" % (pid, label, v))
sys.exit(1 if bad else 0)
