#!/usr/bin/env python3
"""Record-engine limits: a create's own subject, and set-like quantities.

1. A generic tool noun is a kind, not a name: "create an invoice for Rent"
   is about rent, so two invoices for different things are two records and
   not one duplicate called "invoice".
2. A noun owned by another tool is not a veto once the sentence has decided
   the tool: "i spent 3 on tea" records an expense for tea, the same way an
   unowned "pizza" is offered. Ownership is a routing hint, not a refusal.
3. A set-like list is restated to mean more of it: quantities in the same
   unit add, and a number said in another measure corrects the row instead
   of leaving the old unit on it.
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

ROOT = os.path.join(os.environ.get("TMPDIR") or tempfile.gettempdir(),
                    "rebar_record_limits_test")
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(os.path.join(ROOT, "users", "default"), exist_ok=True)

import rebartools.tool_ctl as tool_ctl  # noqa: E402

FAIL = 0


def gate(name, cond, detail=""):
    global FAIL
    print("%-46s %s %s" % (name, "PASS" if cond else "FAIL", detail),
          flush=True)
    if not cond:
        FAIL += 1


ctl = tool_ctl.ToolCtl(user="default", data=ROOT)

# --- 1. the sentence's subject, not the tool's generic noun ------------
r = ctl.handle("create an invoice for Rent")
rec = r.get("record") or {}
gate("invoice for Rent is titled rent",
     r.get("status") == "done"
     and str(rec.get("title") or "").lower() == "rent", rec)
r = ctl.handle("create an invoice for Laptop")
rec2 = r.get("record") or {}
gate("a second invoice is a second record",
     r.get("status") == "done" and not r.get("duplicate")
     and str(rec2.get("title") or "").lower() == "laptop", rec2)
gate("both invoices are stored",
     len([x for x in ctl._load("invoices") if x.get("title")]) == 2,
     [x.get("title") for x in ctl._load("invoices")])

# --- 2. cross-tool noun ownership is a hint, not a veto ----------------
r = ctl.handle("i spent 3 on tea")
rec = r.get("record") or {}
gate("an expense for a shopping noun is recorded",
     r.get("status") == "done" and rec.get("item") == "tea"
     and rec.get("amount") == 3, r)
r = ctl.handle("i spent 3 on pizza")
gate("an unowned item is still offered, not refused",
     r.get("status") == "pending_confirm" and r.get("reason") is None,
     r.get("status"))
r = ctl.handle("decline")

# --- 3. set-like quantity updates --------------------------------------
ctl.handle("add 2 milk to my shopping list")
ctl.handle("add 5 milk to my shopping list")
milk = next(x for x in ctl._load("shopping") if x.get("item") == "milk")
gate("same-unit quantities add", milk.get("qty") == 7, milk)

ctl.handle("add 10 g eggs to my shopping list")
ctl.handle("add 3 eggs to my shopping list")
eggs = next(x for x in ctl._load("shopping") if x.get("item") == "eggs")
gate("a count corrects a measured quantity",
     eggs.get("qty") == 3 and not eggs.get("unit"), eggs)

ctl.handle("add 1 litre milk to my shopping list")
milk = next(x for x in ctl._load("shopping") if x.get("item") == "milk")
gate("an explicit new unit replaces the old measure",
     milk.get("qty") == 1 and milk.get("unit") == "litre", milk)

shutil.rmtree(ROOT, ignore_errors=True)
print("%d fail(s)" % FAIL)
print("RECORD-LIMITS-DONE: %d" % FAIL)
sys.exit(1 if FAIL else 0)
