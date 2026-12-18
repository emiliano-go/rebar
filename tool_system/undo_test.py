#!/usr/bin/env python3
"""Bounded undo: one step back over this session's own last mutation.

The contract under test:
  * a create, a confirmed edit and a confirmed delete can each be taken back;
  * the undo is one-shot - a second "undo" refuses instead of walking further
    back through history;
  * a pending question is cancelled by "undo", never skipped over to an older
    committed write;
  * another user's or another session's write is not mine to undo, and a row
    changed after my write is refused rather than silently overwritten.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

ROOT = os.path.join(os.environ.get("TMPDIR") or tempfile.gettempdir(),
                    "rebar_undo_test")
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(os.path.join(ROOT, "users", "default"), exist_ok=True)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

FAIL = 0


def gate(name, cond, detail=""):
    global FAIL
    print("%-46s %s %s" % (name, "PASS" if cond else "FAIL", detail),
          flush=True)
    if not cond:
        FAIL += 1


def text(r):
    return rebar_api.render(r or {})


ctl = tool_ctl.ToolCtl(user="default", data=ROOT)

# --- 1. undo a create, once -------------------------------------------
r = ctl.handle("i spent 5 on coffee")
created = (r.get("record") or {}).get("id")
r = ctl.handle("undo")
gate("a create is undone",
     r.get("status") == "done" and r.get("action") == "undo"
     and not ctl._load("expenses"), r)
gate("the undo renders as text, not raw JSON",
     "Undone" in text(r) and not text(r).lstrip().startswith('{"status"'),
     text(r)[:120])
r = ctl.handle("undo")
gate("a second undo refuses", r.get("status") == "abstain",
     r.get("reason"))

# --- 2. undo a confirmed edit restores the row exactly ----------------
ctl.handle("i spent 7 on lunch")
before = dict(next(x for x in ctl._load("expenses")
                   if x.get("item") == "lunch"))
ctl.handle("change the lunch expense to 9 dollars")
r = ctl.handle("confirm")
gate("the edit landed",
     next(x for x in ctl._load("expenses")
          if x.get("item") == "lunch").get("amount") == 9.0, r)
r = ctl.handle("undo")
after = next(x for x in ctl._load("expenses") if x.get("item") == "lunch")
gate("an edit is undone to the exact row", after == before, after)

# --- 3. undo a confirmed delete puts the same row back ----------------
ctl.handle("i spent 4 on taxi")
taxi = dict(next(x for x in ctl._load("expenses")
                 if x.get("item") == "taxi"))
ctl.handle("delete the taxi expense")
ctl.handle("confirm")
gate("the delete landed",
     not any(x.get("id") == taxi["id"] for x in ctl._load("expenses")))
r = ctl.handle("undo")
back = next((x for x in ctl._load("expenses")
             if x.get("id") == taxi["id"]), None)
gate("a delete is undone with the same id and fields", back == taxi,
     back)

# --- 4. undo cancels a pending question instead of reaching past it ---
ctl.handle("i spent 2 on dinner")
r = ctl.handle("i spent 3 on pizza")
gate("the novel item is pending", r.get("status") == "pending_confirm")
r = ctl.handle("undo")
gate("undo cancels the pending question",
     r.get("status") == "declined", r)
gate("the committed row was not touched",
     any(x.get("item") == "dinner" for x in ctl._load("expenses")))
r = ctl.handle("undo")
gate("the next undo takes back the last commit",
     r.get("status") == "done"
     and not any(x.get("item") == "dinner" for x in ctl._load("expenses")), r)

# --- 5. another session's last write is not mine to undo --------------
ctl.handle("i spent 6 on bus")
other = tool_ctl.ToolCtl(user="default", data=ROOT)
r = other.handle("undo")
gate("a fresh session has nothing to undo", r.get("status") == "abstain", r)
gate("the first session's row is still there",
     any(x.get("item") == "bus" for x in ctl._load("expenses")))
r = ctl.handle("undo")
gate("the first session still undoes its own", r.get("status") == "done",
     r)

# --- 6. a row changed after my write is refused, not overwritten ------
ctl.handle("i spent 8 on breakfast")
other = tool_ctl.ToolCtl(user="default", data=ROOT)
other.handle("change the breakfast expense to 12 dollars")
other.handle("confirm")
r = ctl.handle("undo")
gate("a changed row is refused",
     r.get("status") == "abstain" and "changed" in str(r.get("detail")),
     r.get("detail"))
gate("the other change is intact",
     next(x for x in ctl._load("expenses")
          if x.get("item") == "breakfast").get("amount") == 12.0)

shutil.rmtree(ROOT, ignore_errors=True)
print("%d fail(s)" % FAIL)
print("UNDO-TEST-DONE: %d" % FAIL)
sys.exit(1 if FAIL else 0)
