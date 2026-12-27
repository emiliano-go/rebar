"""Contacts tool - the fourth-tool proof.

'contacts' was added as pure data (registry entry + empty archive); the
engine was not touched for it. This scenario runs it through the same
ToolCtl and checks every contract behaviour the tool inherits:
creates with noun-titled records, gated edits, the declined gate,
gated delete of a declared action, nonexistent abstention, and
hard-field queries.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebartools.tool_ctl as tool_ctl
from core_py import sqlite_store
from core_py.shared_words import WEEK

ROOT = "/tmp/rebar_suites/contacts_test"  # isolated: suites never touch production workspaces
import shutil
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)


# fresh archive for a repeatable run
sqlite_store.save_records(DATA, "contacts", [])
for j in os.listdir(DATA):
    if j.startswith("journal_contacts"):
        os.remove(os.path.join(DATA, j))

ctl = tool_ctl.ToolCtl(data=ROOT)
P = []
F = 0


def check(out, gold, note):
    global F
    for k, v in gold.items():
        got = out.get(k)
        if callable(v):
            ok, why = v(got), "predicate"
        else:
            ok, why = got == v, "%r != %r" % (got, v)
        if not ok:
            F += 1
            print("FAIL  %-44s %s: %s" % (note, k, why))
            return
    print("PASS  %s" % note)
    P.append(note)


def n_records(n):
    return lambda got: isinstance(got, list) and len(got) == n


def title_of(name):
    return lambda got: (isinstance(got, list) and len(got) == 1
                        and got[0].get("title") == name)


def rec_field(field, val):
    return lambda got: got is not None and got.get(field) == val


# 1. create from data: noun-titled record, date field filled
r = ctl.handle("Add a contact for Pablo with a birthday on Friday")
check(r, {"status": "done", "action": "create", "tool": "contacts",
          "record": rec_field("title", "pablo")}, "create Pablo (noun title)")
check(r, {"record": rec_field("birthday", WEEK["friday"])},
      "  -> birthday resolved to the Friday of this week")

# 2. create with a place field (hard field for this tool)
r = ctl.handle("Add a contact for Lucia with a birthday on Wednesday in Montevideo")
check(r, {"status": "done", "action": "create",
          "record": rec_field("city", "Montevideo")}, "create Lucia (city)")

# 3. create Ana
r = ctl.handle("Add a contact for Ana with a birthday on Saturday in Berlin")
check(r, {"status": "done", "record": rec_field("title", "ana")},
      "create Ana")

# 4. gated edit: target classified by the date type
r = ctl.handle("Change the Pablo contact to Tuesday")
check(r, {"status": "pending_confirm", "action": "edit"},
      "edit Pablo -> pending gate")
r = ctl.handle("confirm")
check(r, {"status": "done", "record": rec_field("birthday", WEEK["tuesday"])},
      "  -> confirmed, birthday now Tuesday")

# 5. query: list all
r = ctl.handle("What contacts do I have?")
check(r, {"status": "done", "action": "query", "records": n_records(3)},
      "query all (3 records)")

# 5b. rename of a saved contact is a record edit, never a file operation
# (a bare period in "Dr." once sent this to the file lane, and "rename" was
# not an edit verb, so it was refused with a file-path message)
r = ctl.handle("Rename the Pablo contact to Pablito")
check(r, {"status": "pending_confirm", "action": "edit", "tool": "contacts"},
      "rename Pablo contact -> edit, pending gate")
r = ctl.handle("never mind")
check(r, {"status": "declined"}, "  -> rename declined")
r = ctl.handle("Rename Dr. Ana contact to Ana Lopes")
check(r, {"status": "pending_confirm", "action": "edit", "tool": "contacts"},
      "rename with a period in the name -> record edit, not files")
r = ctl.handle("never mind")
check(r, {"status": "declined"}, "  -> second rename declined")

# 6. delete is a declared action and stays behind the confirm gate
r = ctl.handle("Delete the Ana contact")
check(r, {"status": "pending_confirm", "action": "delete"},
      "delete asks confirmation")
r = ctl.handle("never mind")
check(r, {"status": "declined"}, "  -> delete declined")

# 7. nonexistent record
r = ctl.handle("Change the Pedro contact to Sunday")
check(r, {"status": "abstain", "reason": "nonexistent"},
      "edit Pedro -> nonexistent")

# 8. gate decline leaves state untouched
r = ctl.handle("Change the Ana contact to Sunday")
check(r, {"status": "pending_confirm"}, "edit Ana -> pending gate")
r = ctl.handle("never mind")
check(r, {"status": "declined"}, "  -> declined")
state = ctl._load("contacts")
ana = [x for x in state if x.get("title") == "ana"][0]
check({"v": ana.get("birthday")}, {"v": WEEK["saturday"]},
      "  -> Ana birthday unchanged")

# 9. hard-field query: city excludes non-matching records
r = ctl.handle("Show the contacts in Berlin")
check(r, {"status": "done", "records": title_of("ana")},
      "query hard field (city=Berlin -> Ana only)")

# journal: 3 creates + 1 confirmed edit = 4 entries, no more
with open(os.path.join(DATA, "journal_contacts.jsonl")) as fh:
    entries = [json.loads(l_) for l_ in fh if l_.strip()]
check({"v": len(entries)}, {"v": 4},
      "journal has exactly 4 entries (decline wrote nothing)")

print("contacts scenario: %d pass, %d fail" % (len(P), F))
sys.exit(1 if F else 0)
