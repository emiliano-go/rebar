"""Multi-arg query filtering: conditions AND together, near-misses reported.

"when is my meeting with Nina on monday" must return ONLY the monday Nina
meeting (previously ANY-match scoring returned every record touching any
condition). Multi-person questions are joint conditions. Empty filters
keep the abstain contract but list what each condition alone would match.
"""
import os
import rebartools.paths as rb_paths
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/tmp/rebar_multiarg"
os.environ["REBAR_REGISTRY_FILE"] = os.path.join(ROOT, "registry.json")
os.environ["REBAR_TOTEM"] = "0"
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(os.path.join(ROOT, "users", "default"), exist_ok=True)
shutil.copy(rb_paths.BUNDLED,
            os.environ["REBAR_REGISTRY_FILE"])
sys.path.insert(0, HERE)
from rebartools.tool_ctl import ToolCtl  # noqa: E402
import rebartools.tool_ctl as tool_ctl

FAILS = []


def check(name, cond, detail=""):
    print("%-38s %s %s" % (name, "PASS" if cond else "FAIL", detail))
    if not cond:
        FAILS.append(name)


ctl = ToolCtl(user="default", data=ROOT)
for txt in ["schedule a meeting with Nina on monday at 10:00",
            "schedule a meeting with Nina on friday at 3pm",
            "schedule a meeting with Leo on monday at 9:00"]:
    assert ctl.handle(txt).get("status") == "done", txt

# 1. AND: two conditions, only the record satisfying both returns
r = ctl.handle("when is my meeting with Nina on monday")
check("AND nina+monday filters friday out",
      r.get("status") == "done" and len(r.get("records", [])) == 1
      and r["records"][0].get("who") == "Nina"
      and r["records"][0].get("date") == "2026-12-07",
      str(r.get("records")))

# 2. single condition unchanged: both Nina meetings
r = ctl.handle("when is my meeting with Nina")
check("single condition still broad",
      r.get("status") == "done" and len(r.get("records", [])) == 2)

# 3. joint multi-person question needs a joint record
r = ctl.handle("when is my meeting with Nina and Leo")
check("joint persons and-filter abstains when no joint record",
      r.get("status") == "abstain" and r.get("reason") == "nonexistent",
      r.get("note", ""))
import json  # noqa: E402
mp = os.path.join(ROOT, "users", "default", "meetings.json")
recs = json.load(open(mp))
recs.append({"id": "m3", "who": "Nina and Leo", "date": "2026-12-09",
             "time": "12:00"})
json.dump(recs, open(mp, "w"))
r = ctl.handle("when is my meeting with Nina and Leo")
check("joint persons match joint record",
      r.get("status") == "done" and len(r.get("records", [])) == 1
      and r["records"][0].get("who") == "Nina and Leo")

# 4. empty AND filter: abstain + near-miss note
r = ctl.handle("when is my meeting with Nina on friday at 9:00")
check("empty filter abstains with note",
      r.get("status") == "abstain" and "closest" in (r.get("note") or ""),
      r.get("note", ""))

# 5. expenses AND + sum
ctl.handle("i spent 25 dollars on lunch on monday")
ctl.handle("i spent 12 dollars on lunch on friday")
ctl.handle("i spent 40 dollars on taxi on monday")
r = ctl.handle("how much did i spend on lunch on monday")
check("expense AND sum only counts the match",
      r.get("status") == "done" and r.get("sum") == 25.0
      and len(r.get("records", [])) == 1, "sum=%s" % r.get("sum"))

# 6. question form never extracts a value (the AND noise guard)
r = ctl.handle("what is my sister")
check("question form has no value condition",
      r.get("status") == "abstain", str(r.get("reason")))
ctl.handle("remember that my sister is Nina")
r = ctl.handle("what is my sister")
check("facts query still answers after teach",
      r.get("status") == "done"
      and r["records"][0].get("value") == "Nina")

# 7. mutations unchanged: edit resolution is not AND-tightened
r = ctl.handle("mark milk as bought")
check("edit resolution unaffected",
      r.get("status") in ("abstain", "pending_confirm"))

# 8. a name typed in lower case names that person

# A capital was the only thing telling a name from the words around it, so
# `with isla` matched nothing and the meeting was written for nobody - in
# silence, which is worse than refusing, because nobody is told. The anchor is
# the signal that a token is a person; case only refines it.
r = ctl.handle("schedule a meeting with isla on thursday at 11:00")
meet = json.load(open(mp))
check("lower-case name is stored, not dropped",
      r.get("status") == "done"
      and any(m.get("who") == "isla" for m in meet),
      str([m.get("who") for m in meet[-3:]]))

ctl.handle("schedule a coffee with my sister on friday at 3pm")
meet = json.load(open(mp))
check("a pronoun after 'with' is not a person",
      not any("sister" in str(m.get("who", "")).lower() for m in meet),
      str([m.get("who") for m in meet[-2:]]))

r = ctl.handle("when is my meeting with isla")
check("lower-case name filters a question",
      r.get("status") == "done" and bool(r.get("records"))
      and all(x.get("who") == "isla" for x in r["records"]),
      str(r.get("records")))

ctl.handle("schedule a meeting with Priya on wednesday at 10:00")
meet = json.load(open(mp))
check("capitalised names still bind",
      any(m.get("who") == "Priya" for m in meet),
      str([m.get("who") for m in meet[-3:]]))

print()
if FAILS:
    print("MULTIARG-FAIL (%s)" % "; ".join(FAILS))
    sys.exit(1)
print("MULTIARG-DONE")
