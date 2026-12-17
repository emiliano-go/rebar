#!/usr/bin/env python3
"""Plan model hardening battery: the edges compose/sustain/repair/replan
must survive. Every gate runs through ToolCtl.handle(). Fail-safe rule
under test everywhere: an unresolvable reference becomes a question or a
refusal - never a guessed record, never a crash."""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["REBAR_TOTEM"] = "0"

import rebartools.tool_ctl as tool_ctl  # noqa: E402
from core_py import sqlite_store  # noqa: E402

ROOT = "/tmp/rebar_plan_hard"
PASSED = []
FAILED = []


def gate(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else " - " + str(detail)))


def new_ctl(user):
    d = os.path.join(ROOT, "data", "users", user)
    os.makedirs(d, exist_ok=True)
    return tool_ctl.ToolCtl(user=user, data=os.path.join(ROOT, "data"))


def load(user, archive):
    got = sqlite_store.load_records(
        os.path.join(ROOT, "data", "users", user), archive[:-len(".json")])
    return got[1] if got else []


def seed(ctl, text):
    r = ctl.handle(text)
    assert r.get("status") == "done" and r.get("action") == "create", r
    return r


def fresh():
    shutil.rmtree(ROOT, ignore_errors=True)
    os.makedirs(ROOT, exist_ok=True)


fresh()

# H1 - cancel while a plan step pends behind the confirm gate: one turn must
# decline the pending AND cancel the plan; nothing may be edited.
c = new_ctl("h1")
seed(c, "add milk to the shopping list")
r = c.handle("show my shopping list then change the milk to 2")
gate("H1a plan edit step pends", r.get("status") == "pending_confirm", r)
r = c.handle("cancel the plan")
gate("H1b cancel during confirm is one step",
     r.get("tool") == "plan" and r.get("action") == "cancel", r)
gate("H1c milk qty untouched", load("h1", "shopping.json")[0].get("qty") in (None, 1),
     load("h1", "shopping.json"))
r = c.handle("plan status")
gate("H1d no plan remains", r.get("status") == "abstain", r)

# H2 - implicit offset over an event that does not exist: a question, never
# an undated meeting.
c = new_ctl("h2")
r = c.handle("schedule a meeting about taxes three days before my dentist appointment")
gate("H2a unresolvable offset -> repair", r.get("status") == "plan_repair", r)
gate("H2b question names the date", "date" in str(r.get("question", "")).lower(), r)
gate("H2c no meeting created", load("h2", "meetings.json") == [], load("h2", "meetings.json"))

# H3 - two weeks before = 14 days.
c = new_ctl("h3")
seed(c, "schedule a dentist appointment on 2026-12-09 at 10:00")
r = c.handle("schedule a meeting about filing two weeks before my dentist appointment")
meetings = load("h3", "meetings.json")
gate("H3 two weeks before -> 2026-11-25",
     r.get("action") == "complete" and any(m.get("date") == "2026-11-25" for m in meetings),
     (r, meetings))

# H4 - more than six clauses is not a plan; no crash, no plan state.
c = new_ctl("h4")
r = c.handle("add milk then show list then add bread then show list then add soap then show list then add eggs")
gate("H4 over-cap compound -> no plan",
     not (r.get("tool") == "plan") and os.path.exists(os.path.join(
         ROOT, "data", "users", "h4", "plan.json")) is False, r)

# H5 - a verbless answer to a repair question pauses the plan and answers
# normally; the plan survives and can be resumed.
c = new_ctl("h5")
seed(c, "add milk to the shopping list")
r = c.handle("open the flurb then add soap to the shopping list")
gate("H5a step1 asks for repair", r.get("status") == "plan_repair", r)
r = c.handle("blue cheese")
gate("H5b verbless answer -> normal abstain", r.get("status") == "abstain", r)
r = c.handle("plan status")
gate("H5c plan survives the pause", r.get("tool") == "plan" and
     any("needs a clearer ask" in s for s in r.get("plan", [])), r)
r = c.handle("skip this step")
gate("H5d skip resumes the rest", r.get("action") == "complete" and
     any(x.get("item") == "soap" for x in load("h5", "shopping.json")),
     (r, load("h5", "shopping.json")))

# H6 - a facts teach step composes with a query step ("wifi password" would
# be refused by the secret scan by design - so use a benign fact).
c = new_ctl("h6")
r = c.handle("remember that my dentist is Dra. Ruiz then show my shopping list")
facts = load("h6", "facts.json")
gate("H6 facts+query compound", r.get("action") == "complete" and
     any("ruiz" in str(f.get("value", "")).lower() for f in facts), (r, facts))

# H7 - a declined confirm pauses; a NEW compound then replaces the old plan;
# the abandoned edit never happens.
c = new_ctl("h7")
seed(c, "add milk to the shopping list")
r = c.handle("show my shopping list then change the milk to 2")
gate("H7a edit step pends", r.get("status") == "pending_confirm", r)
r = c.handle("hold on")
gate("H7b decline pauses", r.get("status") == "declined", r)
r = c.handle("show my shopping list then add eggs to the shopping list")
gate("H7c new compound wins", r.get("action") == "complete" and
     any(x.get("item") == "eggs" for x in load("h7", "shopping.json")), r)
gate("H7d abandoned edit never ran",
     all(x.get("qty") in (None, 1) for x in load("h7", "shopping.json")),
     load("h7", "shopping.json"))

# H8 - her/him bind to the previous step's value. Since the args-battery
# hardening (REQ_FIELDS), a meeting create needs date AND time, so the
# time-less step asks first; the binding is verified on the completed
# record after the user restates the step with a time.
c = new_ctl("h8")
seed(c, "remember that my sister is Nina")
r = c.handle("what is my sister then schedule a meeting with her on 2026-12-20")
gate("H8 asks for the time (meetings need date and time)",
     r.get("status") == "plan_repair" and "time" in r.get("question", ""), r)
r = c.handle("schedule a meeting with her on 2026-12-20 at 3pm")
meetings = load("h8", "meetings.json")
gate("H8 her -> Nina", r.get("action") == "complete" and
     any(m.get("who", "").lower() == "nina" for m in meetings), (r, meetings))

# H9 - a corrupted plan.json loads clean, no crash.
c = new_ctl("h9")
open(os.path.join(ROOT, "data", "users", "h9", "plan.json"), "w").write("{corrupt")
r = c.handle("add milk to the shopping list")
gate("H9 corrupt plan state survives", r.get("status") == "done", r)

# H10 - word-number offsets: "one day before".
c = new_ctl("h10")
seed(c, "schedule a dentist appointment on 2026-12-09 at 10:00")
r = c.handle("schedule a meeting about review one day before my dentist appointment")
meetings = load("h10", "meetings.json")
gate("H10 one day before -> 2026-12-08",
     r.get("action") == "complete" and
     any(m.get("date") == "2026-12-08" for m in meetings), (r, meetings))

# H11 - dd/mm/yy dates resolve inside plan steps (engine dates are ISO).
# Same REQ_FIELDS doctrine as H8: the step carries a date but no time, so
# it asks first; the offset arithmetic re-applies to the restated step.
c = new_ctl("h11")
seed(c, "add milk to the shopping list")
r = c.handle("show my shopping list then schedule a meeting about taxes "
             "three days before 09/12/26")
gate("H11 asks for the time (meetings need date and time)",
     r.get("status") == "plan_repair" and "time" in r.get("question", ""), r)
r = c.handle("schedule a meeting about taxes three days before 09/12/26 at 3pm")
meetings = load("h11", "meetings.json")
gate("H11 dd/mm offset -> 2026-12-06",
     r.get("action") == "complete" and
     any(m.get("date") == "2026-12-06" for m in meetings), (r, meetings))

# H12 - plans are per user: alice's plan state is invisible to bob.
c = new_ctl("h12a")
seed(c, "add milk to the shopping list")
c.handle("show my shopping list then change the milk to 2")
c.handle("hold on")
gate("H12a alice plan file exists", os.path.exists(os.path.join(
    ROOT, "data", "users", "h12a", "plan.json")))
b = new_ctl("h12b")
r = b.handle("plan status")
gate("H12b bob has no plan", r.get("status") == "abstain", r)
r = b.handle("add bread to the shopping list")
gate("H12c bob works normally", r.get("status") == "done" and r.get("action") == "create", r)

print("\nHARD-RESULT %d/%d" % (len(PASSED), len(PASSED) + len(FAILED)))
for f in FAILED:
    print("  fail: %s" % f)
sys.exit(1 if FAILED else 0)
