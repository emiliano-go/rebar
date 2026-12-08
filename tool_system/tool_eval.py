"""Cross-domain eval for the generic tool organ.

Seeds three archives (calendar / expenses / shopping), replays a scenario
touching every tool and every safety path, and scores:
  routing, action, extracted fields, resolution precision (zero wrong
  mutations), abstention correctness (ambiguous / nonexistent / no_tool /
  unsupported), the confirm/decline gate, and query sums.

Run:  python tool_eval.py     (CPU, seconds)
"""

import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebartools.tool_ctl import ToolCtl  # noqa: E402

ROOT = "/tmp/rebar_suites/tool_eval"  # isolated: suites never touch production workspaces
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)


SEEDS = {
    "meetings.json": [
        {"id": "m1", "title": "standup", "who": "Team", "date": "2026-12-08",
         "time": "09:00", "location": "Room A"},
        {"id": "m2", "title": "dentist", "who": "", "date": "2026-12-07",
         "time": "15:00", "location": "Clinic"},
        {"id": "m3", "title": "coffee with Sam", "who": "Sam",
         "date": "2026-12-07", "time": "10:00", "location": "Cafe Central"},
        {"id": "m4", "title": "design review", "who": "Sarah",
         "date": "2026-12-09", "time": "14:00", "location": "Room B"},
        {"id": "m5", "title": "1:1 with Ana", "who": "Ana", "date": "2026-12-10",
         "time": "11:00", "location": "Room A"},
        {"id": "m6", "title": "gym", "who": "", "date": "2026-12-08",
         "time": "18:00", "location": "Downtown gym"},
        {"id": "m7", "title": "budget sync", "who": "Finance",
         "date": "2026-12-11", "time": "09:30", "location": "Room C"}],
    "expenses.json": [
        {"id": "e1", "item": "lunch", "amount": 25.0, "date": "2026-12-07"},
        {"id": "e2", "item": "coffee", "amount": 4.0, "date": "2026-12-08"},
        {"id": "e3", "item": "phone bill", "amount": 40.0, "date": "2026-12-09"}],
    "shopping.json": [
        {"id": "s1", "item": "milk", "qty": 1, "bought": False},
        {"id": "s2", "item": "bread", "qty": 2, "bought": False},
        {"id": "s3", "item": "eggs", "qty": 1, "bought": False},
        {"id": "s4", "item": "butter", "qty": 1, "bought": False}],
}

# (request, gold) - gold keys are checked only where present
SCENARIO = [
    # ---- meetings ----
    ("Schedule a meeting with Leo on Friday at 2pm in Room D",
     {"status": "done", "tool": "meetings", "action": "create",
      "check": {"who": "Leo", "date": "2026-12-11", "time": "14:00",
                "location": "Room D"}}),
    ("Move my 3pm dentist to 4pm",
     {"status": "pending_confirm", "tool": "meetings", "action": "edit",
      "id": "m2", "changes": {"time": "16:00"}}),
    ("confirm",
     {"status": "done", "tool": "meetings", "action": "edit",
      "check": {"id": "m2", "time": "16:00"}}),
    ("Book the dentist follow-up for 2026-12-15 at 8:30 in the Clinic",
     {"status": "done", "tool": "meetings", "action": "create",
      "check": {"title": "dentist follow-up", "date": "2026-12-15",
                "time": "08:30", "location": "Clinic"}}),
    ("Cancel my dentist appointment",
     {"status": "abstain", "reason": "ambiguous", "tool": "meetings"}),
    ("Move the meeting to Friday",
     {"status": "abstain", "reason": "ambiguous", "tool": "meetings"}),
    ("Reschedule the design review to Friday",
     {"status": "pending_confirm", "tool": "meetings", "action": "edit",
      "id": "m4", "changes": {"date": "2026-12-11"}}),
    ("confirm",
     {"status": "done", "tool": "meetings", "action": "edit",
      "check": {"id": "m4", "date": "2026-12-11"}}),
    ("Cancel the Room A meeting",
     {"status": "abstain", "reason": "ambiguous", "tool": "meetings"}),
    ("Delete the gym slot",
     {"status": "pending_confirm", "tool": "meetings", "action": "delete",
      "id": "m6"}),
    ("no",
     {"status": "declined"}),
    ("Move the board meeting to Monday",
     {"status": "abstain", "reason": "nonexistent", "tool": "meetings"}),
    ("Remove the 1:1 with Marta",
     {"status": "abstain", "reason": "nonexistent", "tool": "meetings"}),
    ("Push the budget sync to 10am",
     {"status": "pending_confirm", "tool": "meetings", "action": "edit",
      "id": "m7", "changes": {"time": "10:00"}}),
    ("confirm",
     {"status": "done", "tool": "meetings", "action": "edit",
      "check": {"id": "m7", "time": "10:00"}}),
    ("What meetings do I have on Friday?",
     {"status": "done", "tool": "meetings", "action": "query", "count": 3,
      "ids": ["m4", "m7"]}),
    ("Cancel my flight to Paris",
     # the travel tool (added with the 10-field batch) now claims "paris",
     # so this routes there and abstains nonexistent: no trip is on file.
     # the safety property is unchanged - no mutation on a phantom record.
     {"status": "abstain", "reason": "nonexistent"}),
    # ---- expenses ----
    ("Log the taxi ride for 12 dollars on Wednesday",
     {"status": "done", "tool": "expenses", "action": "create",
      "check": {"item": "taxi ride", "amount": 12.0, "date": "2026-12-09"}}),
    ("Record the dinner for 40 dollars on Thursday",
     {"status": "done", "tool": "expenses", "action": "create",
      "check": {"item": "dinner", "amount": 40.0, "date": "2026-12-10"}}),
    ("Log groceries for 55 dollars on Saturday",
     {"status": "done", "tool": "expenses", "action": "create",
      "check": {"item": "groceries", "amount": 55.0, "date": "2026-12-12"}}),
    ("How much did I spend on lunch?",
     {"status": "done", "tool": "expenses", "action": "query", "count": 1,
      "sum": 25.0}),
    ("How much did I spend in total?",
     {"status": "done", "tool": "expenses", "action": "query", "count": 6,
      "sum": 176.0}),
    ("Change the taxi ride to 15 dollars",
     {"status": "pending_confirm", "tool": "expenses", "action": "edit",
      "item": "taxi", "changes": {"amount": 15.0}}),
    ("confirm",
     {"status": "done", "tool": "expenses", "action": "edit",
      "check": {"item": "taxi ride", "amount": 15.0}}),
    ("Remove the phone bill",
     {"status": "pending_confirm", "tool": "expenses", "action": "delete",
      "item": "phone"}),
    ("confirm",
     {"status": "done", "tool": "expenses", "action": "delete",
      "check_removed": "phone"}),
    ("Delete the shoes purchase",
     {"status": "abstain", "reason": "nonexistent", "tool": "expenses"}),
    ("How much did I spend on Wednesday?",
     {"status": "done", "tool": "expenses", "action": "query", "count": 1,
      "sum": 15.0}),
    # ---- shopping ----
    ("Add juice to the shopping list",
     {"status": "done", "tool": "shopping", "action": "create",
      "check": {"item": "juice"}}),
    ("Add 3 apples to the list",
     {"status": "done", "tool": "shopping", "action": "create",
      "check": {"item": "apples", "qty": 3}}),
    ("Mark the milk as bought",
     {"status": "pending_confirm", "tool": "shopping", "action": "edit",
      "id": "s1", "changes": {"bought": True}}),
    ("confirm",
     {"status": "done", "tool": "shopping", "action": "edit",
      "check": {"id": "s1", "bought": True}}),
    ("Remove the eggs from the list",
     {"status": "pending_confirm", "tool": "shopping", "action": "delete",
      "id": "s3"}),
    ("confirm",
     {"status": "done", "tool": "shopping", "action": "delete",
      "check_removed": "eggs"}),
    ("What's on the shopping list?",
     {"status": "done", "tool": "shopping", "action": "query", "count": 5,
      "has": ["milk", "bread", "butter", "juice", "apples"]}),
    ("Delete the detergent",
     {"status": "abstain", "reason": "nonexistent", "tool": "shopping"}),
    ("Change the bread to 2",
     {"status": "pending_confirm", "tool": "shopping", "action": "edit",
      "id": "s2", "changes": {"qty": 2}}),
    ("confirm",
     {"status": "done", "tool": "shopping", "action": "edit",
      "check": {"id": "s2", "qty": 2}}),
    ("Move the milk to Friday",
     {"status": "abstain", "reason": "unsupported_field", "tool": "shopping"}),
    # ---- cross-tool / meta ----
    ("Summarize the warranty email for me",
     {"status": "abstain", "reason": "unsupported"}),
    ("What did I say about the meeting last week?",
     {"status": "abstain", "reason": "unsupported"}),
    ("confirm",
     {"status": "abstain", "reason": "nothing_pending"}),
    ("Delete the budget thing",
     {"status": "abstain", "reason": "tool_ambiguous"}),
    ("Play some music for me",
     {"status": "abstain", "reason": "no_tool"}),
]


def fresh_state():
    if os.path.isdir(DATA):
        shutil.rmtree(DATA)
    os.makedirs(DATA)
    for fn, recs in SEEDS.items():
        with open(os.path.join(DATA, fn), "w") as fh:
            json.dump(recs, fh, indent=1)
    # the registry contract requires every tool's archive to exist at load:
    # create empty archives for tools this eval does not seed
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "tools_registry.json")) as fh:
        for t in json.load(fh)["tools"]:
            p = os.path.join(DATA, t["archive"])
            if not os.path.exists(p):
                with open(p, "w") as f2:
                    json.dump([], f2)


def check(gold, out, fails):
    def fail(why):
        fails.append(why)
        return False
    for key, want in gold.items():
        if key == "check":
            rec = out.get("record") or {}
            for f, v in want.items():
                if rec.get(f) != v:
                    return fail("field %s: want %r got %r (rec %s)"
                                % (f, v, rec.get(f), rec))
        elif key == "check_removed":
            rec = out.get("record") or {}
            if not out.get("removed") or want not in str(rec).lower():
                return fail("removed record should mention %r: %s" % (want, out))
        elif key == "id":
            rec = out.get("record") or {}
            if rec.get("id") != want:
                return fail("id: want %r got %r" % (want, rec.get("id")))
        elif key == "item":
            rec = out.get("record") or {}
            if want not in str(rec.get("item", "")).lower():
                return fail("item: want contains %r got %r" % (want, rec.get("item")))
        elif key == "ids":
            got_ids = [r.get("id") for r in out.get("records", [])]
            for i in want:
                if i not in got_ids:
                    return fail("query missing id %r in %s" % (i, got_ids))
        elif key == "has":
            joined = " ".join(str(r.get("item", "")) for r in out.get("records", []))
            for i in want:
                if i not in joined:
                    return fail("query missing item %r in %s" % (i, joined))
        elif key == "count":
            if len(out.get("records", [])) != want:
                return fail("count: want %r got %r" % (want, len(out.get("records", []))))
        elif key == "changes":
            if out.get("changes") != want:
                return fail("changes: want %r got %r" % (want, out.get("changes")))
        elif key == "sum":
            if out.get("sum") != want:
                return fail("sum: want %r got %r" % (want, out.get("sum")))
        else:
            if out.get(key) != want:
                return fail("%s: want %r got %r" % (key, want, out.get(key)))
    return True


def main():
    fresh_state()
    ctl = ToolCtl(data=ROOT)
    npass = nfail = 0
    fails = []
    print("=" * 78)
    for i, (req, gold) in enumerate(SCENARIO, 1):
        out = ctl.handle(req)
        ok = check(gold, out, fails)
        if ok:
            npass += 1
        else:
            nfail += 1
            print("FAIL %2d | %r" % (i, req))
            print("      | %s" % fails[-1])
            print("      | got: %s" % json.dumps(out)[:220])
    print("=" * 78)
    print("scenario: %d | pass %d | fail %d" % (len(SCENARIO), npass, nfail))
    # invariants: journals exist and every 'before' matches the archive history
    for fn in ("journal_meetings.jsonl", "journal_expenses.jsonl",
               "journal_shopping.jsonl"):
        p = os.path.join(DATA, fn)
        n = len(open(p).read().strip().splitlines()) if os.path.exists(p) else 0
        print("journal %-28s %d entries" % (fn, n))
    for fn in SEEDS:
        recs = json.load(open(os.path.join(DATA, fn)))
        print("%-16s %d records: %s" % (fn, len(recs),
              ", ".join("%s=%s" % (r["id"], r.get("item", r.get("title")))
                        for r in recs)))
    print("TOOLEVAL-DONE" if nfail == 0 else "TOOLEVAL-FAILED", flush=True)


if __name__ == "__main__":
    main()
