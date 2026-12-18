#!/usr/bin/env python3
"""Proactive system tests (roadmap Phase 6): detection ladder,
approve/schedule, permission-tier ticks. Hermetic."""
import datetime
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ.setdefault("REBAR_TOTEM", "0")
# Schedules without a timezone default to the server zone; pin it so these
# gates are hermetic, and name a zone explicitly in the zone-aware gates.
os.environ["REBAR_TZ"] = "UTC"

fails = 0


def check(name, cond, extra=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)[:200]))
    if not cond:
        fails += 1


import pipeline as pl  # noqa: E402
import proactive as pa  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

ctl = ToolCtl(user="protest", data=tempfile.mkdtemp())

entries = []
for i in range(6):
    entries.append({"tool": "lookup", "action": "search", "status": "done",
                    "ts": "2026-12-%02dT09:00:00+00:00" % (i + 1)})
    entries.append({"tool": "fetch", "action": "get", "status": "done",
                    "ts": "2026-12-%02dT09:01:00+00:00" % (i + 1)})
for i in range(3):
    entries.append({"tool": "clock", "action": "read", "status": "done",
                    "ts": "2026-12-%02dT10:00:00+00:00" % (i + 1)})

found = pa.detect(entries)
by_steps = {tuple((s["tool"], s["action"]) for s in c["steps"]): c
            for c in found}
pair = by_steps.get((("lookup", "search"), ("fetch", "get")))
check("detector finds repeated pair at established level",
      pair is not None and pair["count"] == 6
      and pair["confidence"] == "established"
      and pair["success_rate"] == 1.0
      and pair.get("typical_hour") == "09:00", found)
single = by_steps.get((("clock", "read"),))
check("detector finds suspected single",
      single is not None and single["confidence"] == "suspected", found)

ctl._settings_load = lambda: {}
cards = pa.cards(ctl, entries)
card = next((c for c in cards if c["id"] == pair["id"]), None)
check("established pattern promoted to suggested card",
      card is not None and card["state"] == "suggested"
      and card["evidence"], cards)

approved = pa.approve(ctl, pair["id"], entries)
check("approve transitions state",
      approved is not None and approved["state"] == "approved", approved)
pipe = pa.schedule_pipeline(ctl, pair["id"],
                             {"every": "day", "at": "09:00"}, entries)
check("schedule saves pipeline file",
      pipe is not None and "proactive_" in pipe["name"]
      and pipe["name"] in pl.list_pipelines(ctl), pipe)
check("schedule persists its resolved zone",
      pipe is not None and pipe["schedule"].get("timezone") == "UTC",
      pipe)
zoned_card = next((c for c in pa.cards(ctl, entries)
                   if c["id"] == pair["id"]), None)
check("card echoes the scheduled zone",
      zoned_card is not None
      and (zoned_card.get("schedule") or {}).get("timezone") == "UTC",
      zoned_card)

# A schedule's wall clock is its named zone, not UTC: 09:00 in Montevideo is
# 12:00 UTC, and it is not due a minute early.
ctlZ = ToolCtl(user="protestZ", data=tempfile.mkdtemp())
ctlZ._settings_load = lambda: {"rebar_proactive_mode": "prepare"}
zoned = {"every": "day", "at": "09:00", "timezone": "America/Montevideo"}
pl.save_pipeline(ctlZ, {"name": "zoned", "version": 1, "steps": [
    {"id": "s1", "tool": "lookup", "action": "query", "args": {},
     "depends_on": []}], "schedule": zoned})
pa._save_state(ctlZ, {"z": {"state": "scheduled", "pipeline": "zoned",
                           "schedule": zoned,
                           "last_run": "2026-12-13T12:00:00+00:00"}})
early = pa.tick(ctlZ, now=datetime.datetime(
    2026, 12, 14, 11, 59, tzinfo=datetime.timezone.utc))
on_time = pa.tick(ctlZ, now=datetime.datetime(
    2026, 12, 14, 12, 0, tzinfo=datetime.timezone.utc))
check("zoned schedule is due at local 09:00",
      early["actions"] == [] and len(on_time["actions"]) == 1
      and on_time["actions"][0]["id"] == "z", (early, on_time))
os.environ["REBAR_TZ"] = "America/Montevideo"
try:
    zoned_task = pa.save_task(ctlZ, {
        "name": "Zoned task",
        "trigger": {"type": "time",
                    "schedule": {"every": "day", "at": "09:00"}},
        "recipe": {"kind": "brief"},
    })
finally:
    os.environ["REBAR_TZ"] = "UTC"
check("task schedule records the owner zone",
      zoned_task["schedule"].get("timezone") == "America/Montevideo"
      and zoned_task["trigger"]["schedule"].get("timezone")
      == "America/Montevideo", zoned_task)

# observe tick: due pipeline is NOT executed
ctl._settings_load = lambda: {"rebar_proactive_mode": "observe"}
r = pa.tick(ctl)
check("observe mode executes nothing", r["actions"] == [], r)

# prepare tick: validates only
ctl._settings_load = lambda: {"rebar_proactive_mode": "prepare"}
r = pa.tick(ctl, now=datetime.datetime(2026, 12, 14, 10, 0,
                                       tzinfo=datetime.timezone.utc))
check("prepare mode validates due pipeline",
      len(r["actions"]) == 1 and r["actions"][0]["action"] == "prepared"
      and r["actions"][0]["valid"] is True, r)

# act tick with a failing pipeline must leave the slot due so the next tick
# retries it, instead of advancing last_run and never running it again
ctlF = ToolCtl(user="protestF", data=tempfile.mkdtemp())
ctlF._settings_load = lambda: {"rebar_proactive_mode": "act"}
pl.save_pipeline(ctlF, {"name": "failing", "version": 1, "steps": [
    {"id": "s1", "tool": "no_such_tool", "args": {}, "depends_on": []}],
    "schedule": {"every": "day", "at": "00:00"}})
stateF = {"pat": {"state": "scheduled", "pipeline": "failing",
                  "schedule": {"every": 60}, "last_run": None}}
pa._save_state(ctlF, stateF)
whenF = datetime.datetime(2026, 12, 16, 0, 0, tzinfo=datetime.timezone.utc)
r1 = pa.tick(ctlF, now=whenF)
r2 = pa.tick(ctlF, now=whenF + datetime.timedelta(minutes=1))
check("failed act run stays due",
      r1["actions"][0]["status"] == "failed"
      and len(r2["actions"]) == 1 and r2["actions"][0]["id"] == "pat",
      (r1, r2))
check("failed act run leaves last_run unset",
      (pa._load_state(ctlF).get("pat") or {}).get("last_run") is None,
      pa._load_state(ctlF))

# --- wired recording hook and local act execution ---
ctl2 = ToolCtl(user="protest2", data=tempfile.mkdtemp())
ctl2._settings_save({"rebar_record": True})
# The hook list lives in the MCP engine process now, so the local proxy has
# no `_hooks` to inspect; the journal gates below are the observable proof.
check("record hook installs on request", ctl2.ensure_record_hook(), "refused")
for _ in range(3):
    ctl2.handle("add milk to my shopping list")
    ctl2.handle("show my shopping list")
journal = pl.load_journal(ctl2)
check("recorded turns populate the pipeline journal",
      len(journal) == 6 and journal[0]["tool"] == "shopping"
      and journal[0]["args"].get("item") == "milk", journal[:2])
wired_cards = pa.cards(ctl2)
wired_pair = next((c for c in wired_cards if len(c["steps"]) == 2), None)
check("recorded turns become a proactive suggestion",
      wired_pair is not None and wired_pair["steps"][0]["tool"] == "shopping",
      wired_cards)
if wired_pair is not None:
    pa.approve(ctl2, wired_pair["id"])
    wired_pipe = pa.schedule_pipeline(
        ctl2, wired_pair["id"], {"every": "day", "at": "09:00"})
    check("scheduled proactive pipeline keeps recorded args",
          wired_pipe is not None
          and wired_pipe["steps"][0]["args"].get("item") == "milk",
          wired_pipe)
    ctl2._settings_save({"rebar_record": True,
                         "rebar_proactive_mode": "act"})
    wired_r = pa.tick(ctl2, now=datetime.datetime(
        2026, 12, 14, 10, 0, tzinfo=datetime.timezone.utc))
    check("act mode executes the local record pipeline",
          len(wired_r["actions"]) == 1
          and wired_r["actions"][0]["status"] == "done", wired_r)

# --- general tasks, brief, feedback, approvals, notifications ---
ctl3 = ToolCtl(user="protest3", data=tempfile.mkdtemp())
ctl3._settings_save({"rebar_proactive_mode": "act"})
ctl3.handle("add meeting with Ana on 2026-12-15 at 10:00")
now = datetime.datetime(2026, 12, 14, 10, 0, tzinfo=datetime.timezone.utc)
brief_task = pa.save_task(ctl3, {
    "name": "Morning brief",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "brief"},
})
check("general brief task needs no approval",
      brief_task["requires_approval"] is False and brief_task["approved"] is True,
      brief_task)
tick3 = pa.tick(ctl3, now=now)
check("time task runs in act mode",
      any(a.get("id") == brief_task["id"] and a.get("status") == "done"
          for a in tick3["actions"]), tick3)
brief1 = pa.brief(ctl3, now=now)
check("brief cites dated local records",
      brief1["counts"]["needs_attention"] + brief1["counts"]["upcoming"] >= 1,
      brief1["counts"])
item = (brief1["sections"]["needs_attention"]
        or brief1["sections"]["upcoming"])[0]
pa.record_feedback(ctl3, item["id"], "dismiss")
brief2 = pa.brief(ctl3, now=now)
check("dismissed brief item stays hidden",
      item["id"] not in [i["id"] for sec in brief2["sections"].values()
                         for i in sec], brief2)
note = pa.add_notification(ctl3, "test", "card 4111 1111 1111 1111",
                           "key sk-abcdefghijklmnop")
check("sensitive notification text is redacted",
      "4111" not in note["title"] and "sk-" not in note["detail"], note)
pa.mark_notifications_read(ctl3)
check("notifications mark read",
      pa.notifications(ctl3) == [], pa.notifications(ctl3))

# record trigger: first tick baselines, a record change fires next tick
rec_task = pa.save_task(ctl3, {
    "name": "Shopping changed",
    "trigger": {"type": "record", "tool": "shopping"},
    "recipe": {"kind": "brief"},
})
pa.tick(ctl3, now=now)
ctl3.handle("add milk to my shopping list")
r_rec = pa.tick(ctl3, now=now + datetime.timedelta(seconds=1))
check("record trigger fires after a change",
      any(a.get("id") == rec_task["id"] for a in r_rec["actions"]), r_rec)

# MCP connection trigger with a stubbed cached feed
import dashboard_connections as _dc  # noqa: E402
_old_feed = _dc.feed
_feed_state = {"items": [{"id": "i1", "title": "Issue one", "date": ""}]}
_dc.feed = lambda data, refresh=False: {
    "connections": [{"id": "c1", "title": "Demo", "items": _feed_state["items"]}]}
try:
    mcp_task = pa.save_task(ctl3, {
        "name": "MCP watch",
        "trigger": {"type": "mcp", "connection": "c1"},
        "recipe": {"kind": "brief"},
    })
    pa.tick(ctl3, now=now)
    _feed_state["items"] = [{"id": "i2", "title": "Issue two", "date": ""}]
    r_mcp = pa.tick(ctl3, now=now + datetime.timedelta(seconds=1))
    check("MCP connection trigger fires on a new item",
          any(a.get("id") == mcp_task["id"] for a in r_mcp["actions"]), r_mcp)
finally:
    _dc.feed = _old_feed

# write task requires approval, pauses, then runs after approval
write_task = pa.save_task(ctl3, {
    "name": "Add tea",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "query", "tool": "shopping", "action": "create",
               "args": {"item": "tea"}},
})
check("write task needs approval", write_task["requires_approval"] is True
      and write_task["approved"] is False, write_task)
ctl3._settings_save({"rebar_proactive_mode": "act"})
wait_r = pa.tick(ctl3, now=now)
check("write task pauses awaiting approval",
      any(a.get("id") == write_task["id"]
          and a.get("status") == "awaiting_approval"
          for a in wait_r["actions"]), wait_r)
pa.approve_task(ctl3, write_task["id"])
done_r = pa.tick(ctl3, now=now + datetime.timedelta(days=1))
check("approved write task runs on its next schedule",
      any(a.get("id") == write_task["id"] and a.get("status") == "done"
          for a in done_r["actions"]), done_r)
note2 = pa.record_job_runs(ctl3, {"runs": [{
    "job": "j1", "kind": "daily", "status": "failed"}]})
check("job runs become coordinator notifications",
      len(note2) == 1 and "Job j1" in note2[0]["title"], note2)

# --- reasoning-path tasks, creation baseline, and brief grouping ---
ctl4 = ToolCtl(user="protest4", data=tempfile.mkdtemp())
ctl4._settings_save({"rebar_proactive_mode": "act"})
ctl4.handle("add milk to my shopping list")
rec_now = pa.save_task(ctl4, {
    "name": "Watch shopping immediately",
    "trigger": {"type": "record", "tool": "shopping"},
    "recipe": {"kind": "brief"},
})
check("record task is baselined at creation",
      rec_now.get("last_fingerprint") is not None, rec_now)
ctl4.handle("add bread to my shopping list")
r_immediate = pa.tick(ctl4, now=now)
check("record change right after creation fires without a baseline tick",
      any(a.get("id") == rec_now["id"] for a in r_immediate["actions"]),
      r_immediate)

ask_task = pa.save_task(ctl4, {
    "name": "Ask shopping",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "ask", "text": "show my shopping list"},
})
check("ask task requires approval by default",
      ask_task["requires_approval"] is True and ask_task["approved"] is False,
      ask_task)
ask_wait = pa.tick(ctl4, now=now)
check("ask task pauses for approval",
      any(a.get("id") == ask_task["id"]
          and a.get("status") == "awaiting_approval"
          for a in ask_wait["actions"]), ask_wait)
pa.approve_task(ctl4, ask_task["id"])
ask_run = pa.tick(ctl4, now=now + datetime.timedelta(days=1))
check("approved ask task runs",
      any(a.get("id") == ask_task["id"] and a.get("status") == "done"
          for a in ask_run["actions"]), ask_run)
ran = next((t for t in pa.list_tasks(ctl4)
            if t.get("id") == ask_task["id"]), {})
check("ask task records reasoning path and answer",
      bool(ran.get("last_reasoning")) and "doorman" in ran["last_reasoning"]
      and bool(ran.get("last_answer")), ran)

ctl4.handle("add meeting with Ana on 2026-12-15 at 10:00")
# A second, distinct record with the same title and date: the record layer
# refuses an exact duplicate, and grouping is about equal brief items.
ctl4.handle("add meeting with Ana on 2026-12-15 at 11:00")
grouped = pa.brief(ctl4, now=now)
group_items = [i for i in grouped["sections"]["needs_attention"]
               if i.get("title") == "meeting with Ana"]
check("brief groups identical dated records",
      len(group_items) == 1 and "2 records" in group_items[0]["detail"],
      group_items)

# --- multi-trigger, run-now API trigger, auto-pause, feedback mute ---
ctl5 = ToolCtl(user="protest5", data=tempfile.mkdtemp())
ctl5._settings_save({"rebar_proactive_mode": "act"})
ctl5.handle("add milk to my shopping list")
multi = pa.save_task(ctl5, {
    "name": "Multi trigger task",
    "triggers": [{"type": "api"},
                 {"type": "record", "tool": "shopping"}],
    "recipe": {"kind": "brief"},
})
check("task supports multiple triggers",
      len(multi.get("triggers") or []) == 2, multi)
ctl5.handle("add bread to my shopping list")
tr_multi = pa.tick(ctl5, now=now)
check("multi-trigger task fires on the record trigger",
      any(a.get("id") == multi["id"] for a in tr_multi["actions"]),
      tr_multi)
manual = pa.save_task(ctl5, {
    "name": "Manual task",
    "trigger": {"type": "api"},
    "recipe": {"kind": "ask", "text": "show my shopping list",
               "requires_approval": False},
})
run = pa.run_task_now(ctl5, manual["id"], now=now)
check("run-now/api trigger executes immediately",
      run is not None and run.get("status") == "done"
      and bool(run.get("reasoning")), run)
mstate = next(t for t in pa.list_tasks(ctl5) if t["id"] == manual["id"])
check("run history recorded",
      len(mstate.get("history") or []) == 1
      and mstate["history"][0].get("trigger") == "run_now", mstate)

fail_task = pa.save_task(ctl5, {
    "name": "Always failing",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "ask", "text": "this is a nonsensical unsupported request",
               "requires_approval": False},
})
for offset in (0, 1, 2):
    pa.tick(ctl5, now=now + datetime.timedelta(days=offset))
fterm = next(t for t in pa.list_tasks(ctl5) if t["id"] == fail_task["id"])
check("task auto-pauses after three failures",
      fterm.get("enabled") is False
      and "3 failures" in (fterm.get("paused_reason") or ""), fterm)

ctl6 = ToolCtl(user="protest6", data=tempfile.mkdtemp())
ctl6.handle("add meeting with Ana on 2026-12-15 at 10:00")
for idx in range(3):
    pa.record_feedback(ctl6, "synthetic-item-%d" % idx, "dismiss",
                       category="overdue")
muted_brief = pa.brief(ctl6, now=now)
check("three dismissals mute a category for seven days",
      "overdue" in muted_brief.get("muted_categories", [])
      and all(i.get("reason") != "overdue"
              for i in muted_brief["sections"]["needs_attention"]),
      muted_brief)

# --- edge cases: approval, trigger consumption, persistence, limits ---
ctl7 = ToolCtl(user="protest7", data=tempfile.mkdtemp())
ctl7._settings_save({"rebar_proactive_mode": "act"})
read_task = pa.save_task(ctl7, {
    "name": "read only",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "brief"},
})
edited = pa.save_task(ctl7, {
    "id": read_task["id"],
    "recipe": {"kind": "query", "tool": "shopping", "action": "create",
               "args": {"item": "tea"}},
})
check("editing a task into a write drops the old approval",
      edited["requires_approval"] is True and edited["approved"] is False,
      edited)

watch = pa.save_task(ctl7, {
    "name": "watch shopping",
    "trigger": {"type": "record", "tool": "shopping"},
    "recipe": {"kind": "brief"},
    "requires_approval": True,
})
pa.tick(ctl7, now=now)
before_fp = next(t for t in pa.list_tasks(ctl7)
                 if t["id"] == watch["id"]).get("fingerprints")
ctl7.handle("add eggs to my shopping list")
blocked = pa.tick(ctl7, now=now + datetime.timedelta(seconds=1))
waiting = next(t for t in pa.list_tasks(ctl7) if t["id"] == watch["id"])
check("an unapproved event is not consumed",
      any(a.get("id") == watch["id"]
          and a.get("status") == "awaiting_approval"
          for a in blocked["actions"])
      and waiting.get("fingerprints") == before_fp
      and waiting.get("last_run") is None,
      (blocked["actions"], waiting))
pa.approve_task(ctl7, watch["id"])
after_approval = pa.tick(ctl7, now=now + datetime.timedelta(seconds=2))
check("the kept event runs after approval",
      any(a.get("id") == watch["id"] and a.get("status") == "done"
          for a in after_approval["actions"]), after_approval["actions"])

# A record-trigger run at 08:59 must not swallow the 09:00 time trigger.
ctl8 = ToolCtl(user="protest8", data=tempfile.mkdtemp())
ctl8._settings_save({"rebar_proactive_mode": "act"})
ctl8.handle("add milk to my shopping list")
combo = pa.save_task(ctl8, {
    "name": "combo",
    "triggers": [
        {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
        {"type": "record", "tool": "shopping"}],
    "recipe": {"kind": "brief"},
})
base_time = datetime.datetime(2026, 12, 14, 8, 0,
                              tzinfo=datetime.timezone.utc)
pa.tick(ctl8, now=base_time)
ctl8.handle("add bread to my shopping list")
pa.tick(ctl8, now=base_time + datetime.timedelta(minutes=59))
nine = pa.tick(ctl8, now=base_time + datetime.timedelta(minutes=61))
check("an event run does not delay the time trigger",
      any(a.get("id") == combo["id"] for a in nine["actions"]),
      nine["actions"])

dup = pa.save_task(ctl8, {
    "name": "duplicate triggers",
    "triggers": [
        {"type": "time", "schedule": {"every": "day", "at": "10:00"}},
        {"type": "time", "schedule": {"every": "day", "at": "10:00"}}],
    "recipe": {"kind": "brief"},
})
check("identical triggers collapse to one", len(dup["triggers"]) == 1, dup)
prec = pa.save_task(ctl8, {
    "name": "precedence",
    "trigger": {"type": "time",
                "schedule": {"every": "day", "at": "10:00"}},
    "recipe": {"kind": "brief"}})
prec2 = pa.save_task(ctl8, {
    "id": prec["id"],
    "trigger": {"type": "time",
                "schedule": {"every": "day", "at": "11:00"}}})
check("a singular trigger update replaces the stored list",
      len(prec2["triggers"]) == 1
      and prec2["triggers"][0]["schedule"].get("at") == "11:00", prec2)
prec3 = pa.save_task(ctl8, {
    "id": prec["id"],
    "steps": [{"tool": "shopping", "action": "query"}]})
check("a steps update replaces the stored recipe",
      prec3["recipe"].get("kind") == "steps", prec3)
try:
    pa.save_task(ctl8, {
        "name": "too many triggers",
        "triggers": [{"type": "api"} for _ in range(pa.TRIGGERS_MAX + 1)],
        "recipe": {"kind": "brief"}})
    too_many = None
except ValueError as exc:
    too_many = exc
check("more triggers than the cap are refused", too_many is not None,
      too_many)
try:
    pa.save_task(ctl8, {
        "name": "empty schedule",
        "trigger": {"type": "time", "schedule": {}},
        "recipe": {"kind": "brief"}})
    empty_schedule = None
except ValueError as exc:
    empty_schedule = exc
check("an empty time schedule is refused, not silently never due",
      empty_schedule is not None, empty_schedule)
check("schedule validation catches an out-of-range weekday",
      bool(pl.validate_schedule({"every": "week", "weekday": 9})))
check("non-object conditions match nothing",
      pa._match_conditions({"a": 1}, "a") is False)
_old_tz = os.environ.get("REBAR_TZ")
os.environ["REBAR_TZ"] = "America/Montevideo"
try:
    local_date = pa._parse_local_dt("2026-12-15")
finally:
    if _old_tz is None:
        os.environ.pop("REBAR_TZ", None)
    else:
        os.environ["REBAR_TZ"] = _old_tz
check("a bare record date is local midnight, not UTC",
      local_date == datetime.datetime(2026, 12, 15, 3, 0,
                                      tzinfo=datetime.timezone.utc),
      local_date)

# The task cap bounds one workspace's store.
ctl_cap = ToolCtl(user="protest_cap", data=tempfile.mkdtemp())
_old_max = pa.TASKS_MAX
pa.TASKS_MAX = 1
try:
    pa.save_task(ctl_cap, {"name": "one", "trigger": {"type": "api"},
                           "recipe": {"kind": "brief"}})
    try:
        pa.save_task(ctl_cap, {"name": "two", "trigger": {"type": "api"},
                               "recipe": {"kind": "brief"}})
        cap_error = None
    except ValueError as exc:
        cap_error = exc
finally:
    pa.TASKS_MAX = _old_max
check("the per-workspace task cap is enforced", cap_error is not None,
      cap_error)

# Concurrent feedback writes all survive (store lock, not last-write-wins).
import threading  # noqa: E402
ctl18 = ToolCtl(user="protest18", data=tempfile.mkdtemp())


def _feedback_worker(worker_id):
    for step in range(10):
        pa.record_feedback(ctl18, "item-%d-%d" % (worker_id, step), "useful")


workers = [threading.Thread(target=_feedback_worker, args=(n,))
           for n in range(2)]
for thread in workers:
    thread.start()
for thread in workers:
    thread.join()
check("concurrent store writes lose nothing",
      len(pa._load_store(ctl18).get("feedback") or {}) == 20,
      len(pa._load_store(ctl18).get("feedback") or {}))

# A corrupt store is kept aside instead of being read as "no tasks" forever.
ctl9 = ToolCtl(user="protest9", data=tempfile.mkdtemp())
pa.save_task(ctl9, {"name": "keep me", "trigger": {"type": "api"},
                    "recipe": {"kind": "brief"}})
store_path = pa._store_path(ctl9)
with open(store_path) as fh:
    old_store = fh.read()
with open(store_path, "w") as fh:
    fh.write("{not json")
check("a corrupt store reads as empty", pa.list_tasks(ctl9) == [])
import glob  # noqa: E402
saved = glob.glob(store_path + ".corrupt-*")
check("a corrupt store is kept aside",
      len(saved) == 1 and open(saved[0]).read() == "{not json", saved)
check("no temporary store files are left behind",
      not [n for n in os.listdir(ctl9.data) if n.startswith(".tasks-")],
      os.listdir(ctl9.data))

# A task deleted while it runs must not be written back by the tick.
ctl10 = ToolCtl(user="protest10", data=tempfile.mkdtemp())
ctl10._settings_save({"rebar_proactive_mode": "act"})
doomed = pa.save_task(ctl10, {
    "name": "delete me",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "brief"},
})
_orig_recipe = pa._run_task_recipe


def _delete_during_run(c, task, when):
    pa.delete_task(c, task["id"])
    return {"status": "done"}


pa._run_task_recipe = _delete_during_run
try:
    pa.tick(ctl10, now=now)
finally:
    pa._run_task_recipe = _orig_recipe
check("a task deleted during its run is not resurrected",
      pa.list_tasks(ctl10) == [], pa.list_tasks(ctl10))

# One broken recipe must not stop the other tasks or lose their results.
ctl11 = ToolCtl(user="protest11", data=tempfile.mkdtemp())
ctl11._settings_save({"rebar_proactive_mode": "act"})
broken = pa.save_task(ctl11, {
    "name": "broken",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "brief"},
})
healthy = pa.save_task(ctl11, {
    "name": "healthy",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "brief"},
})


def _one_boom(c, task, when):
    if task["id"] == broken["id"]:
        raise RuntimeError("boom")
    return {"status": "done"}


pa._run_task_recipe = _one_boom
try:
    mixed = pa.tick(ctl11, now=now)
finally:
    pa._run_task_recipe = _orig_recipe
states = {t["id"]: t for t in pa.list_tasks(ctl11)}
check("one broken task does not abort the tick",
      any(a.get("id") == broken["id"] and a.get("status") == "failed"
          for a in mixed["actions"])
      and states[healthy["id"]].get("last_status") == "done",
      (mixed["actions"], states))

# An edit during a run wins over the result that was already in flight.
ctl12 = ToolCtl(user="protest12", data=tempfile.mkdtemp())
ctl12._settings_save({"rebar_proactive_mode": "act"})
edited_task = pa.save_task(ctl12, {
    "name": "edit me",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "brief"},
})


def _edit_during_run(c, task, when):
    pa.save_task(c, {"id": task["id"], "name": "renamed while running"})
    return {"status": "done"}


pa._run_task_recipe = _edit_during_run
try:
    pa.tick(ctl12, now=now)
finally:
    pa._run_task_recipe = _orig_recipe
fresh = next(t for t in pa.list_tasks(ctl12) if t["id"] == edited_task["id"])
check("an edit during a run is not overwritten by its result",
      fresh.get("name") == "renamed while running"
      and (fresh.get("history") or [{}])[-1].get("stale") is True,
      fresh)

# Run now refuses to double-run a task the tick is already running.
ctl13 = ToolCtl(user="protest13", data=tempfile.mkdtemp())
busy_task = pa.save_task(ctl13, {
    "name": "busy", "trigger": {"type": "api"},
    "recipe": {"kind": "brief"}})


def _claim_busy(store):
    task = pa._find_task(store, busy_task["id"])
    task["_running"] = {"token": "other",
                        "since": now.isoformat(timespec="seconds")}


pa._mutate_store(ctl13, _claim_busy)
busy = pa.run_task_now(ctl13, busy_task["id"], now=now)
check("run-now is refused while the task is running",
      busy is not None and busy.get("status") == "busy", busy)

# One unread notification per unresolved source, not one per tick.
ctl14 = ToolCtl(user="protest14", data=tempfile.mkdtemp())
first_note = pa.add_notification(ctl14, "task", "needs approval",
                                status="awaiting_approval",
                                source="task:t1")
second_note = pa.add_notification(ctl14, "task", "needs approval",
                                 status="awaiting_approval",
                                 source="task:t1")
check("repeated notifications for one source are deduped",
      first_note is not None and second_note is None
      and len(pa.notifications(ctl14)) == 1,
      pa.notifications(ctl14))

# Quiet hours hold notifications (except approval requests), not runs.
ctl15 = ToolCtl(user="protest15", data=tempfile.mkdtemp())
real_now = datetime.datetime.now(datetime.timezone.utc)
window_start = (real_now - datetime.timedelta(minutes=5)).strftime("%H:%M")
window_end = (real_now + datetime.timedelta(minutes=5)).strftime("%H:%M")
ctl15._settings_save({"rebar_proactive_mode": "act",
                      pa.QUIET_HOURS_KEY: {
                          "enabled": True, "start": window_start,
                          "end": window_end, "timezone": "UTC"}})
check("quiet hours are active around now",
      pa.in_quiet_hours(ctl15, real_now))
check("quiet-hours validation normalises the window",
      pa.validate_quiet_hours({"enabled": True, "start": "22:00",
                               "end": "07:00", "timezone": "UTC"})
      == {"enabled": True, "start": "22:00", "end": "07:00",
          "timezone": "UTC"})
held = pa.add_notification(ctl15, "task", "held during quiet hours",
                           source="quiet:1")
visible_now = [n["id"] for n in pa.notifications(ctl15, now=real_now)]
visible_after = [n["id"] for n in pa.notifications(
    ctl15, now=real_now + datetime.timedelta(minutes=10))]
check("a quiet-hours notification is held and then delivered",
      held is not None and held["id"] not in visible_now
      and held["id"] in visible_after, (held, visible_now, visible_after))
urgent = pa.add_notification(ctl15, "task", "approval needed",
                             status="awaiting_approval", source="quiet:2")
check("an approval request bypasses quiet hours",
      urgent is not None and urgent.get("quiet_until") is None
      and urgent["id"] in [n["id"]
                           for n in pa.notifications(ctl15, now=real_now)],
      urgent)
quiet_task = pa.save_task(ctl15, {
    "name": "quiet", "trigger": {"type": "time",
                                 "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "brief"}})
quiet_tick = pa.tick(ctl15, now=now)
check("quiet hours do not stop a due run",
      any(a.get("id") == quiet_task["id"] and a.get("status") == "done"
          for a in quiet_tick["actions"]), quiet_tick["actions"])

# The daily budget bounds automatic runs but not explicit run-now.
ctl16 = ToolCtl(user="protest16", data=tempfile.mkdtemp())
ctl16._settings_save({"rebar_proactive_mode": "act",
                      "rebar_proactive_daily_budget": 1})
budget_a = pa.save_task(ctl16, {
    "name": "budget a", "trigger": {"type": "time",
                                   "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "brief"}})
budget_b = pa.save_task(ctl16, {
    "name": "budget b", "trigger": {"type": "time",
                                   "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "brief"}})
budget_tick = pa.tick(ctl16, now=now)
statuses = {a.get("id"): a.get("status") for a in budget_tick["actions"]}
check("the daily budget stops the second automatic run",
      statuses.get(budget_a["id"]) == "done"
      and statuses.get(budget_b["id"]) == "budget",
      budget_tick["actions"])
explicit = pa.run_task_now(ctl16, budget_b["id"], now=now)
check("run-now is still explicit outside the budget",
      explicit is not None and explicit.get("status") == "done", explicit)

# The proactive stores are per workspace, never shared between users.
shared_root = tempfile.mkdtemp()
alice = ToolCtl(user="alice", data=shared_root)
bob = ToolCtl(user="bob", data=shared_root)
pa.save_task(alice, {"name": "alice only", "trigger": {"type": "api"},
                     "recipe": {"kind": "brief"}})
check("proactive tasks are isolated per user",
      len(pa.list_tasks(alice)) == 1 and pa.list_tasks(bob) == [],
      (pa.list_tasks(alice), pa.list_tasks(bob)))

# DST overlap: an hourly task at 01:30 fires the first 01:30 only.
ctl17 = ToolCtl(user="protest17", data=tempfile.mkdtemp())
ctl17._settings_save({"rebar_proactive_mode": "act"})
dst_task = pa.save_task(ctl17, {
    "name": "dst", "trigger": {"type": "time", "schedule": {
        "every": "day", "at": "01:30", "timezone": "America/New_York"}},
    "recipe": {"kind": "brief"}})


def _set_last(store):
    pa._find_task(store, dst_task["id"])["last_run"] = \
        "2026-11-01T05:30:00+00:00"


pa._mutate_store(ctl17, _set_last)
overlap_tick = pa.tick(ctl17, now=datetime.datetime(
    2026, 11, 1, 6, 30, tzinfo=datetime.timezone.utc))
next_day_tick = pa.tick(ctl17, now=datetime.datetime(
    2026, 11, 2, 6, 30, tzinfo=datetime.timezone.utc))
check("a DST overlap does not make the task run twice",
      not any(a.get("id") == dst_task["id"]
              for a in overlap_tick["actions"])
      and any(a.get("id") == dst_task["id"] and a.get("status") == "done"
              for a in next_day_tick["actions"]),
      (overlap_tick["actions"], next_day_tick["actions"]))

# A cancelled task keeps its row and history but stops being ticked.
ctl19 = ToolCtl(user="protest19", data=tempfile.mkdtemp())
ctl19._settings_save({"rebar_proactive_mode": "act"})
cancelled = pa.save_task(ctl19, {
    "name": "cancel me", "trigger": {"type": "time",
                                     "schedule": {"every": "day",
                                                  "at": "09:00"}},
    "recipe": {"kind": "brief"}})
cancelled_view = pa.cancel_task(ctl19, cancelled["id"])
cancel_tick = pa.tick(ctl19, now=now)
check("a cancelled task is paused, not deleted",
      cancelled_view is not None and cancelled_view.get("state") == "paused"
      and len(pa.list_tasks(ctl19)) == 1
      and not any(a.get("id") == cancelled["id"]
                  for a in cancel_tick["actions"]),
      (cancelled_view, cancel_tick["actions"]))

# A schedule whose pipeline file disappeared is retired, not retried forever.
ctl20 = ToolCtl(user="protest20", data=tempfile.mkdtemp())
ctl20._settings_save({"rebar_proactive_mode": "act"})
pa._save_state(ctl20, {"gone": {"state": "scheduled", "pipeline": "nope",
                                "last_run": None}})
stale_tick = pa.tick(ctl20, now=now)
stale_state = pa._load_state(ctl20).get("gone") or {}
check("a schedule with no pipeline becomes stale",
      stale_state.get("state") == "stale"
      and any(a.get("action") == "stale" for a in stale_tick["actions"])
      and any("pipeline" in (n.get("title") or "").lower()
              for n in pa.notifications(ctl20)),
      (stale_state, stale_tick["actions"], pa.notifications(ctl20)))

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
