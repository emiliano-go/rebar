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
ctl4.handle("add meeting with Ana on 2026-12-15 at 10:00")
grouped = pa.brief(ctl4, now=now)
group_items = [i for i in grouped["sections"]["needs_attention"]
               if i.get("title") == "meeting with Ana"]
check("brief groups identical dated records",
      len(group_items) == 1 and "records" in group_items[0]["detail"],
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

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
