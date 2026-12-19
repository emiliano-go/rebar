#!/usr/bin/env python3
"""Proactive stress gates: recovery, approvals, duplicates, outbox, quiet.

Complements proactive_test.py / proactive_durable_test.py with the failure
windows those suites do not pin:

  * a task paused while its run waited for approval still runs after resume;
  * a crash between the fingerprint save and the outcome does not consume the
    event (and does not leak a pending job);
  * reopening a cancelled job makes it claimable again;
  * at-least-once outbox delivery projects one notification;
  * two Run-now clicks run the recipe once;
  * a pipeline edited after its slot ran is not skipped as "already ran";
  * a null-weekday / DST schedule resolves, and quiet hours cross midnight.
"""
import datetime
import os
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ["REBAR_TZ"] = "UTC"

fails = 0


def check(name, cond, extra=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)[:300]))
    if not cond:
        fails += 1


import pipeline as pl  # noqa: E402
import proactive as pa  # noqa: E402
import proactive_jobs as pj  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

NOW = datetime.datetime(2026, 12, 14, 10, 0, tzinfo=datetime.timezone.utc)
UTC = datetime.timezone.utc


def new_ctl(name):
    c = ToolCtl(user=name, data=tempfile.mkdtemp())
    c._settings_save({"rebar_proactive_mode": "act"})
    return c


def task_row(c, task_id):
    return next((t for t in pa.list_tasks(c) if t.get("id") == task_id), {})


# --- a paused approval run is not lost ------------------------------------
ctl = new_ctl("stress_resume")
tea = pa.save_task(ctl, {
    "name": "Add tea",
    "trigger": {"type": "time",
                "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "query", "tool": "shopping", "action": "create",
               "args": {"item": "tea"}}})
first = pa.tick(ctl, now=NOW)
check("the write task waits for approval",
      any(a.get("id") == tea["id"] and a.get("status") == "awaiting_approval"
          for a in first["actions"]), first["actions"])
pa.cancel_task(ctl, tea["id"])
pa.set_task_enabled(ctl, tea["id"], True)
pa.approve_task(ctl, tea["id"])
second = pa.tick(ctl, now=NOW + datetime.timedelta(seconds=1))
check("resuming and approving runs the cancelled slot",
      any(a.get("id") == tea["id"] and a.get("status") == "done"
          for a in second["actions"])
      and len(ctl._read("shopping")) == 1,
      (second["actions"], ctl._read("shopping")))
third = pa.tick(ctl, now=NOW + datetime.timedelta(seconds=2))
check("the resumed slot does not run twice",
      not any(a.get("id") == tea["id"] for a in third["actions"])
      and len(ctl._read("shopping")) == 1, third["actions"])

# --- a crash between fingerprint save and outcome -------------------------
ctl = new_ctl("stress_crash")
watch = pa.save_task(ctl, {
    "name": "Watch shopping",
    "trigger": {"type": "record", "tool": "shopping"},
    "recipe": {"kind": "brief"}})
pa.tick(ctl, now=NOW)                       # baseline the event trigger
ctl.handle("add milk to my shopping list")
_orig_recipe = pa._run_task_recipe


def _crash(_ctl, _task, _now):
    raise SystemExit("simulated kill")


pa._run_task_recipe = _crash
try:
    pa.tick(ctl, now=NOW + datetime.timedelta(seconds=1))
except SystemExit:
    pass
finally:
    pa._run_task_recipe = _orig_recipe
check("the crash left the advanced fingerprint and a running marker",
      task_row(ctl, watch["id"]).get("fingerprints")
      and task_row(ctl, watch["id"]).get("_running"))
recovered = pa.tick(ctl, now=NOW + datetime.timedelta(minutes=30))
check("the event is retried after the crash",
      any(a.get("id") == watch["id"] and a.get("status") == "done"
          for a in recovered["actions"]), recovered["actions"])
check("the recovered run cleared its marker",
      not task_row(ctl, watch["id"]).get("_running"))
engine = pa._jobs(ctl)
job_rows = engine.list_jobs(subject="task:%s" % watch["id"])
check("the pending job is reused, not leaked",
      len(job_rows) == 1 and job_rows[0]["state"] == pj.SUCCEEDED,
      [(j["id"], j["state"]) for j in job_rows])
settled = pa.tick(ctl, now=NOW + datetime.timedelta(minutes=31))
check("the recovered event does not fire again",
      not any(a.get("id") == watch["id"] for a in settled["actions"]),
      settled["actions"])

# --- reopen makes a running-cancel claimable again ------------------------
db = os.path.join(tempfile.mkdtemp(), "jobs.db")
store = pj.DurableJobStore(db, tenant="stress", jitter=0)
queued = store.enqueue("task", "task:reopen:1", {"n": 1}, now=NOW)["job"]
claimed = store.claim("w1", 1, now=NOW)[0]
store.cancel(job_id=claimed["id"], include_running=True, now=NOW)
cancelled = store.fail(claimed["id"], claimed["lease_token"],
                       claimed["fence"], "cancelled while running", now=NOW)
check("a cancelled running job is terminal",
      cancelled["ok"] and cancelled["state"] == pj.CANCELLED, cancelled)
reopened = store.reopen(claimed["id"], now=NOW)
check("reopen clears the cancel mark",
      reopened["state"] == pj.PENDING
      and reopened["cancel_requested"] == 0, reopened)
check("a reopened job can be claimed again",
      len(store.claim("w2", 1, now=NOW)) == 1)

# --- a reopened job is not mistaken for a replayed attempt ---------------
ctl = new_ctl("stress_marker")
marked = pa.save_task(ctl, {
    "name": "Marked", "trigger": {"type": "api"},
    "recipe": {"kind": "brief"}})
engine = pa._jobs(ctl)
job = engine.enqueue("task", "task:marker:1", {"task_id": marked["id"]},
                     subject="task:%s" % marked["id"], now=NOW)["job"]
claim1 = engine.claim("w1", 1, job_id=job["id"], now=NOW)[0]
payload = {"task_id": marked["id"], "mode": "act",
           "task_version": marked["version"], "due_indexes": [],
           "before_fps": {}}
engine.fail(claim1["id"], claim1["lease_token"], claim1["fence"], "boom",
            retryable=True, now=NOW)
pa._apply_task_outcome(ctl, engine, claim1, payload,
                       {"status": "failed", "result": {"status": "failed"}},
                       NOW)
engine.cancel(job_id=job["id"], now=NOW)
engine.reopen(job["id"], now=NOW)
claim2 = engine.claim("w2", 1, job_id=job["id"], now=NOW)[0]
pa._apply_task_outcome(ctl, engine, claim2, payload,
                       {"status": "done", "result": {"status": "done"}}, NOW)
check("a reopened job's result is applied, not read as a replay",
      task_row(ctl, marked["id"]).get("last_status") == "done"
      and task_row(ctl, marked["id"]).get("consecutive_failures") == 0,
      task_row(ctl, marked["id"]))

# --- at-least-once outbox projects one notification -----------------------
ctl = new_ctl("stress_outbox")
engine = pa._jobs(ctl)
engine.emit("notification", "event:1",
            {"kind": "notification", "title": "hello",
             "detail": "one", "source": "task:x"}, now=NOW)
row = engine.claim_outbox("w1", 1, lease_seconds=0.01, now=NOW)[0]
with pa._store_lock(ctl):
    store_json = pa._load_store(ctl)
    pa._append_notification(ctl, store_json, "task", "hello", "one",
                            status="waiting", source="task:x",
                            outbox_key=row["dedupe_key"], now=NOW)
    pa._save_store(ctl, store_json)
engine.recover_outbox(now=NOW + datetime.timedelta(seconds=1))
pa._deliver_outbox(ctl, engine,
                   now=NOW + datetime.timedelta(seconds=1))
notes = [n for n in pa.notifications(ctl, include_read=True,
                                     include_quiet=True)
         if n.get("outbox") == "event:1"]
check("a redelivered outbox event does not duplicate the notification",
      len(notes) == 1, notes)
check("the outbox row is delivered after the retry",
      engine.outbox_rows(pj.OUTBOX_DELIVERED)
      and not engine.outbox_rows(pj.OUTBOX_PENDING),
      engine.stats()["outbox"])

# --- two Run-now clicks run the recipe once -------------------------------
ctl = new_ctl("stress_runnow")
manual = pa.save_task(ctl, {
    "name": "Manual", "trigger": {"type": "api"},
    "recipe": {"kind": "brief"}})
runs = []
runs_lock = threading.Lock()


def _slow(_ctl, _task, _now):
    with runs_lock:
        runs.append(1)
    time.sleep(0.2)
    return {"status": "done"}


pa._run_task_recipe = _slow
try:
    outcomes = []
    threads = [threading.Thread(
        target=lambda: outcomes.append(
            pa.run_task_now(ctl, manual["id"], now=NOW)))
        for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
finally:
    pa._run_task_recipe = _orig_recipe
check("concurrent Run-now executes once",
      len(runs) == 1 and any(o and o.get("status") == "busy"
                            for o in outcomes),
      (runs, outcomes))

# --- an edited pipeline is not skipped as already ran --------------------
ctl = new_ctl("stress_ledger")
schedule = {"every": "day", "at": "09:00", "timezone": "UTC"}
pl.save_pipeline(ctl, {
    "name": "editpipe", "version": 1,
    "steps": [{"id": "s1", "tool": "shopping", "action": "create",
               "args": {"item": "x"}, "depends_on": []}],
    "schedule": schedule})
pa._save_state(ctl, {"p1": {"state": "scheduled", "pipeline": "editpipe",
                           "schedule": schedule, "last_run": None}})
ran = pa.tick(ctl, now=NOW)
check("the scheduled pipeline ran once",
      any(a.get("id") == "p1" and a.get("status") == "done"
          for a in ran["actions"]) and len(ctl._read("shopping")) == 1,
      ran["actions"])
# A crash before the state save leaves the old slot; the edit then arrives.
state = pa._load_state(ctl)
state["p1"]["last_run"] = None
pa._save_state(ctl, state)
edited = pl.load_pipeline(ctl, "editpipe")
edited["version"] = 2
edited["steps"][0]["args"] = {"item": "y"}
pl.save_pipeline(ctl, edited)
after_edit = pa.tick(ctl, now=NOW + datetime.timedelta(seconds=5))
check("a new pipeline version runs instead of resuming the old slot",
      any(a.get("id") == "p1" and a.get("status") == "done"
          for a in after_edit["actions"])
      and len(ctl._read("shopping")) == 2,
      (after_edit["actions"], ctl._read("shopping")))
check("the edited slot does not run twice",
      not any(a.get("id") == "p1"
              for a in pa.tick(ctl, now=NOW + datetime.timedelta(seconds=10))["actions"]))

# --- quiet hours across midnight and a DST change ------------------------
ctl = new_ctl("stress_quiet")
ctl._settings_save({"rebar_proactive_mode": "act", pa.QUIET_HOURS_KEY: {
    "enabled": True, "start": "22:00", "end": "07:00",
    "timezone": "America/New_York"}})
night = datetime.datetime(2026, 12, 14, 3, 0, tzinfo=UTC)  # 22:00 EST
morning = datetime.datetime(2026, 12, 14, 13, 0, tzinfo=UTC)  # 08:00 EST
check("an overnight quiet window wraps midnight",
      pa.in_quiet_hours(ctl, night) and not pa.in_quiet_hours(ctl, morning))
check("the quiet window's end is the next local 07:00",
      pa.quiet_window_end(ctl, night)
      == datetime.datetime(2026, 12, 14, 12, 0, tzinfo=UTC),
      pa.quiet_window_end(ctl, night))
spring = datetime.datetime(2027, 3, 14, 6, 0, tzinfo=UTC)  # 01:00 EST
check("the quiet window's end follows the DST jump",
      pa.quiet_window_end(ctl, spring)
      == datetime.datetime(2027, 3, 14, 11, 0, tzinfo=UTC),
      pa.quiet_window_end(ctl, spring))

# --- malformed task payloads are refused, not crashed --------------------
ctl = new_ctl("stress_malformed")


def refused(payload):
    try:
        pa.save_task(ctl, payload)
        return False
    except ValueError:
        return True
    except Exception:  # noqa: BLE001 - any other error is a crash
        return False


check("a non-list triggers value is refused or defaulted safely",
      refused({"name": "bad", "triggers": 5}))
check("non-object trigger conditions are refused",
      refused({"name": "bad", "trigger": {
          "type": "record", "tool": "shopping", "conditions": ["x"]}}))
check("an ask recipe without text is refused",
      refused({"name": "bad", "trigger": {"type": "api"},
               "recipe": {"kind": "ask"}}))
check("a malformed cron schedule is refused",
      refused({"name": "bad", "trigger": {
          "type": "time", "schedule": {"cron": "not a cron"}}}))
check("a query recipe with non-object args is refused",
      refused({"name": "bad", "trigger": {"type": "api"},
               "recipe": {"kind": "query", "tool": "shopping", "args": 5}}))
check("no malformed task was saved", pa.list_tasks(ctl) == [],
      pa.list_tasks(ctl))


def feedback_refused(**kwargs):
    try:
        pa.record_feedback(ctl, "item", **kwargs)
        return False
    except ValueError:
        return True
    except Exception:  # noqa: BLE001 - any other error is a crash
        return False


check("feedback refuses a non-string category",
      feedback_refused(signal="dismiss", category=["x"]))
check("feedback refuses an unparseable snooze time",
      feedback_refused(signal="snooze", until="tomorrow-ish"))
check("a valid snooze is still accepted",
      pa.record_feedback(ctl, "item", "snooze",
                         until="2026-12-20T10:00:00+00:00").get("signal")
      == "snooze")

# --- several due triggers are one run, and each advances ----------------
ctl = new_ctl("stress_multi_due")
weekly = pa.save_task(ctl, {
    "name": "weekly default",
    "trigger": {"type": "time", "schedule": {
        "every": "week", "weekday": None, "at": "09:00"}},
    "recipe": {"kind": "brief"}})
weekly_view = pa.task_view(ctl, weekly, now=NOW)
check("a null weekday still shows a next run instead of never",
      weekly_view["next_run"] is not None, weekly_view)
multi = pa.save_task(ctl, {
    "name": "two clocks",
    "triggers": [
        {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
        {"type": "time", "schedule": {"every": "day", "at": "09:01"}}],
    "recipe": {"kind": "brief"}})
once = pa.tick(ctl, now=NOW)
check("two due triggers run the task once",
      len([a for a in once["actions"] if a.get("id") == multi["id"]]) == 1,
      once["actions"])
stamps = task_row(ctl, multi["id"]).get("trigger_last_run") or {}
check("both due triggers advanced",
      isinstance(stamps, dict) and "0" in stamps and "1" in stamps, stamps)
check("neither trigger is due again the same morning",
      not any(a.get("id") == multi["id"]
              for a in pa.tick(ctl, now=NOW + datetime.timedelta(minutes=5))["actions"]))

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
