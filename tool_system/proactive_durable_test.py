#!/usr/bin/env python3
"""Proactive tick on top of the durable job plane.

The engine's own gates live in proactive_jobs_test.py and the real
multi-process kills in proactive_durable_e2e_test.py. These gates prove the
wiring between them: an approval is a durable object, a lease left by a dead
worker is recovered instead of blocking for an hour, two ticks cannot both run
one due task, and a job's notification arrives through the outbox.

Hermetic like proactive_test.py (REBAR_TZ pinned, temp data dir per ctl).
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


import proactive as pa  # noqa: E402
import proactive_jobs as pj  # noqa: E402
import pipeline as pl  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

NOW = datetime.datetime(2026, 12, 14, 10, 0, tzinfo=datetime.timezone.utc)
LATER = NOW + datetime.timedelta(days=1)


def new_ctl(name):
    c = ToolCtl(user=name, data=tempfile.mkdtemp())
    c._settings_save({"rebar_proactive_mode": "act"})
    return c


# --- approval is a durable object, not a boolean -------------------------
ctl = new_ctl("durable_approval")
task = pa.save_task(ctl, {
    "name": "Add tea",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "query", "tool": "shopping", "action": "create",
               "args": {"item": "tea"}}})
first = pa.tick(ctl, now=NOW)
engine = pa._jobs(ctl)
approvals = engine.pending_approvals("task:%s" % task["id"])
jobs = engine.list_jobs(subject="task:%s" % task["id"])
check("an unapproved tick leaves a durable approval and a gated job",
      any(a.get("status") == "awaiting_approval" for a in first["actions"])
      and len(approvals) == 1 and approvals[0]["status"] == "pending"
      and len(jobs) == 1 and jobs[0]["state"] == pj.AWAITING_APPROVAL,
      (first["actions"], approvals, jobs))
pa.approve_task(ctl, task["id"])
check("approving the task decides the durable approval",
      engine.pending_approvals("task:%s" % task["id"]) == []
      and engine.list_jobs(subject="task:%s" % task["id"])[0]["state"]
      == pj.PENDING,
      engine.list_jobs(subject="task:%s" % task["id"]))
second = pa.tick(ctl, now=LATER)
check("the approved job runs and writes once",
      any(a.get("id") == task["id"] and a.get("status") == "done"
          for a in second["actions"])
      and len(ctl._read("shopping")) == 1, second["actions"])
third = pa.tick(ctl, now=LATER + datetime.timedelta(seconds=1))
check("the same slot does not run twice",
      not any(a.get("id") == task["id"] for a in third["actions"]),
      third["actions"])

# --- a lease left by a dead worker is recovered --------------------------
ctl2 = new_ctl("durable_stuck")
stuck = pa.save_task(ctl2, {
    "name": "Stuck task",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "brief"}})
engine2 = pa._jobs(ctl2)
task_row = pa.list_tasks(ctl2)[0]
pa._seed_trigger_last(task_row)
_before = dict(task_row.get("fingerprints") or {})
_due, _event, _update, _idxs = pa._task_trigger_due(ctl2, task_row, NOW)
_key = pa._task_job_key(task_row, _idxs, _update)
_payload = {"task_id": stuck["id"], "mode": "act",
            "task_version": task_row["version"], "due_indexes": _idxs,
            "before_fps": _before, "name": task_row["name"],
            "slot": pa._task_slot(task_row, _idxs, _update)}
dead_job = engine2.enqueue("task", _key, _payload,
                           subject="task:%s" % stuck["id"],
                           entity_version=task_row["version"],
                           now=NOW)["job"]
dead_claim = engine2.claim("dead-worker", 1, job_id=dead_job["id"],
                           lease_seconds=0.01, now=NOW)[0]


def _mark_dead(store):
    row = pa._find_task(store, stuck["id"])
    row["_running"] = {"token": dead_claim["lease_token"],
                       "since": NOW.isoformat(timespec="seconds"),
                       "job_id": dead_claim["id"],
                       "fence": dead_claim["fence"]}


pa._mutate_store(ctl2, _mark_dead)
time.sleep(0.03)
recovered_tick = pa.tick(ctl2, now=NOW + datetime.timedelta(seconds=1))
recovered_job = engine2.get_job(dead_job["id"])
check("an expired lease is reclaimed instead of blocking for an hour",
      any(a.get("id") == stuck["id"] and a.get("status") == "done"
          for a in recovered_tick["actions"])
      and recovered_job["state"] == pj.SUCCEEDED
      and recovered_job["fence"] > dead_claim["fence"],
      (recovered_tick["actions"], recovered_job and recovered_job["state"]))
check("the recovered run cleared the stale running marker",
      not (next(t for t in pa.list_tasks(ctl2)
                if t["id"] == stuck["id"]).get("_running")))

# --- two ticks cannot both run one due task -------------------------------
ctl3 = new_ctl("durable_race")
raced = pa.save_task(ctl3, {
    "name": "Race task",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "brief"}})
runs = []
runs_lock = threading.Lock()
_orig_recipe = pa._run_task_recipe


def _counting(c, t, when):
    with runs_lock:
        runs.append(t["id"])
    time.sleep(0.05)
    return _orig_recipe(c, t, when)


pa._run_task_recipe = _counting
try:
    threads = [threading.Thread(target=pa._tick_tasks,
                                args=(ctl3, NOW, "act"))
               for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
finally:
    pa._run_task_recipe = _orig_recipe
check("concurrent ticks execute a due task exactly once",
      runs.count(raced["id"]) == 1, runs)

# --- the durable path does not serialise on the old tick flock -----------
ctl7 = new_ctl("durable_no_flock")
pa.save_task(ctl7, {
    "name": "No flock",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "brief"}})
_orig_tick_lock = pa._tick_lock


def _forbidden_tick_lock(_ctl):
    raise AssertionError("the whole-tick flock was taken in durable mode")


pa._tick_lock = _forbidden_tick_lock
try:
    no_flock = pa.tick(ctl7, now=NOW)
finally:
    pa._tick_lock = _orig_tick_lock
check("a durable tick does not take the single-host tick flock",
      any(a.get("id") == "t1" and a.get("status") == "done"
          for a in no_flock["actions"]), no_flock["actions"])

# --- failure notification travels through the outbox ---------------------
ctl4 = new_ctl("durable_outbox")
broken = pa.save_task(ctl4, {
    "name": "Broken task",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "ask",
               "text": "this is a nonsensical unsupported request",
               "requires_approval": False}})
pa.tick(ctl4, now=NOW)
engine4 = pa._jobs(ctl4)
notes = [n for n in pa.notifications(ctl4) if "Broken task" in (n.get("title") or "")]
check("a failed run's notification is delivered from the outbox",
      len(notes) == 1
      and engine4.stats()["counters"].get("outbox_delivered", 0) >= 1
      and engine4.stats()["outbox"].get(pj.OUTBOX_DELIVERED, 0) >= 1,
      (notes, engine4.stats()))
pa.tick(ctl4, now=NOW + datetime.timedelta(seconds=1))
check("the outbox does not deliver the same notification twice",
      len([n for n in pa.notifications(ctl4)
           if "Broken task" in (n.get("title") or "")]) == 1,
      pa.notifications(ctl4))

# --- deleting a task cancels its queued job and approval -----------------
ctl5 = new_ctl("durable_delete")
doomed = pa.save_task(ctl5, {
    "name": "Delete me",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "query", "tool": "shopping", "action": "create",
               "args": {"item": "bread"}}})
pa.tick(ctl5, now=NOW)
engine5 = pa._jobs(ctl5)
check("the doomed task is gated before deletion",
      engine5.list_jobs(subject="task:%s" % doomed["id"])[0]["state"]
      == pj.AWAITING_APPROVAL)
pa.delete_task(ctl5, doomed["id"])
rows = engine5.list_jobs(subject="task:%s" % doomed["id"])
check("deletion cancels the queued job and its approval",
      all(r["state"] == pj.CANCELLED for r in rows)
      and engine5.pending_approvals("task:%s" % doomed["id"]) == [],
      (rows, engine5.pending_approvals("task:%s" % doomed["id"])))
pa.tick(ctl5, now=LATER)
check("a deleted task cannot run later",
      ctl5._read("shopping") == [])

# --- a scheduled pipeline is one durable job per due slot ----------------
ctl6 = new_ctl("durable_pipeline")
pl.save_pipeline(ctl6, {
    "name": "durable_pipe", "version": 1,
    "steps": [{"id": "s1", "tool": "shopping", "action": "query",
               "args": {}, "depends_on": []}],
    "schedule": {"every": "day", "at": "09:00"}})
pa._save_state(ctl6, {"p1": {"state": "scheduled",
                            "pipeline": "durable_pipe",
                            "schedule": {"every": "day", "at": "09:00"},
                            "last_run": None}})
pipe_tick = pa.tick(ctl6, now=NOW)
engine6 = pa._jobs(ctl6)
pipe_jobs = engine6.list_jobs(subject="pipeline:durable_pipe")
check("a due scheduled pipeline runs as one durable job",
      any(a.get("id") == "p1" and a.get("status") == "done"
          for a in pipe_tick["actions"])
      and len(pipe_jobs) == 1 and pipe_jobs[0]["state"] == pj.SUCCEEDED,
      (pipe_tick["actions"], pipe_jobs))
pa.tick(ctl6, now=NOW + datetime.timedelta(seconds=5))
check("the same pipeline slot does not enqueue a second job",
      len(engine6.list_jobs(subject="pipeline:durable_pipe")) == 1,
      engine6.list_jobs(subject="pipeline:durable_pipe"))

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
