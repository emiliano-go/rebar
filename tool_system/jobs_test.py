"""Jobs model battery - standing orders.

Covers: chat create behind the confirm gate, schedule parsing (daily /
weekdays / interval / once), due logic, budget enforcement, docs diff
digests, one-shot reminders, listing, cancellation, routing safety
("schedule a meeting" is the meetings tool, not a job), and per-user
isolation. All on an isolated tmp data root; the tick is driven with
injected datetimes - no sleeps."""
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["REBAR_TOTEM"] = "0"
import rebartools.tool_ctl as tool_ctl  # noqa: E402
from core_py import sqlite_store  # noqa: E402

ROOT = tempfile.mkdtemp(prefix="rebar_jobs_")
FAILS = []


def ctl():
    return tool_ctl.ToolCtl(user="default", data=ROOT)


def check(name, cond, extra=""):
    print("%s %s %s" % ("ok  " if cond else "FAIL", name, extra))
    if not cond:
        FAILS.append(name)


def mkctl_with_meetings():
    # Through the normal CRUD path, not a raw SQLite seed: the digest must
    # see what a real turn stored.
    c = ctl()
    rec = c.do_create("meetings", {"title": "standup", "who": "Leo",
                                  "date": "monday", "time": "09:00"})
    assert rec, "meeting create failed"
    return c


# 1. create a morning digest behind the confirm gate
c = mkctl_with_meetings()
r = c.handle("schedule a daily digest at 8am")
check("pend on create", r.get("status") == "pending_confirm", r.get("note", "")[:60])
r = c.handle("confirm")
check("confirm creates job", r.get("status") == "done"
      and r.get("tool") == "jobs", json.dumps(r)[:120])
job = r.get("record") or {}
check("job fields", job.get("id") == "j1"
      and job.get("kind") == "morning"
      and job["schedule"].get("hh") == 8, json.dumps(job)[:120])
jobs = c._jobs_get()
check("standing job persisted in the jobs archive",
      len(jobs) == 1 and jobs[0]["id"] == "j1")

# 2. due logic: not due before the hour, due after, not re-due same day
mon = datetime(2026, 12, 7)            # a Monday
runs = c.run_due_jobs(now=mon.replace(hour=7, minute=59))
check("not due at 07:59", runs["runs"] == [], json.dumps(runs))
runs = c.run_due_jobs(now=mon.replace(hour=8, minute=1))
check("due at 08:01", len(runs["runs"]) == 1
      and runs["runs"][0]["status"] == "done", json.dumps(runs))
dg = os.path.join(ROOT, "users", "default", "digests", "j1")
check("digest file written", os.path.isdir(dg)
      and len(os.listdir(dg)) == 1)
txt = open(os.path.join(dg, os.listdir(dg)[0])).read()
check("digest renders meetings record", "standup" in txt, txt[:120])
# the run journal stays JSONL by design: it is an append-only log, not an
# archive the engine reads back through the record store
jr = os.path.join(ROOT, "users", "default", "jobs_journal.jsonl")
check("journal line", sum(1 for _ in open(jr)) == 1)
runs = c.run_due_jobs(now=mon.replace(hour=8, minute=30))
check("not re-due same day", runs["runs"] == [])
runs = c.run_due_jobs(now=mon.replace(hour=8, minute=1) + timedelta(days=1))
check("due next day", len(runs["runs"]) == 1)

# 3. budget: cap the job at 1/day; the first same-day run succeeds, a
#    forced re-trigger the same day hits the cap
c2 = ctl()
jobs = c2._jobs_get()
jobs[0]["budget"] = 1
c2._jobs_save()
day3 = mon.replace(hour=8, minute=1) + timedelta(days=2)
runs = ctl().run_due_jobs(now=day3)
check("first run of the day passes budget",
      runs["runs"] and runs["runs"][0]["status"] == "done", json.dumps(runs))
c2 = ctl()
jobs = c2._jobs_get()
jobs[0]["last_run_ts"] = 0          # simulate a same-day repeat trigger
c2._jobs_save()
runs = ctl().run_due_jobs(now=day3 + timedelta(minutes=30))
check("budget exhausted", runs["runs"]
      and runs["runs"][0]["status"] == "budget_exhausted", json.dumps(runs))

# 4. docs digest: what changed in a folder since the last run
docs = os.path.join(ROOT, "policy_docs")
os.makedirs(docs, exist_ok=True)
open(os.path.join(docs, "a.md"), "w").write("alpha")
open(os.path.join(docs, "b.md"), "w").write("beta")
c3 = ctl()
r = c3.handle("schedule a daily digest of %s at 9am" % docs)
r = c3.handle("confirm")
check("docs job created", r.get("status") == "done"
      and r["record"]["kind"] == "docs", json.dumps(r)[:120])
runs = c3.run_due_jobs(now=mon.replace(hour=9, minute=1))
dj = [r for r in runs["runs"] if r["job"] == "j2"]
check("docs first run lists new", len(dj) == 1 and dj[0]["status"] == "done")
txt = open(dj[0]["file"]).read()
check("digest lists a.md b.md", "a.md" in txt and "b.md" in txt, txt[:150])
open(os.path.join(docs, "c.md"), "w").write("gamma")
runs = c3.run_due_jobs(now=mon.replace(hour=9, minute=1) + timedelta(days=1))
dj = [r for r in runs["runs"] if r["job"] == "j2"]
txt = open(dj[0]["file"]).read()
check("second run lists only c.md", "c.md" in txt and "+ new: " in txt
      and txt.count("+ new:") == 1, txt[:200])

# 5. one-shot reminder: fires once, then disables itself
c4 = ctl()
r = c4.handle("remind me to take the trash out at 6pm")
r = c4.handle("confirm")
check("reminder job", r.get("status") == "done"
      and r["record"]["kind"] == "remind", json.dumps(r)[:120])
ts = r["record"]["schedule"]["ts"]
runs = c4.run_due_jobs(now=datetime.now())
rj = [x for x in runs["runs"] if x["job"] == r["record"]["id"]]
check("reminder not yet due", rj == [])
runs = c4.run_due_jobs(now=datetime.fromtimestamp(ts) + timedelta(minutes=1))
rj = [x for x in runs["runs"] if x["job"] == r["record"]["id"]]
check("reminder fires", len(rj) == 1 and rj[0]["status"] == "done")
txt = open(rj[0]["file"]).read()
check("reminder text", "take the trash out" in txt, txt[:80])
runs = c4.run_due_jobs(now=datetime.fromtimestamp(ts) + timedelta(minutes=5))
rj = [x for x in runs["runs"] if x["job"] == r["record"]["id"]]
check("reminder one-shot", rj == [])
jobs = c4._jobs_get()
rem = [j for j in jobs if j["kind"] == "remind"][0]
check("reminder disabled after fire", rem.get("done") is True
      and rem.get("enabled") is False)

# 6. list + 7. cancel
c5 = ctl()
r = c5.handle("list my jobs")
check("list jobs", r.get("status") == "done" and "j1" in r.get("reply", ""),
      r.get("reply", "")[:100])
r = c5.handle("cancel job j1")
check("cancel pends", r.get("status") == "pending_confirm")
r = c5.handle("confirm")
check("cancel removes", r.get("status") == "done"
      and r["record"]["removed"] == ["j1"], json.dumps(r)[:120])
r = c5.handle("list my jobs")
check("j1 gone from list", "j1" not in r.get("reply", ""))

# 8. routing safety: schedule a meeting is NOT a job
c6 = ctl()
r = c6.handle("schedule a meeting with Nina on friday at 3pm")
check("meeting routes to meetings", r.get("tool") == "meetings"
      and r.get("status") in ("done", "pending_confirm"), json.dumps(r)[:150])
r = c6.handle("what meetings do i have")
check("meeting query still works", r.get("tool") == "meetings")

# 9. weekdays gate: no fire on Saturday
c7 = ctl()
r = c7.handle("schedule a weekday digest at 7am")
c7.handle("confirm")
sat = datetime(2026, 12, 12)          # a Saturday
runs = c7.run_due_jobs(now=sat.replace(hour=7, minute=5))
check("weekdays job skips saturday", runs["runs"] == [])
runs = c7.run_due_jobs(now=datetime(2026, 12, 14, 7, 5))   # Monday
check("weekdays job fires monday", len(runs["runs"]) == 1)

# 10. per-user isolation
ROOT2 = tempfile.mkdtemp(prefix="rebar_jobs2_")
c8 = tool_ctl.ToolCtl(user="bob", data=ROOT2)
r = c8.handle("list my jobs")
check("other user has no jobs", r.get("status") == "done"
      and "no standing jobs" in r.get("reply", ""))

# 11. a job-APPLICATION record beside standing jobs. The jobs archive
# holds both shapes, and the tick read `job["schedule"]` off an application
# record: six of them on the owner's machine stopped every standing job, once a
# minute, as a log line that named neither the cause nor the consequence.
ROOT3 = tempfile.mkdtemp(prefix="rebar_jobs3_")
ARCH = os.path.join(ROOT3, "users", "default")
os.makedirs(ARCH, exist_ok=True)
sqlite_store.save_records(ARCH, "jobs",
                          [{"id": "j1", "title": "backend"},
                           {"id": "j2", "title": "backend"},
                           {"id": "j3", "kind": "morning", "enabled": True,
                            "schedule": {"kind": "interval", "minutes": 60}}])
c9 = tool_ctl.ToolCtl(user="default", data=ROOT3)
runs = c9.run_due_jobs(now=datetime(2026, 12, 9, 12, 0))
check("an application record does not stop the tick",
      runs.get("status") == "done", json.dumps(runs)[:120])
ran = [x for x in runs["runs"] if x["job"] == "j3"]
check("the standing job beside it still runs",
      len(ran) == 1 and ran[0]["status"] == "done", json.dumps(ran)[:150])
r = c9.handle("list my jobs")
check("the list and the tick agree on what a standing job is",
      "j3" in r.get("reply", "") and "j1" not in r.get("reply", ""),
      r.get("reply", "")[:120])
r = c9.handle("cancel job j1")
check("cancelling an application id refuses instead of reading its schedule",
      r.get("status") == "abstain" and "no job j1" in r.get("detail", ""),
      json.dumps(r)[:120])

# 12. a scheduled record whose schedule cannot be read is one failed job
sqlite_store.save_records(ARCH, "jobs",
                          [{"id": "j1", "kind": "morning", "enabled": True,
                            "schedule": {"kind": "interval"}},
                           {"id": "j2", "kind": "morning", "enabled": True,
                            "schedule": {"kind": "interval",
                                         "minutes": 60}}])
c10 = tool_ctl.ToolCtl(user="default", data=ROOT3)
runs = c10.run_due_jobs(now=datetime(2026, 12, 9, 12, 0))
bad = [x for x in runs["runs"] if x["job"] == "j1"]
check("an unusable schedule is one failed job",
      len(bad) == 1 and bad[0]["status"] == "failed"
      and "minutes" in bad[0].get("error", ""), json.dumps(bad)[:150])
good = [x for x in runs["runs"] if x["job"] == "j2"]
check("and it does not take the others with it",
      len(good) == 1 and good[0]["status"] == "done", json.dumps(good)[:150])
shutil.rmtree(ROOT3, ignore_errors=True)

# 13. the limit counts standing jobs, not application records sharing the archive
ROOT4 = tempfile.mkdtemp(prefix="rebar_jobs4_")
ARCH4 = os.path.join(ROOT4, "users", "default")
os.makedirs(ARCH4, exist_ok=True)
LIMIT = tool_ctl.JOBS_MAX_PER_USER
sqlite_store.save_records(
    ARCH4, "jobs", [{"id": "j%d" % i, "title": "backend"}
                    for i in range(LIMIT)])
c11 = tool_ctl.ToolCtl(user="default", data=ROOT4)
r = c11.handle("schedule a daily digest at 8am")
check("application records do not use up the standing-job limit",
      r.get("status") == "pending_confirm", json.dumps(r)[:120])
sqlite_store.save_records(
    ARCH4, "jobs",
    [{"id": "j%d" % i, "kind": "morning", "enabled": True,
      "schedule": {"kind": "interval", "minutes": 60}}
     for i in range(LIMIT)])
c12 = tool_ctl.ToolCtl(user="default", data=ROOT4)
r = c12.handle("schedule a daily digest at 8am")
check("and the limit still stops a standing job at the limit",
      r.get("status") == "abstain" and "job limit" in r.get("detail", ""),
      json.dumps(r)[:120])
shutil.rmtree(ROOT4, ignore_errors=True)

# --- merge-on-save regression (10/12/26 jobs.json doubling) ---
# The doubling came from the old JSON file; the merge rule it left behind is
# still what keeps a tick save from deleting an application created beside it,
# now with the archive as the single source.
def _merge_gate():
    c = ctl()
    seed = [{"id": "j1", "title": "backend"},
            {"id": "s1", "kind": "remind", "note": "x",
             "schedule": {"kind": "daily", "hh": 9, "mm": 0}}]
    sqlite_store.save_records(c.data, "jobs", seed)
    c._jobs_get()                      # load cache (seen = {s1})
    # an external CRUD-style append lands in the archive after the load
    other = ctl()
    other._save("jobs", seed + [{"id": "j2", "title": "frontend"}])
    for _ in range(3):                 # three tick saves: no duplication
        c._jobs_save()
    got = c._load("jobs")
    ids = [r.get("id") for r in got]
    check("merge: external application survives", "j2" in ids, ids)
    check("merge: no duplicates after repeated saves",
          sorted(ids) == ["j1", "j2", "s1"], ids)
    # deletion honored: drop the standing job from cache, save, stays gone
    c._jobs_cache = [j for j in c._jobs_cache if j.get("id") != "s1"]
    c._jobs_save()
    got = c._load("jobs")
    check("merge: standing deletion stays deleted",
          [r.get("id") for r in got] == ["j1", "j2"],
          [r.get("id") for r in got])


try:
    _merge_gate()
except Exception as _e:
    check("merge gate raised", False, repr(_e))

print("JOBS-TEST-DONE fails=%d" % len(FAILS))
shutil.rmtree(ROOT, ignore_errors=True)
shutil.rmtree(ROOT2, ignore_errors=True)
sys.exit(1 if FAILS else 0)
