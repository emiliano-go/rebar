#!/usr/bin/env python3
"""End-to-end proactive UX contract against a real rebar-api process.

Every gate talks HTTP to a throwaway server on its own port and data root:
the task lifecycle (create, edit, approve, run, cancel, resume), the
approval gate proving an unapproved task mutates nothing, schedule and
timezone display, quiet hours, notification read/ack, feedback, retry
after a failure, and the admin-policy gate the dashboard reads.

Run with the fastpath library available (or a built core-rs checkout):

    REBAR_FASTPATH_LIB=.../librebar_core.so python3 tool_system/proactive_api_test.py
"""
import datetime
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
KEY = "proactive-e2e-key"
TMP = tempfile.mkdtemp(prefix="rebar_proactive_e2e_",
                      dir=os.environ.get("TMPDIR") or None)
fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s%s" % ("PASS" if cond else "FAIL", name,
                      "" if cond else " :: " + str(detail)[:300]))
    if not cond:
        fails += 1


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http(port, method, path, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path),
                                 data=data, method=method)
    req.add_header("Authorization", "Bearer " + KEY)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except Exception as exc:
        return 0, str(exc).encode()


def call(port, method, path, body=None):
    code, raw = http(port, method, path, body)
    try:
        return code, json.loads(raw)
    except Exception:
        return code, {"raw": raw.decode("utf-8", "replace")[:400]}


def get(port, path):
    return call(port, "GET", path)


def post(port, path, body):
    return call(port, "POST", path, body)


def records(port, tool):
    code, body = get(port, "/v1/rebar/records")
    if code != 200:
        return []
    return ((body.get("tools") or {}).get(tool) or {}).get("records") or []


class Server:
    def __init__(self, name, **env_extra):
        self.port = free_port()
        self.root = os.path.join(TMP, name)
        os.makedirs(self.root, exist_ok=True)
        self.log = os.path.join(TMP, name + ".log")
        self._fh = open(self.log, "wb")
        env = dict(os.environ)
        env.update({"REBAR_DATA_ROOT": self.root,
                    "REBAR_API_PORT": str(self.port),
                    "REBAR_API_KEY": KEY, "REBAR_TOTEM": "0",
                    "REBAR_TICK": "0", "REBAR_RATE_PER_MIN": "0"})
        env.update({k: str(v) for k, v in env_extra.items()})
        self.proc = subprocess.Popen(
            [PY, os.path.join(HERE, "rebar_api.py")], env=env,
            stdout=self._fh, stderr=subprocess.STDOUT, cwd=HERE)

    def ready(self, seconds=40):
        end = time.time() + seconds
        while time.time() < end:
            if self.proc.poll() is not None:
                return False
            code, _raw = http(self.port, "GET", "/healthz", timeout=2)
            if code == 200:
                return True
            time.sleep(0.1)
        return False

    def log_text(self):
        self._fh.flush()
        with open(self.log, "rb") as fh:
            return fh.read().decode("utf-8", "replace")

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self._fh.close()


def old_stamp(hours=3):
    when = datetime.datetime.now(datetime.timezone.utc) - \
        datetime.timedelta(hours=hours)
    return when.isoformat(timespec="seconds")


HOUR = {"every": "interval_hours", "hours": 1}

srv = Server("main")
if not srv.ready():
    print("FAIL server did not start\n%s" % srv.log_text()[-2000:])
    sys.exit(1)

# ---- 1. overview contract: every UX surface has a field -------------------
code, ov = get(srv.port, "/v1/rebar/proactive")
WORKSPACE_ZONE = ov.get("timezone")
gate("overview answers with the full UX contract",
     code == 200 and ov.get("mode") == "observe"
     and ov.get("tasks") == [] and ov.get("cards") == []
     and ov.get("notifications") == []
     and isinstance(ov.get("brief", {}).get("sections"), dict)
     and bool(ov.get("timezone"))
     and ov.get("quietHours", {}).get("enabled") is False
     and ov.get("canManage") is True
     and ov.get("scope", {}).get("kind") == "personal",
     (code, ov))

code, tasks = get(srv.port, "/v1/rebar/proactive/tasks")
gate("the tasks read route answers separately",
     code == 200 and tasks.get("tasks") == [] and bool(tasks.get("timezone")),
     (code, tasks))
code, notes = get(srv.port, "/v1/rebar/proactive/notifications")
gate("the notifications read route answers separately",
     code == 200 and notes.get("notifications") == []
     and "quietNow" in notes, (code, notes))

# ---- 2. settings: mode, quiet-hours validation ----------------------------
code, ov = post(srv.port, "/v1/rebar/proactive/settings", {"mode": "act"})
gate("mode is saved and echoed", code == 200 and ov.get("mode") == "act",
     (code, ov.get("mode")))
code, ov = post(srv.port, "/v1/rebar/proactive/settings",
                {"quiet_hours": {"enabled": True, "start": "00:00",
                                 "end": "23:59", "timezone": "UTC"}})
gate("quiet hours are saved and reported as active",
     code == 200 and ov.get("quietHours", {}).get("enabled") is True
     and ov.get("quietNow") is True, (code, ov.get("quietHours"), ov.get("quietNow")))
code, bad = post(srv.port, "/v1/rebar/proactive/settings",
                 {"quiet_hours": {"enabled": True, "start": "25:00",
                                  "end": "07:00"}})
gate("a malformed quiet-hours time is a 400 with a reason",
     code == 400 and "start" in str(bad.get("error")), (code, bad))
code, bad = post(srv.port, "/v1/rebar/proactive/settings",
                 {"quiet_hours": {"enabled": True, "start": "08:00",
                                  "end": "07:00", "timezone": "Mars/Olympus"}})
gate("an unknown quiet-hours zone is a 400", code == 400, (code, bad))
post(srv.port, "/v1/rebar/proactive/settings",
     {"quiet_hours": {"enabled": False, "start": "22:00", "end": "07:00",
                      "timezone": "UTC"}})

# ---- 3. approval gate: nothing mutates before approval -------------------
code, out = post(srv.port, "/v1/rebar/proactive/tasks", {
    "name": "Write milk",
    "trigger": {"type": "time", "schedule": HOUR},
    "recipe": {"kind": "steps", "steps": [
        {"id": "s1", "tool": "shopping", "action": "create",
         "args": {"item": "proactive milk"}, "depends_on": []}]},
    "requires_approval": True,
    "last_run": old_stamp(),
})
t1 = (out.get("task") or {})
gate("a created task carries schedule, zone, next run and approval state",
     code == 200 and t1.get("id") and t1.get("timezone") == WORKSPACE_ZONE
     and t1.get("next_run") and t1.get("needs_approval") is True
     and t1.get("state") == "awaiting_approval", (code, t1))
gate("the created task is stored in the workspace timezone",
     (t1.get("schedule") or {}).get("timezone") == WORKSPACE_ZONE,
     t1.get("schedule"))
tid1 = t1.get("id")

code, out = post(srv.port, "/v1/rebar/proactive/tick", {})
actions = (out.get("tick") or {}).get("actions") or []
gate("a due unapproved task waits instead of running",
     code == 200 and any(a.get("id") == tid1
                         and a.get("status") == "awaiting_approval"
                         for a in actions), (code, actions))
gate("no unapproved mutation reached the record store",
     not any(r.get("item") == "proactive milk"
             for r in records(srv.port, "shopping")),
     records(srv.port, "shopping"))
gate("the approval wait raised a notification",
     any("needs approval" in (n.get("title") or "").lower()
         for n in out.get("notifications") or []),
     out.get("notifications"))

# feedback on the waiting brief item hides it, and "not useful" is accepted
waiting_ids = [i.get("id") for i in
               (out.get("brief") or {}).get("sections", {}).get("waiting", [])]
gate("the waiting brief names the task", "task:%s" % tid1 in waiting_ids,
     waiting_ids)
code, out = post(srv.port, "/v1/rebar/proactive/feedback", {
    "item_id": "task:%s" % tid1, "signal": "not_useful",
    "category": "requires approval"})
waiting_ids = [i.get("id") for i in
               (out.get("brief") or {}).get("sections", {}).get("waiting", [])]
gate("not-useful feedback is accepted and hides the item",
     code == 200 and "task:%s" % tid1 not in waiting_ids
     and out.get("feedback", {}).get("task:%s" % tid1, {})
     .get("signal") == "not_useful", (code, waiting_ids))

code, out = post(srv.port, "/v1/rebar/proactive/tasks/approve",
                 {"id": tid1, "approved": True})
gate("approval clears the pending state",
     code == 200 and (out.get("task") or {}).get("approved") is True
     and (out.get("task") or {}).get("needs_approval") is False, (code, out))
code, out = post(srv.port, "/v1/rebar/proactive/tasks/run", {"id": tid1})
run = out.get("run") or {}
gate("an approved task runs now and mutates the store",
     code == 200 and run.get("status") == "done"
     and any(r.get("item") == "proactive milk"
             for r in records(srv.port, "shopping")), (code, run))
gate("a run adds one history entry and clears failures",
     (out.get("task") or {}).get("consecutive_failures") == 0
     and len((out.get("task") or {}).get("history") or []) >= 1,
     (out.get("task") or {}).get("history"))

# ---- 4. the scheduler fires a due task once ------------------------------
code, out = post(srv.port, "/v1/rebar/proactive/tasks", {
    "name": "Hourly brief",
    "trigger": {"type": "time", "schedule": HOUR},
    "recipe": {"kind": "brief"},
    "last_run": old_stamp(),
})
t2 = (out.get("task") or {})
tid2 = t2.get("id")
gate("a read-only task needs no approval",
     code == 200 and t2.get("requires_approval") is False
     and t2.get("approved") is True, (code, t2))
code, out = post(srv.port, "/v1/rebar/proactive/tick", {})
actions = (out.get("tick") or {}).get("actions") or []
mine = [a for a in actions if a.get("id") == tid2]
gate("the due task fires at its due time",
     len(mine) == 1 and mine[0].get("status") == "done", actions)
code, out = post(srv.port, "/v1/rebar/proactive/tick", {})
actions = (out.get("tick") or {}).get("actions") or []
gate("it does not fire twice in the same slot",
     not any(a.get("id") == tid2 for a in actions), actions)

# ---- 5. cancel and resume -------------------------------------------------
code, out = post(srv.port, "/v1/rebar/proactive/tasks/cancel", {"id": tid2})
paused = out.get("task") or {}
gate("cancel pauses the task but keeps it",
     code == 200 and paused.get("enabled") is False
     and paused.get("state") == "paused"
     and paused.get("paused_reason") == "cancelled", (code, paused))
post(srv.port, "/v1/rebar/proactive/tasks",
     {"id": tid2, "last_run": old_stamp()})
code, out = post(srv.port, "/v1/rebar/proactive/tick", {})
actions = (out.get("tick") or {}).get("actions") or []
gate("a cancelled task does not run even when due",
     not any(a.get("id") == tid2 for a in actions), actions)
code, out = post(srv.port, "/v1/rebar/proactive/tasks/cancel",
                 {"id": tid2, "enabled": True})
gate("the same route resumes it",
     code == 200 and (out.get("task") or {}).get("enabled") is True
     and (out.get("task") or {}).get("paused_reason") == "", (code, out))

# ---- 6. notification read and ack ---------------------------------------
code, ov = get(srv.port, "/v1/rebar/proactive")
notes = ov.get("notifications") or []
gate("unread notifications are listed", len(notes) >= 1, notes)
note_id = notes[0].get("id") if notes else None
code, ov = post(srv.port, "/v1/rebar/proactive/notifications/ack",
                {"id": note_id})
gate("ack marks it handled and drops it from the queue",
     code == 200 and all(n.get("id") != note_id
                         for n in ov.get("notifications") or [])
     and any(n.get("id") == note_id and n.get("acknowledged")
             for n in ov.get("notificationsAll") or []), (code, note_id))
code, ov = post(srv.port, "/v1/rebar/proactive/notifications/ack",
                {"id": note_id, "dismiss": True})
gate("ack with dismiss removes it from the archive too",
     code == 200 and all(n.get("id") != note_id
                         for n in ov.get("notificationsAll") or []), (code,))

# ---- 7. quiet hours: suppressed unless approval is needed ----------------
post(srv.port, "/v1/rebar/proactive/settings",
     {"quiet_hours": {"enabled": True, "start": "00:00", "end": "23:59",
                      "timezone": "UTC"}})
code, out = post(srv.port, "/v1/rebar/proactive/tasks", {
    "name": "Needs approval in quiet hours",
    "trigger": {"type": "time", "schedule": HOUR},
    "recipe": {"kind": "steps", "steps": [
        {"id": "s1", "tool": "shopping", "action": "create",
         "args": {"item": "quiet approval"}, "depends_on": []}]},
    "requires_approval": True, "last_run": old_stamp()})
tid3 = (out.get("task") or {}).get("id")
code, out = post(srv.port, "/v1/rebar/proactive/tick", {})
gate("an approval need is delivered through quiet hours",
     any("needs approval" in (n.get("title") or "").lower()
         and not n.get("quiet_until")
         for n in out.get("notifications") or []),
     out.get("notifications"))
code, out = post(srv.port, "/v1/rebar/proactive/tasks", {
    "name": "Broken in quiet hours",
    "trigger": {"type": "time", "schedule": HOUR},
    "recipe": {"kind": "steps", "steps": [
        {"id": "s1", "tool": "no_such_tool", "action": "create",
         "args": {}, "depends_on": []}]},
    "requires_approval": False,
    "last_run": old_stamp()})
tid4 = (out.get("task") or {}).get("id")
code, out = post(srv.port, "/v1/rebar/proactive/tasks/run", {"id": tid4})
gate("a failure in quiet hours is held, not shown",
     code == 200 and (out.get("run") or {}).get("status") == "failed"
     and all("Broken in quiet hours" not in (n.get("title") or "")
             for n in out.get("notifications") or [])
     and any("Broken in quiet hours" in (n.get("title") or "")
             and n.get("quiet_until")
             for n in out.get("notificationsAll") or []),
     (out.get("run"), out.get("notifications")))
post(srv.port, "/v1/rebar/proactive/settings",
     {"quiet_hours": {"enabled": False, "start": "22:00", "end": "07:00",
                      "timezone": "UTC"}})
code, ov = get(srv.port, "/v1/rebar/proactive")
gate("the held notification appears once quiet hours end",
     any("Broken in quiet hours" in (n.get("title") or "")
         for n in ov.get("notifications") or []), ov.get("notifications"))

# ---- 8. edit and retry after a failure -----------------------------------
code, out = post(srv.port, "/v1/rebar/proactive/tasks", {
    "id": tid4,
    "recipe": {"kind": "steps", "steps": [
        {"id": "s1", "tool": "shopping", "action": "create",
         "args": {"item": "retried"}, "depends_on": []}]}})
edited = out.get("task") or {}
gate("a task is edited in place by id",
     code == 200 and edited.get("id") == tid4
     and edited.get("recipe", {}).get("steps", [{}])[0].get("tool") == "shopping",
     (code, edited.get("recipe")))
code, out = post(srv.port, "/v1/rebar/proactive/tasks/run", {"id": tid4})
gate("an edited task that writes asks for approval first",
     code == 200 and (out.get("run") or {}).get("status") == "awaiting_approval",
     (code, out.get("run")))
code, out = post(srv.port, "/v1/rebar/proactive/tasks/approve",
                 {"id": tid4, "approved": True})
gate("approval clears the edited task's pending state",
     code == 200 and (out.get("task") or {}).get("needs_approval") is False,
     (code, out))
code, out = post(srv.port, "/v1/rebar/proactive/tasks/run", {"id": tid4})
gate("the edited task retries and succeeds",
     code == 200 and (out.get("run") or {}).get("status") == "done"
     and (out.get("task") or {}).get("consecutive_failures") == 0
     and len((out.get("task") or {}).get("history") or []) >= 2
     and any(r.get("item") == "retried"
             for r in records(srv.port, "shopping")), (code, out.get("run")))

# ---- 9. admin policy: the dashboard is told it cannot manage -------------
policy_file = os.path.join(TMP, "policy.json")
with open(policy_file, "w") as fh:
    json.dump({"*": {"deny": ["admin:*"]}}, fh)
gated = Server("gated", REBAR_POLICY_FILE=policy_file)
try:
    if not gated.ready():
        gate("the policy server starts", False, gated.log_text()[-1000:])
    else:
        code, ov = get(gated.port, "/v1/rebar/proactive")
        gate("the overview still reads under a deny policy",
             code == 200 and ov.get("canManage") is False,
             (code, ov.get("canManage"), ov.get("mode")))
        code, out = post(gated.port, "/v1/rebar/proactive/tasks",
                         {"name": "denied", "trigger": {"type": "time",
                                                       "schedule": HOUR},
                          "recipe": {"kind": "brief"}})
        gate("a management write is refused with the policy reason",
             code == 403, (code, out))
finally:
    gated.stop()

srv.stop()
print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
