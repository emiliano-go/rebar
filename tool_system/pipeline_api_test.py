#!/usr/bin/env python3
"""End-to-end pipeline creation over the real HTTP API.

Creates from a template, previews from a plain-language request, updates a
version, duplicates, schedules, runs, deletes, refuses invalid input with a
fix, keeps a traversal name inside the workspace, and requires auth.
"""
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
KEY = "pipeline-e2e-key"
TMP = tempfile.mkdtemp(prefix="rebar_pipeline_e2e_",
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


def http(port, method, path, body=None, timeout=60, auth=True, headers=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path),
                                 data=data, method=method)
    if auth:
        req.add_header("Authorization", "Bearer " + KEY)
    for key, value in (headers or {}).items():
        req.add_header(key, value)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except Exception as exc:
        return 0, str(exc).encode()


def call(port, method, path, body=None, auth=True, headers=None):
    code, raw = http(port, method, path, body, auth=auth, headers=headers)
    try:
        return code, json.loads(raw)
    except Exception:
        return code, {"raw": raw.decode("utf-8", "replace")[:400]}


def get(port, path, headers=None):
    return call(port, "GET", path, headers=headers)


def post(port, path, body, headers=None):
    return call(port, "POST", path, body, headers=headers)


class Server:
    def __init__(self, name):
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
        self.proc = subprocess.Popen(
            [PY, os.path.join(HERE, "rebar_api.py")], env=env,
            stdout=self._fh, stderr=subprocess.STDOUT, cwd=HERE)

    def ready(self, seconds=40):
        end = time.time() + seconds
        while time.time() < end:
            if self.proc.poll() is not None:
                return False
            code, _raw = http(self.port, "GET", "/healthz", timeout=2,
                              auth=False)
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


srv = Server("main")
if not srv.ready():
    print("FAIL server did not start\n%s" % srv.log_text()[-2000:])
    sys.exit(1)

try:
    code, listing = get(srv.port, "/v1/rebar/pipelines")
    gate("the pipeline list answers with templates",
         code == 200 and listing.get("pipelines") == []
         and {t["name"] for t in listing.get("templates") or []}
         >= {"chain", "create_then_verify", "daily_query"},
         (code, listing))

    code, made = post(srv.port, "/v1/rebar/pipelines", {
        "template": "create_then_verify",
        "params": {"tool": "shopping", "values": {"title": "api-milk"}},
        "name": "api check"})
    gate("a template creates and saves a pipeline in one call",
         code == 200 and made.get("ok")
         and made["pipeline"]["name"] == "api-check"
         and os.path.isfile(os.path.join(
             srv.root, "users", "default", "pipelines", "api-check.yaml")),
         (code, made))

    code, one = get(srv.port, "/v1/rebar/pipelines?name=api-check")
    gate("one pipeline reads with a preview",
         code == 200 and one.get("preview", {}).get("ok")
         and len(one["pipeline"]["steps"]) == 2, (code, one))

    code, prev = post(srv.port, "/v1/rebar/pipelines/preview",
                      {"request": "add milk to shopping"})
    gate("a plain-language preview is valid and saves nothing",
         code == 200 and prev.get("dry_run")
         and "milk" in (prev["pipeline"]["steps"][0]["args"] or {}).values()
         and len(get(srv.port, "/v1/rebar/pipelines")[1]["pipelines"]) == 1,
         (code, prev))

    code, upd = post(srv.port, "/v1/rebar/pipelines/update", {
        "name": "api-check",
        "changes": {"schedule": {"every": "day", "at": "08:00"}}})
    gate("an update bumps the version and keeps history",
         code == 200 and upd["pipeline"]["version"] == 2
         and bool(upd["pipeline"]["schedule"]), (code, upd))
    code, one = get(srv.port, "/v1/rebar/pipelines?name=api-check")
    gate("the previous version is in history",
         code == 200 and len(one.get("history") or []) >= 1, (code, one))

    code, dup = post(srv.port, "/v1/rebar/pipelines/duplicate",
                     {"name": "api-check", "new_name": "api-copy"})
    gate("duplicate makes a new pipeline",
         code == 200 and dup["pipeline"]["name"] == "api-copy"
         and dup["pipeline"]["version"] == 1, (code, dup))

    code, sched = post(srv.port, "/v1/rebar/pipelines/schedule",
                       {"name": "api-copy", "schedule": "every 6 hours"})
    stored = sched.get("pipeline", {}).get("schedule") or {}
    gate("a schedule phrase is accepted",
         code == 200 and stored.get("every") == "interval_hours"
         and stored.get("hours") == 6, (code, sched))
    state_path = os.path.join(srv.root, "users", "default",
                              "proactive_state.json")
    with open(state_path) as fh:
        state = json.load(fh)
    gate("the saved schedule is registered with the proactive tick",
         any(entry.get("pipeline") == "api-copy"
             and entry.get("state") == "scheduled"
             for entry in state.values() if isinstance(entry, dict)),
         state)

    code, paused = post(srv.port, "/v1/rebar/pipelines/pause",
                        {"name": "api-copy", "paused": True})
    row = next((p for p in get(srv.port, "/v1/rebar/pipelines")[1]["pipelines"]
                if p.get("name") == "api-copy"), {})
    gate("pausing keeps the schedule but stops it being due",
         code == 200 and paused.get("paused") is True
         and row.get("paused") is True and row.get("next_run") is None
         and bool(row.get("schedule")), (code, paused, row))
    with open(state_path) as fh:
        state = json.load(fh)
    gate("pausing marks the registered schedule paused",
         any(entry.get("pipeline") == "api-copy"
             and entry.get("state") == "paused"
             for entry in state.values() if isinstance(entry, dict)),
         state)
    code, resumed = post(srv.port, "/v1/rebar/pipelines/pause",
                         {"name": "api-copy", "paused": False})
    gate("resuming makes the same schedule due again",
         code == 200 and resumed.get("paused") is False, (code, resumed))

    code, made_org = post(srv.port, "/v1/rebar/orgs", {"name": "Pipeline Org"})
    org_id = (made_org.get("org") or {}).get("id")
    org_headers = {"X-Rebar-Org": str(org_id or "")}
    code, shared = post(srv.port, "/v1/rebar/pipelines", {
        "steps": [{"id": "s1", "tool": "shopping", "action": "query",
                   "args": {}}], "name": "shared-check"}, headers=org_headers)
    shared_file = os.path.join(srv.root, "orgs", str(org_id), "data",
                               "pipelines", "shared-check.yaml")
    personal = [p.get("name") for p in
                get(srv.port, "/v1/rebar/pipelines")[1]["pipelines"]]
    scoped = get(srv.port, "/v1/rebar/pipelines", headers=org_headers)
    gate("a pipeline write in the shared scope lands in the org workspace",
         code == 200 and shared.get("pipeline", {}).get("name") == "shared-check"
         and os.path.isfile(shared_file) and "shared-check" not in personal
         and any(p.get("name") == "shared-check"
                 for p in scoped[1].get("pipelines") or [])
         and scoped[1].get("scope", {}).get("kind") == "org",
         (code, shared, shared_file, personal, scoped))

    code, run = post(srv.port, "/v1/rebar/pipelines/run",
                     {"name": "api-check", "approved": True})
    gate("run now executes the saved pipeline",
         code == 200 and run.get("status") == "done", (code, run))

    code, trav_run = post(srv.port, "/v1/rebar/pipelines/run",
                          {"name": "../../escape"})
    gate("run refuses a traversal name with a 400",
         code == 400, (code, trav_run))
    code, bad_results = post(srv.port, "/v1/rebar/pipelines/run",
                             {"name": "api-check", "results": ["s1"]})
    gate("run refuses non-object results with a 400",
         code == 400, (code, bad_results))
    code, bad_approved = post(srv.port, "/v1/rebar/pipelines/run",
                              {"name": "api-check", "approved": 5})
    gate("run refuses a malformed approved value with a 400",
         code == 400, (code, bad_approved))

    code, bad = post(srv.port, "/v1/rebar/pipelines", {
        "steps": [{"id": "s1", "tool": "shopping", "action": "query",
                   "args": {}, "depends_on": ["s9"]}], "name": "bad-one"})
    names = [p.get("name") for p in
             get(srv.port, "/v1/rebar/pipelines")[1]["pipelines"]]
    gate("invalid input is refused with a fix and not saved",
         code == 400 and bad.get("fixes") and "bad-one" not in names,
         (code, bad))

    code, trav = post(srv.port, "/v1/rebar/pipelines", {
        "template": "daily_query",
        "params": {"tool": "shopping", "at": "07:00"},
        "name": "../../escape"})
    gate("a traversal name stays inside the pipelines directory",
         code == 200 and trav["pipeline"]["name"] == "escape"
         and not os.path.exists(os.path.join(srv.root, "escape.yaml"))
         and os.path.isfile(os.path.join(
             srv.root, "users", "default", "pipelines", "escape.yaml")),
         (code, trav))

    code, _gone = post(srv.port, "/v1/rebar/pipelines/delete",
                       {"name": "api-copy"})
    after = get(srv.port, "/v1/rebar/pipelines?name=api-copy")
    gate("delete removes it and a later read is 404",
         code == 200 and after[0] == 404, (code, after))

    code, _unauth = call(srv.port, "GET", "/v1/rebar/pipelines", auth=False)
    gate("the pipeline surface requires auth", code == 401, code)
finally:
    srv.stop()

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
