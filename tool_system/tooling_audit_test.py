#!/usr/bin/env python3
"""Regression tests for the tooling audit fixes.

Standalone and pure Python (no torch): run it as

    python tool_system/tooling_audit_test.py

Every case here reproduces a confirmed bug that the existing suites missed:
Origin-based auth bypass, a mutating name hiding behind a read word, a child
process leaked by a failed MCP handshake, an archive path escaping the data
dir, a Totem citation counted as a mismatch, and malformed persisted
pipelines crashing validation/execution/scheduling.
"""
import datetime
import email.message
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT_DIR)

# Isolated registry + data root, set BEFORE the engine is imported: module
# constants read the environment at import time.
WORK = tempfile.mkdtemp(prefix="rebar_tooling_audit_")
os.environ["REBAR_REGISTRY_FILE"] = os.path.join(WORK, "registry.json")
os.environ["REBAR_DATA_ROOT"] = WORK
os.environ["REBAR_TOTEM"] = "0"
# Direct register_tool gates use the shared registry; strict MCP keeps that
# process-wide method off unless the deployment opts in.
os.environ.setdefault("REBAR_MCP_ALLOW_BROAD", "1")

checks = 0
fails = 0


def check(name, cond, extra=""):
    global checks, fails
    checks += 1
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)[:300]))
    if not cond:
        fails += 1


def wait_for(path, timeout=3.0):
    """The pid file a child writes at startup; a short wait avoids a race."""
    end = time.time() + timeout
    while time.time() < end and not os.path.exists(path):
        time.sleep(0.02)
    return os.path.exists(path)


def read_pid(path):
    try:
        with open(path) as fh:
            return int(fh.read().strip())
    except Exception:
        return 0


def running(pid):
    return bool(pid) and os.path.exists("/proc/%d" % pid)


# The engine modules are imported only after the isolation env is in place.
import rebartools.tool_ctl as tool_ctl  # noqa: E402

shutil.copy(tool_ctl.BUNDLED, os.environ["REBAR_REGISTRY_FILE"])

import mcp_client as mc  # noqa: E402
import mcp_host  # noqa: E402
import pipeline as pl  # noqa: E402
import proactive  # noqa: E402
import rebar_api  # noqa: E402
import verify_answer  # noqa: E402
from organ.consumer import rust_organ  # noqa: E402

ctl = tool_ctl.ToolCtl(user="audit", data=WORK)

check("organ archive follows REBAR_DATA_ROOT",
      rust_organ.default_archive() == os.path.join(WORK, "organ"),
      rust_organ.default_archive())
# Judgement: this audit's subject is tooling, not the JSON path, so the
# archive privacy check now measures the SQLite store the engine writes.
ctl.do_create("shopping", {"item": "audit-perm"})
_db = os.path.join(ctl.data, "rebar.db")
check("record store is private to the owner",
      (os.stat(_db).st_mode & 0o777) == 0o600,
      oct(os.stat(_db).st_mode & 0o777))


# --- 1. Origin is not authentication ---------------------------------------
class FakeHandler:
    """The slice of a BaseHTTPRequestHandler these methods actually use."""

    def __init__(self, headers=None):
        # The real Handler gets an email.message.Message from
        # BaseHTTPRequestHandler; a plain dict cannot express the repeated
        # headers (two Content-Length lines) that _read_body must refuse, so
        # the fake has to be the same type as the thing it stands in for.
        self.headers = email.message.Message()
        for key, value in (headers or {}).items():
            self.headers[key] = value
        self.sent = []
        self.wfile = io.BytesIO()
        self.rfile = io.BytesIO()
        self.close_connection = False
        self.client_address = ("127.0.0.1", 4242)

    _client_ip = rebar_api.Handler._client_ip
    _set_principal = rebar_api.Handler._set_principal
    _audit = rebar_api.Handler._audit
    _error_envelope = staticmethod(rebar_api.Handler._error_envelope)
    _cors_headers = rebar_api.Handler._cors_headers

    def send_response(self, code, message=None):
        self.code = code

    def send_header(self, key, value):
        self.sent.append((key, value))

    def end_headers(self):
        pass

    def _json(self, code, body):
        return rebar_api.Handler._json(self, code, body)


_old_key = rebar_api.API_KEY
rebar_api.API_KEY = "audit-secret"
try:
    check("auth: no Origin and no bearer is refused",
          rebar_api.Handler._authorized(FakeHandler()) is False)
    check("auth: a localhost Origin alone is not authentication",
          rebar_api.Handler._authorized(
              FakeHandler({"Origin": "http://localhost:4321"})) is False)
    check("auth: a 127.0.0.1 Origin alone is not authentication",
          rebar_api.Handler._authorized(
              FakeHandler({"Origin": "http://127.0.0.1:4321"})) is False)
    check("auth: a valid bearer is accepted",
          rebar_api.Handler._authorized(
              FakeHandler({"Authorization": "Bearer audit-secret"})) is True)
    check("auth: a wrong bearer plus Origin is still refused",
          rebar_api.Handler._authorized(
              FakeHandler({"Authorization": "Bearer wrong",
                           "Origin": "http://localhost:4321"})) is False)
    check("auth: X-Rebar-UI + localhost Origin bypass is refused",
          rebar_api.Handler._authorized(
              FakeHandler({"X-Rebar-UI": "1",
                           "Origin": "http://localhost:3000"})) is False)
    bad = FakeHandler({"Content-Length": "-1"})
    out = rebar_api.Handler._read_body(bad)
    check("negative Content-Length is refused before reading",
          out is None and getattr(bad, "code", None) == 400
          and bad.close_connection is True,
          (getattr(bad, "code", None), out, bad.close_connection))
    dup = FakeHandler()
    dup.headers["Content-Length"] = "3"
    dup.headers["Content-Length"] = "4"
    out = rebar_api.Handler._read_body(dup)
    check("conflicting Content-Length headers are refused",
          out is None and getattr(dup, "code", None) == 400
          and dup.close_connection is True,
          (getattr(dup, "code", None), out, dup.close_connection))
    good = FakeHandler({"Content-Length": "8"})
    good.rfile = io.BytesIO(b'{"a": 1}')
    check("a well-framed JSON body is read",
          rebar_api.Handler._read_body(good) == {"a": 1})

    allowed = FakeHandler({"Origin": "http://localhost:4321"})
    rebar_api.Handler._json(allowed, 200, {"ok": True})
    check("cors: an allowed localhost origin is echoed",
          dict(allowed.sent).get("Access-Control-Allow-Origin")
          == "http://localhost:4321", allowed.sent)
    foreign = FakeHandler({"Origin": "http://evil.example"})
    rebar_api.Handler._json(foreign, 200, {"ok": True})
    check("cors: a foreign origin gets no allow header",
          "Access-Control-Allow-Origin" not in dict(foreign.sent),
          foreign.sent)
finally:
    rebar_api.API_KEY = _old_key

# --- 1b. Multi-tenant REBAR_API_KEYS token-to-user binding -----------------
_old_key = rebar_api.API_KEY
_old_keys = rebar_api.API_KEYS
rebar_api.API_KEY = ""
rebar_api.API_KEYS = rebar_api._parse_api_keys('{"tok-alice": "alice", "tok-bob": "bob"}')
try:
    h_alice = FakeHandler({"Authorization": "Bearer tok-alice"})
    check("multi-tenant: alice token accepted",
          rebar_api.Handler._authorized(h_alice) is True)
    check("multi-tenant: alice token resolves to alice",
          rebar_api.Handler._auth_user(h_alice) == "alice",
          rebar_api.Handler._auth_user(h_alice))

    h_bob = FakeHandler({"Authorization": "Bearer tok-bob"})
    check("multi-tenant: bob token accepted",
          rebar_api.Handler._authorized(h_bob) is True)
    check("multi-tenant: bob token resolves to bob",
          rebar_api.Handler._auth_user(h_bob) == "bob",
          rebar_api.Handler._auth_user(h_bob))

    h_bad = FakeHandler({"Authorization": "Bearer tok-unknown"})
    check("multi-tenant: unknown token rejected",
          rebar_api.Handler._authorized(h_bad) is False)

    h_ui = FakeHandler({"X-Rebar-UI": "1", "Origin": "http://localhost:3000"})
    check("multi-tenant: X-Rebar-UI + Origin rejected",
          rebar_api.Handler._authorized(h_ui) is False)

    kv_parsed = rebar_api._parse_api_keys("k1=carol, k2=dave")
    check("multi-tenant: key=user format parses",
          kv_parsed == {"k1": "carol", "k2": "dave"}, kv_parsed)
finally:
    rebar_api.API_KEY = _old_key
    rebar_api.API_KEYS = _old_keys


# --- 2. A read word cannot hide a mutating name ----------------------------
def fn(name, props=None, required=(), desc=""):
    return {"name": name, "description": desc,
            "parameters": {"type": "object",
                           "properties": props or {},
                           "required": list(required)}}


for name, want in (("read_file", True),
                   ("list_items", True),
                   ("search_records", True),
                   ("get_status", True),
                   ("read_and_delete_file", False),
                   ("read_then_run", False),
                   ("get_or_create", False),
                   ("list_and_update", False)):
    got = mc._reads_only(fn(name))
    check("reads_only(%s) is %s" % (name, want), got is want, got)

check("reads_only refuses a read name with a required content arg",
      mc._reads_only(fn("read_file", {"content": {"type": "string"}},
                        ["content"])) is False)
for name, desc in (("read_file", "writes an audit log"),
                   ("read_url", "may submit forms as needed"),
                   ("get_secret", "read a stored secret"),
                   ("search_and_replace", "find and replace text")):
    check("reads_only refuses description-evidenced write/secret: %s" % name,
          mc._reads_only(fn(name, desc=desc)) is False, desc)
risky = {"name": "drop_database",
         "description": "permanently delete every record",
         "parameters": {"type": "object", "properties": {}, "required": []},
         "annotations": {"readOnlyHint": True}}
check("tool_risk ignores readOnlyHint when evidence says destructive",
      mc.tool_risk(risky) == "destructive", mc.tool_risk(risky))

catalogue = [{"type": "function", "function": fn(n)}
             for n in ("read_file", "list_items", "read_and_delete_file",
                       "get_or_create")]
offered = sorted(t["function"]["name"] for t in mc.allowed(catalogue, None))
check("allowed(None) offers readers and refuses mutating read names",
      offered == ["list_items", "read_file"], offered)


# --- 3. A failed handshake never leaks the child ---------------------------
silent_pidfile = os.path.join(WORK, "silent.pid")
silent_code = ("import os,time; open(%r,'w').write(str(os.getpid())); "
               "time.sleep(60)" % silent_pidfile)
silent = mcp_host.StdioClient("silent", [sys.executable, "-c", silent_code],
                             timeout=0.5)
started = time.time()
raised = False
try:
    silent.connect()
except mcp_host.MCPError:
    raised = True
elapsed = time.time() - started
check("host: a silent child times out", raised)
check("host: a failed handshake leaves no client process handle",
      silent.proc is None)
silent_pid = read_pid(silent_pidfile) if wait_for(silent_pidfile) else 0
check("host: the silent child was terminated and reaped",
      silent_pid and not running(silent_pid), silent_pid)
check("host: the timeout test stays fast", elapsed < 10, elapsed)

host_pidfile = os.path.join(WORK, "exploding.pid")
exploding = os.path.join(WORK, "exploding_server.py")
with open(exploding, "w") as fh:
    fh.write(r'''
import json, os, sys
open(%r, "w").write(str(os.getpid()))
for line in sys.stdin:
    try:
        msg = json.loads(line)
    except Exception:
        continue
    mid, method = msg.get("id"), msg.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": "2025-03-26", "capabilities": {},
            "serverInfo": {"name": "boom", "version": "1"}}}
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid,
                "error": {"code": -32603, "message": "catalogue exploded"}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
''' % host_pidfile)

host = mcp_host.Host(
    [{"name": "boom", "command": [sys.executable, exploding]}],
    pins_path=os.path.join(WORK, "pins.json"), timeout=5)
raised = False
try:
    host.connect_all()
except mcp_host.MCPError:
    raised = True
check("host: a catalogue rebuild failure is reported", raised)
check("host: already-connected clients are closed on rebuild failure",
      host.clients == {}, host.clients)
host_pid = read_pid(host_pidfile) if wait_for(host_pidfile) else 0
check("host: the child from a failed connect_all is gone",
      host_pid and not running(host_pid), host_pid)


# --- 4. The archive path is validated before any disk is touched -----------
def tool_spec(name, archive):
    return {"name": name,
            "keywords": ["%s-audit" % name],
            "archive": archive,
            "actions": ["create", "edit", "delete", "query"],
            "id_prefix": name[:2],
            "fields": {"item": "keyword"},
            "nouns": {"specific": ["%s-audit" % name], "generic": [name]}}


outside = os.path.join(os.path.dirname(ctl.data),
                       "rebar_audit_outside_%d.json" % os.getpid())
r = ctl.register_tool(tool_spec("escapee", "../" + os.path.basename(outside)))
check("registry: a traversal archive abstains", r.get("status") == "abstain",
      r)
check("registry: a traversal archive creates nothing outside the data dir",
      not os.path.exists(outside), outside)

r = ctl.register_tool(tool_spec("nested", "sub/widget.json"))
check("registry: a nested archive abstains instead of raising",
      r.get("status") == "abstain", r)
check("registry: a nested archive creates no directory",
      not os.path.exists(os.path.join(ctl.data, "sub")))

r = ctl.register_tool(tool_spec("audit_ok", "audit_ok.json"))
check("registry: a valid archive still registers", r.get("status") == "done",
      r)
# The placeholder stays on the JSON path: validate_tool (core_py/shared.py)
# still requires <archive>.json to exist before a spec can register.
check("registry: the valid archive placeholder exists (deferred artifact)",
      os.path.exists(os.path.join(ctl.data, "audit_ok.json")))


# --- 5. Totem citations are not tool-archive mismatches --------------------
vdir = os.path.join(WORK, "verify")
vdata = os.path.join(vdir, "data")
os.makedirs(vdata)
vregistry = os.path.join(vdir, "registry.json")
with open(vregistry, "w") as fh:
    json.dump({"tools": [{"name": "facts", "archive": "facts.json",
                          "fields": {"item": "keyword"}}]}, fh)
rows = [{"id": "f1", "item": "wifi"}]
with open(os.path.join(vdata, "facts.json"), "w") as fh:
    json.dump(rows, fh)
digest = verify_answer.digest_of("facts", rows[0], {"fields": {"item": "keyword"}})


def run_verify(evidence):
    answer = os.path.join(vdir, "answer.json")
    with open(answer, "w") as fh:
        json.dump({"evidence": evidence}, fh)
    return subprocess.run(
        [sys.executable, os.path.join(HERE, "verify_answer.py"), answer,
         "--data", vdata, "--registry", vregistry],
        capture_output=True, text=True, timeout=60)


got = run_verify([{"tool": "facts", "id": "f1", "digest": digest}])
check("verify: a reproducible tool citation passes",
      got.returncode == 0 and "OK facts" in got.stdout,
      got.stdout + got.stderr)

got = run_verify([{"source": "totem", "id": "m1", "memory": "wifi is net5"}])
check("verify: a Totem citation is skipped, not counted as a failure",
      got.returncode == 0 and "MISMATCH" not in got.stdout
      and "totem" in got.stdout.lower(), got.stdout + got.stderr)

got = run_verify([{"tool": "no_such_tool", "id": "x1"}])
check("verify: an unknown tool archive still fails",
      got.returncode == 1 and "MISMATCH" in got.stdout,
      got.stdout + got.stderr)

got = run_verify([{"tool": "facts", "id": "f1", "digest": "0" * 64}])
check("verify: a wrong digest still fails",
      got.returncode == 1 and "MISMATCH" in got.stdout,
      got.stdout + got.stderr)


# --- 6. Malformed persisted pipelines never crash -------------------------
verdict = pl.validate_pipeline({"steps": ["s1"]})
check("pipeline: validate reports a non-dict step",
      verdict["valid"] is False
      and any("not an object" in v for v in verdict["violations"]), verdict)

ran = pl.run_pipeline(ctl, {"steps": ["s1"]})
check("pipeline: run returns failed for a non-dict step",
      ran.get("status") == "failed"
      and "not an object" in ran.get("reason", ""), ran)

after = datetime.datetime(2026, 12, 14, 10, 0,
                          tzinfo=datetime.timezone.utc)
check("pipeline: a malformed cron yields no next run",
      pl.next_run({"cron": "not a cron"}, after) is None)
check("pipeline: an out-of-range cron yields no next run",
      pl.next_run({"cron": "99 99 99 99 99"}, after) is None)
check("pipeline: is_due survives a malformed cron",
      pl.is_due({"schedule": {"cron": "bogus"}},
                "2026-01-01T00:00:00+00:00", after) is False)
check("pipeline: validate_schedule flags a malformed cron",
      bool(pl.validate_schedule({"cron": "bogus"})),
      pl.validate_schedule({"cron": "bogus"}))
check("pipeline: validate_schedule accepts a real cron",
      pl.validate_schedule({"cron": "0 9 * * 1"}) == [])

orig_cards = proactive.cards
proactive.cards = lambda c, entries=None: [
    {"id": "pat1", "steps": [{"tool": "alpha", "action": "do"}]}]
try:
    check("proactive: scheduling refuses a malformed cron",
          proactive.schedule_pipeline(ctl, "pat1", {"cron": "bogus"}) is None)
    made = proactive.schedule_pipeline(ctl, "pat1", {"cron": "0 9 * * 1"})
    check("proactive: scheduling accepts a valid cron",
          isinstance(made, dict)
          and made.get("schedule", {}).get("cron") == "0 9 * * 1", made)
finally:
    proactive.cards = orig_cards

pl.save_pipeline(ctl, {"name": "bad_cron", "version": 1,
                       "steps": [{"id": "s1", "tool": "alpha",
                                 "action": "do"}],
                       "schedule": {"cron": "bogus"}})
proactive._save_state(ctl, {"bad": {
    "state": "scheduled", "pipeline": "bad_cron",
    "last_run": "2026-01-01T00:00:00+00:00"}})
_old_settings = ctl._settings_load
ctl._settings_load = lambda: {"rebar_proactive_mode": "prepare"}
try:
    ticked = proactive.tick(ctl, now=after)
finally:
    ctl._settings_load = _old_settings
check("proactive: tick survives a persisted malformed cron",
      ticked.get("mode") == "prepare" and ticked.get("actions") == [], ticked)


shutil.rmtree(WORK, ignore_errors=True)
print("\n%d checks, %d failed" % (checks, fails))
sys.exit(1 if fails else 0)
