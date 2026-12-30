"""Ops suite: the server survives being bashed.

Every gate runs against a real rebar-api process on a throwaway data root and
port, because the properties under test are the ones only a process can have:
a body cap, a rate limit, an idempotent retry, a concurrent writer that loses
nothing, a kill -9 that must not truncate an archive, and a drain on SIGTERM.

Nothing here asserts on the model's answers; that is the battery's job.
"""
import contextlib
import io
import json
import os
import shutil
import signal

import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
KEY = "opstestkey"
PASS = 0
FAIL = 0
TMP = tempfile.mkdtemp(prefix="rebar_ops_")


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, str(detail)[:300]))


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http(port, method, path, body=None, headers=None, timeout=60):
    """(code, bytes, headers). Never raises: a connection error is code 0."""
    url = "http://127.0.0.1:%d%s" % (port, path)
    if body is None:
        data = None
    elif isinstance(body, bytes):
        data = body
    else:
        data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers or {})
    except Exception as e:
        return 0, str(e).encode(), {}


def auth():
    return {"Authorization": "Bearer %s" % KEY}


def turn(text, key=None, idem=None):
    h = dict(auth())
    if key is not None:
        h["Authorization"] = "Bearer %s" % key
    if idem:
        h["Idempotency-Key"] = idem
    return {"model": "rebar", "messages": [{"role": "user", "content": text}]}


class Server:
    """A real rebar-api process with its own data root and port."""

    def __init__(self, name, **env_extra):
        self.port = free_port()
        self.root = os.path.join(TMP, name)
        os.makedirs(self.root, exist_ok=True)
        self.log = os.path.join(TMP, name + ".log")
        self._logfh = open(self.log, "wb")
        env = dict(os.environ)
        env.update({
            "REBAR_DATA_ROOT": self.root,
            "REBAR_API_PORT": str(self.port),
            "REBAR_API_KEY": KEY,
            "REBAR_TOTEM": "0",
            "REBAR_TICK": "0",
        })
        env.update({k: str(v) for k, v in env_extra.items()})
        self.proc = subprocess.Popen(
            [PY, os.path.join(HERE, "rebar_api.py")],
            env=env, stdout=self._logfh, stderr=subprocess.STDOUT,
            cwd=HERE)

    def wait_ready(self, seconds=30):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False
            code, body, _ = http(self.port, "GET", "/healthz", timeout=2)
            if code == 200:
                return True
            time.sleep(0.1)
        return False

    def users(self):
        return os.path.join(self.root, "users", "default")

    # Judgement: this suite's subject is operations, not the JSON path, so
    # archive reads go through the SQLite store the server writes.
    def rows(self, tool):
        """The tool's records from the SQLite store the server writes."""
        from core_py import sqlite_store
        loaded = sqlite_store.load_records(self.users(), tool)
        return loaded[1] if loaded else []

    def count(self, tool):
        try:
            return len(self.rows(tool))
        except Exception:
            return -1

    def stderr_text(self):
        try:
            self._logfh.flush()
        except Exception:
            pass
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
        self._logfh.close()


# --------------------------------------------------------------------------
# A. the shell itself: health, metrics, request id, refusals
# --------------------------------------------------------------------------
srv = Server("shell", REBAR_MAX_BODY=65536, REBAR_RATE_PER_MIN=0)
if not srv.wait_ready():
    print("FAIL server did not start\n%s" % srv.stderr_text()[-2000:])
    sys.exit(1)

code, body, hdrs = http(srv.port, "GET", "/healthz")
ok = code == 200 and b'"ok": true' in body.replace(b'"ok":true', b'"ok": true')
gate("A1 healthz answers without a key", ok, (code, body[:120]))

code, body, _ = http(srv.port, "GET", "/metrics")
gate("A2 metrics refuses without the key", code == 401, code)

code, body, _ = http(srv.port, "GET", "/metrics", headers=auth())
gate("A3 metrics exposes counters with the key",
     code == 200 and b"rebar_http_total" in body
     and b"rebar_uptime_seconds" in body, (code, body[:200]))

code, body, hdrs = http(srv.port, "POST", "/v1/chat/completions",
                        turn("add milk to my shopping list"), auth())
gate("A4 a turn carries a request id",
     code == 200 and len(hdrs.get("X-Request-Id", "")) == 8, (code, hdrs.get("X-Request-Id")))

code, body, _ = http(srv.port, "POST", "/v1/chat/completions", turn("hi"),
                     {"Authorization": "Bearer wrong"})
gate("A5 a bad key is 401, not a 500", code == 401, code)

code, body, _ = http(srv.port, "POST", "/v1/chat/completions", b"{not json", auth())
gate("A6 malformed json is 400, not a 500", code == 400, (code, body[:120]))

goal = [{"item": "eggs", "qty": 2}]
code, body, _ = http(srv.port, "POST", "/v1/rebar/reconcile",
                     {"tool": "shopping", "goal": goal}, auth())
preview = json.loads(body)
gate("A6b reconcile preview pends", code == 200
     and preview.get("status") == "pending_confirm"
     and preview.get("count") == 2, (code, preview))
code, body, _ = http(srv.port, "POST", "/v1/rebar/reconcile",
                     {"tool": "shopping", "goal": goal,
                      "confirm": True}, auth())
done = json.loads(body)
kept = srv.rows("shopping")
gate("A6c reconcile confirms and verifies", code == 200
     and done.get("verified") is True and done.get("count") == 1
     and len(kept) == 1 and kept[0].get("item") == "eggs"
     and kept[0].get("qty") == 2, (code, done, kept))

code, body, _ = http(srv.port, "POST", "/v1/chat/completions",
                     b"x" * (65536 + 4096), auth())
gate("A7 an oversize body is 413", code == 413, (code, body[:160]))

# the turn counters are bounded-label series, so the metrics text must be
# small however many turns have run
code, body, _ = http(srv.port, "GET", "/metrics", headers=auth())
gate("A8 turn counters appear after a turn",
     b"rebar_turns_total{" in body and len(body) < 20000, len(body))

# an idempotent retry must answer with the first result and write nothing
before = srv.count("shopping")
c1, b1, _ = http(srv.port, "POST", "/v1/chat/completions",
                 turn("add bread to my shopping list"), dict(auth(), **{"Idempotency-Key": "k-retry-1"}))
c2, b2, _ = http(srv.port, "POST", "/v1/chat/completions",
                 turn("add bread to my shopping list"), dict(auth(), **{"Idempotency-Key": "k-retry-1"}))
after = srv.count("shopping")
gate("A9 a retried mutating call writes once",
     c1 == 200 and c2 == 200 and b1 == b2 and after - before == 1,
     (c1, c2, before, after))

# the value a caller receives carries the citation it was built from, and that
# digest reproduces from the archive through verify_answer.py, which shares no
# code with the path that wrote the answer
http(srv.port, "POST", "/v1/chat/completions",
     turn("remember that my wifi is net5"), auth())
_, body, _ = http(srv.port, "POST", "/v1/chat/completions",
                  turn("what is my wifi"), auth())
answer = json.loads(body)
cites = answer.get("evidence") or []
msg_ev = ((answer.get("choices") or [{}])[0].get("message") or {}).get("evidence") or []
answer_file = os.path.join(TMP, "answer.json")
with open(answer_file, "wb") as fh:
    fh.write(body)
ver = subprocess.run([PY, os.path.join(HERE, "verify_answer.py"), answer_file,
                      "--data", srv.users()],
                     capture_output=True, text=True, timeout=120)
gate("A9b an answered value carries the citation it was built from",
     bool(cites) and cites == msg_ev
     and str((cites[0] or {}).get("archive", "")).endswith("facts.json"),
     (cites, msg_ev))
gate("A9c an independent checker reproduces the served citation",
     ver.returncode == 0 and "OK facts" in ver.stdout,
     (ver.returncode, ver.stdout[-200:], ver.stderr[-200:]))

srv.stop()
log = srv.stderr_text()
lines = [ln for ln in log.splitlines() if ln.startswith("{") and '"rid"' in ln]
gate("A10 one structured line per request",
     len(lines) >= 5 and all('"ms"' in ln and '"code"' in ln for ln in lines[:5]),
     len(lines))
gate("A11 the drain is logged on SIGTERM", '"event":"drain"' in log or "drain" in log,
     log[-300:])

# --------------------------------------------------------------------------
# B. the rate limit
# --------------------------------------------------------------------------
srvb = Server("rate", REBAR_RATE_PER_MIN=5, REBAR_RATE_BURST=5)
if not srvb.wait_ready():
    print("FAIL rate server did not start")
    sys.exit(1)
codes = []
retry_hdr = ""
for _ in range(9):
    code, body, hdrs = http(srvb.port, "POST", "/v1/chat/completions",
                            turn("add milk to my shopping list"), auth())
    codes.append(code)
    if code == 429:
        retry_hdr = hdrs.get("Retry-After", "")
gate("B1 the rate limit answers 429 with Retry-After",
     codes.count(429) >= 1 and bool(retry_hdr), codes[:9])
srvb.stop()

# --------------------------------------------------------------------------
# C. concurrent writers on one archive lose nothing
# --------------------------------------------------------------------------
srvc = Server("concurrent", REBAR_RATE_PER_MIN=0)
if not srvc.wait_ready():
    print("FAIL concurrent server did not start")
    sys.exit(1)

THREADS = 16
PER = 10
errors = []


def writer(idx):
    for i in range(PER):
        # every call creates exactly one expense row and nothing dedupes it
        text = "spent %d dollars on lunch" % (100 + idx * PER + i)
        code, body, _ = http(srvc.port, "POST", "/v1/chat/completions",
                             turn(text), auth())
        if code != 200:
            errors.append((code, body[:80]))


ts = [threading.Thread(target=writer, args=(i,)) for i in range(THREADS)]
t0 = time.time()
for t in ts:
    t.start()
for t in ts:
    t.join()
elapsed = time.time() - t0
total = srvc.count("expenses")
gate("C1 %d concurrent writers lose nothing" % (THREADS * PER),
     total == THREADS * PER and not errors,
     (total, len(errors), errors[:2]))
print("   %d turns in %.2fs = %.0f turns/s" % (THREADS * PER, elapsed,
                                               (THREADS * PER) / max(elapsed, 1e-6)))

# the archive itself must still be a valid, id-complete record list
try:
    rows = srvc.rows("expenses")
    gate("C2 every record survived with an id",
         len(rows) == THREADS * PER and all(r.get("id") for r in rows),
         (len(rows), [r for r in rows if not r.get("id")][:2]))
except Exception as e:
    gate("C2 every record survived with an id", False, e)

# --------------------------------------------------------------------------
# D. kill -9 during a write loop must not truncate anything
# --------------------------------------------------------------------------
before_kill = srvc.count("expenses")
stop_flag = threading.Event()


def hammer():
    n = 0
    while not stop_flag.is_set():
        http(srvc.port, "POST", "/v1/chat/completions",
             turn("spent %d dollars on dinner" % (500 + n % 200)), auth(),
             timeout=10)
        n += 1


hs = [threading.Thread(target=hammer, daemon=True) for _ in range(4)]
for t in hs:
    t.start()
time.sleep(1.5)
srvc.proc.send_signal(signal.SIGKILL)
srvc.proc.wait(timeout=10)
stop_flag.set()
time.sleep(0.3)

parse_ok = True
detail = ""
for name in ("expenses", "shopping", "facts", "jobs"):
    try:
        data = srvc.rows(name)
        if not isinstance(data, list):
            parse_ok = False
            detail = "%s is not a list" % name
    except Exception as e:
        parse_ok = False
        detail = "%s: %s" % (name, e)
gate("D1 kill -9 leaves every archive parseable", parse_ok, detail)
survived = srvc.count("expenses")
gate("D2 the write loop made durable progress before the kill",
     survived >= before_kill and survived > THREADS * PER, (before_kill, survived))

# a restart on the same data root must come up clean and keep the rows
srvd = Server("restart", REBAR_RATE_PER_MIN=0)
srvd.stop()
srvd2 = Server("restart2", REBAR_RATE_PER_MIN=0)
os.makedirs(srvd2.users(), exist_ok=True)

for name in os.listdir(srvc.users()):
    if name == "rebar.db" or name.startswith("rebar.db-"):
        shutil.copy(os.path.join(srvc.users(), name),
                    os.path.join(srvd2.users(), name))
ok = srvd2.wait_ready()
code, body, _ = http(srvd2.port, "GET", "/v1/rebar/records",
                       headers={"Authorization": "Bearer " + KEY})
gate("D3 the same archives serve after a restart", ok and code == 200, (ok, code))
srvd2.stop()

# --------------------------------------------------------------------------
# E. the engine's own store gates (not HTTP): the tick cannot interleave
# --------------------------------------------------------------------------
os.environ["REBAR_TOTEM"] = "0"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rebartools.tool_ctl as tool_ctl  # noqa: E402

root = os.path.join(TMP, "engine")
c = tool_ctl.ToolCtl(user="default", data=root)
c.turn("spent 5 dollars on lunch")
c.run_due_jobs()
ok = len(c._load("expenses")) == 1
gate("E1 a tick between turns leaves the archive untouched", ok)

# an interrupted save must never leave a half-written archive: SQLite's
# rollback journal is gone once the commit lands and both rows read back
c.turn("spent 9 dollars on dinner")
journal_leftovers = [f for f in os.listdir(root) if f.endswith("-journal")]
two = [r for r in c._load("expenses")]
gate("E2 no rollback journal outlives a committed save and both rows read",
     journal_leftovers == [] and len(two) == 2, (journal_leftovers, len(two)))


# a client that opens a socket and says nothing must cost one worker for the
# timeout, not one worker forever: this is the cheapest attack on any threaded
# server, and the socket deadline is the answer to it
slow = Server("timeout", REBAR_REQUEST_TIMEOUT="1")
try:
    gate("F1 the server starts with a one second request timeout",
         slow.wait_ready(), slow.stderr_text()[-200:])
    sock = socket.create_connection(("127.0.0.1", slow.port), timeout=8)
    sock.settimeout(6)
    t0 = time.time()
    try:
        first = sock.recv(64)          # connect, then never send a request
    except socket.timeout:
        first = None
    held = time.time() - t0
    sock.close()
    gate("F2 a silent client is dropped instead of holding a worker",
         first == b"" and held < 4.5, "recv=%r held=%.1fs" % (first, held))

    # and while it is not dropped, a healthy turn still answers
    code, _, _ = http(slow.port, "POST", "/v1/chat/completions",
                      turn("add milk to my shopping list"), auth())
    gate("F3 a real turn answers beside the silent one", code == 200,
         "code=%s" % (code,))
finally:
    slow.stop()

# the concurrency cap: one slot, one blocked turn holding it, and the flood
# gets a sentence rather than another thread
busy = Server("busy", REBAR_MAX_INFLIGHT="1", REBAR_REQUEST_TIMEOUT="10")
try:
    gate("G1 the server starts with a one turn concurrency cap",
         busy.wait_ready(), busy.stderr_text()[-200:])
    hold = socket.create_connection(("127.0.0.1", busy.port), timeout=10)
    body = json.dumps(turn("add eggs to my shopping list")).encode()
    hold.sendall(("POST /v1/chat/completions HTTP/1.1\r\nHost: bench\r\n"
                  "Authorization: Bearer %s\r\n"
                  "Content-Type: application/json\r\n"
                  "Content-Length: %d\r\n\r\n" % (KEY, len(body))).encode())
    time.sleep(0.4)               # the handler is now blocked on the body read
    code, payload, _ = http(busy.port, "POST", "/v1/chat/completions",
                            turn("add bread to my shopping list"), auth())
    hold.sendall(body)
    hold.close()
    gate("G2 the second turn is refused with 503 and a reason",
         code == 503 and b"busy" in payload, "code=%s body=%r"
         % (code, payload[:90]))

    # the cap must be a gate, not a leak: once the slots come back, so do
    # turns. Polled rather than slept on: the held turn is real work, and a
    # fixed 0.6 s turned a slow machine into a phantom 503.
    code = 0
    deadline = time.time() + 20
    while time.time() < deadline:
        code, _, _ = http(busy.port, "POST", "/v1/chat/completions",
                          turn("add butter to my shopping list"), auth())
        if code == 200:
            break
        time.sleep(0.2)
    gate("G3 the slot is released afterwards", code == 200, "code=%s" % (code,))
finally:
    busy.stop()


# --------------------------------------------------------------------------
# H. a handler exception is a JSON answer, never a dropped connection
# --------------------------------------------------------------------------
def seed_scheduled(root):
    """One due, approved pipeline in act mode, ready for a tick."""
    work = os.path.join(root, "users", "default")
    os.makedirs(os.path.join(work, "pipelines"), exist_ok=True)
    schedule = {"every": "interval_hours", "hours": 1}
    pipe = {"name": "proactive_p1", "version": 1, "schedule": schedule,
            "steps": [{"id": "s1", "tool": "shopping", "action": "create",
                       "args": {"item": "milk"}, "depends_on": []}]}
    with open(os.path.join(work, "pipelines", "proactive_p1.yaml"), "w") as fh:
        json.dump(pipe, fh)
    with open(os.path.join(work, "proactive_state.json"), "w") as fh:
        json.dump({"p1": {"state": "scheduled", "pipeline": "proactive_p1",
                          "schedule": schedule, "last_run": None}}, fh)
    with open(os.path.join(work, "settings.json"), "w") as fh:
        json.dump({"rebar_proactive_mode": "act"}, fh)


# a ledger that cannot be written must answer 503 with the error envelope,
# not close the socket (HTTP 000) after a traceback
srvh = Server("ledger")
seed_scheduled(srvh.root)
os.makedirs(os.path.join(srvh.users(), "pipeline_runs.jsonl"))
if not srvh.wait_ready():
    print("FAIL ledger server did not start\n%s" % srvh.stderr_text()[-2000:])
    sys.exit(1)
code, body, hdrs = http(srvh.port, "POST", "/v1/rebar/proactive/tick", {},
                       auth())
try:
    payload = json.loads(body)
except Exception:
    payload = {}
err = payload.get("error") or {}
gate("H1 a blocked ledger answers JSON 503, not a dropped connection",
     code == 503 and err.get("code") == "ledger_unavailable"
     and err.get("request_id") == hdrs.get("X-Request-Id")
     and b"Traceback" not in body, (code, body[:240]))
srvh.stop()

# an unexpected exception inside a POST handler is a JSON 500 carrying the
# request id; the traceback stays in the server log
srvx = Server("handler_error")
os.makedirs(srvx.users(), exist_ok=True)
with open(os.path.join(srvx.users(), "settings.json"), "w") as fh:
    json.dump({"rebar_proactive_mode": "act"}, fh)
os.makedirs(os.path.join(srvx.users(), "proactive_state.json"))      # a folder where a file is read
if not srvx.wait_ready():
    print("FAIL error server did not start\n%s" % srvx.stderr_text()[-2000:])
    sys.exit(1)
code, body, hdrs = http(srvx.port, "POST", "/v1/rebar/proactive/tick", {},
                       auth())
try:
    payload = json.loads(body)
except Exception:
    payload = {}
err = payload.get("error") or {}
gate("H2 a handler exception answers JSON 500 with a request id",
     code == 500 and err.get("request_id") == hdrs.get("X-Request-Id")
     and b"Traceback" not in body and b"Errno" not in body,
     (code, body[:240]))
srvx.stop()

# the same tick on a healthy root still runs the pipeline: the error path
# must not turn every run into a refusal
srvok = Server("healthy_tick")
seed_scheduled(srvok.root)
if not srvok.wait_ready():
    print("FAIL healthy server did not start\n%s" % srvok.stderr_text()[-2000:])
    sys.exit(1)
code, body, _ = http(srvok.port, "POST", "/v1/rebar/proactive/tick", {},
                     auth())
try:
    payload = json.loads(body)
except Exception:
    payload = {}
actions = (payload.get("tick") or {}).get("actions") or []
kept = srvok.rows("shopping")
gate("H3 a healthy tick still runs and records the pipeline",
     code == 200 and any(a.get("status") == "done" for a in actions)
     and any(r.get("item") == "milk" for r in kept),
     (code, actions[:3], [r.get("item") for r in kept][:5]))
srvok.stop()

# a checkpoint that cannot be fsynced stops the run: the next step must not
# execute on top of effects the ledger did not record
import pipeline as _pl  # noqa: E402
import run_ledger as _rl  # noqa: E402

probe = tool_ctl.ToolCtl(user="default", data=os.path.join(TMP, "ledger_probe"))
probe.turn("add milk to my shopping list")
probe_pipe = {"name": "probe", "version": 1, "steps": [
    {"id": "a", "tool": "shopping", "action": "create",
     "args": {"item": "eggs"}, "depends_on": []},
    {"id": "b", "tool": "shopping", "action": "create",
     "args": {"item": "bread"}, "depends_on": ["a"]}]}
probe_gate = _rl.RunGate(probe.data, "probe")


def _checkpoint_boom(*args, **kwargs):
    raise _rl.LedgerUnavailable("step", OSError("disk full"),
                               run_id=args[0], step_id=args[1])


probe_gate.checkpoint = _checkpoint_boom
res = _pl.run_pipeline(probe, probe_pipe, gate=probe_gate, key="probe-key")
after = [r.get("item") for r in probe._load("shopping")]
gate("H4 an unsaved checkpoint stops the run and says what ran",
     res.get("status") == "failed" and res.get("reason") == "ledger_unavailable"
     and res.get("ran") == "partially" and res.get("saved") is False
     and "eggs" in after and "bread" not in after,
     (res.get("reason"), res.get("ran"), after))


# --------------------------------------------------------------------------
# I. the tick fans out over every workspace, bounds and isolates each one
# --------------------------------------------------------------------------
os.environ["REBAR_DATA_ROOT"] = os.path.join(TMP, "tickroot")
os.environ["REBAR_CHAT_USER"] = "default"
for name in ("default", "second", "bad", "slow"):
    os.makedirs(os.path.join(os.environ["REBAR_DATA_ROOT"], "users", name),
                exist_ok=True)
os.environ["REBAR_TICK_USERS"] = "all"
os.environ["REBAR_TICK_BUDGET"] = "0.2"
import api_runtime  # noqa: E402
import api_views  # noqa: E402

# drive one round with a fake per-user tick: "bad" raises, "slow" outlives
# the budget, and both must leave the other workspaces ticking
real_tick_user = api_runtime._tick_user
seen = []
release = threading.Event()


def fake_tick_user(user):
    seen.append(user)
    if user == "bad":
        raise RuntimeError("boom")
    if user == "slow":
        release.wait(5)
    return {"user": user, "jobs": 0, "actions": 0, "errors": [], "ms": 0}


api_runtime._tick_user = fake_tick_user
stop = threading.Event()
lock = threading.Lock()
inflight = {}
t0 = time.time()
cursor, outcomes = api_runtime._tick_round(inflight, lock, 0, stop, 0.2)
elapsed = time.time() - t0
by_user = dict(outcomes)
gate("I1 a round ticks every allowed workspace",
     sorted(seen[:4]) == ["bad", "default", "second", "slow"], seen)
gate("I2 a failing workspace does not stop the others",
     by_user.get("bad") == "done" and by_user.get("second") == "done"
     and by_user.get("default") == "done", outcomes)
gate("I3 a slow workspace is bounded by the per-user budget",
     by_user.get("slow") == "timeout" and elapsed < 5, (by_user, elapsed))
gate("I4 the next round starts one workspace later",
     cursor == 1, cursor)
release.set()
deadline = time.time() + 5
while time.time() < deadline:
    with lock:
        if not inflight:
            break
    time.sleep(0.02)
gate("I5 the timed-out tick is left running, never killed", not inflight,
     list(inflight))
api_runtime._tick_user = real_tick_user

os.environ["REBAR_TICK_USERS"] = "chat"
gate("I6 chat mode ticks only the chat workspace",
     api_runtime._tick_users() == ["default"], api_runtime._tick_users())
os.environ["REBAR_TICK_USERS"] = "second,typo"
gate("I7 a list is bounded to workspaces that exist",
     api_runtime._tick_users() == ["second"]
     and not os.path.isdir(os.path.join(os.environ["REBAR_DATA_ROOT"],
                                       "users", "typo")),
     api_runtime._tick_users())
os.environ["REBAR_TICK_USERS"] = "all"

# the controller cache is an LRU with a hard cap, but an entry a caller still
# holds is pinned: evicting it would build a second ToolCtl for the same user,
# and each instance carries its own in-process turn lock
os.environ["REBAR_CTL_CACHE"] = "3"
with api_views._CTL_LOCK:
    api_views._CTL_CACHE.clear()
held = {name: api_views.ctl(name) for name in ["c%d" % i for i in range(6)]}
gate("I8 a controller in use is never evicted",
     all(api_views.ctl(n) is held[n] for n in held), api_views._ctl_cached())
gate("I9 pinned controllers may exceed the cap",
     len(api_views._ctl_cached()) == 6, api_views._ctl_cached())
del held
api_views.ctl("c6")  # an insertion reclaims what the turns released
gate("I10 idle controllers are evicted back to the cap",
     len(api_views._ctl_cached()) == 3, api_views._ctl_cached())
gate("I11 the cache keeps the most recently used idle controllers",
     api_views._ctl_cached() == ["c4", "c5", "c6"], api_views._ctl_cached())

# many users over the cap at once: every call for a user in use returns the
# same instance, and the cache is only bounded once they release
os.environ["REBAR_CTL_CACHE"] = "2"
with api_views._CTL_LOCK:
    api_views._CTL_CACHE.clear()
tusers = ["t%d" % i for i in range(6)]
ready = threading.Barrier(len(tusers) + 1)
release = threading.Barrier(len(tusers) + 1)
same = {}
same_lock = threading.Lock()


def hold_ctl(user):
    try:
        c = api_views.ctl(user)
        again = api_views.ctl(user)
        with same_lock:
            same[user] = again is c
        ready.wait(timeout=30)
        release.wait(timeout=30)
    except threading.BrokenBarrierError:
        with same_lock:
            same[user] = False


workers = [threading.Thread(target=hold_ctl, args=(u,)) for u in tusers]
for w in workers:
    w.start()
try:
    ready.wait(timeout=30)
    pinned = len(api_views._ctl_cached())
    release.wait(timeout=30)
except threading.BrokenBarrierError:
    pinned = -1
for w in workers:
    w.join(timeout=30)
gate("I12 concurrent callers for one user share one controller",
     same == {u: True for u in tusers}, same)
gate("I13 the cap bounds idle entries, not entries in use",
     pinned == len(tusers), pinned)
api_views.ctl("t6")  # reclaim now that the turns have released
gate("I14 released controllers are evicted back to the cap",
     len(api_views._ctl_cached()) <= 2, api_views._ctl_cached())
del os.environ["REBAR_CTL_CACHE"]

# a real server: a second workspace's due job must run, a broken workspace
# must only be a log line, and SIGTERM must drain the loop
tick_root = os.path.join(TMP, "tickproc")
os.makedirs(os.path.join(tick_root, "users", "second"), exist_ok=True)
os.makedirs(os.path.join(tick_root, "users", "bad"), exist_ok=True)
from core_py import sqlite_store as _sqlite_store  # noqa: E402
_sqlite_store.save_records(
    os.path.join(tick_root, "users", "second"), "jobs",
    [{"id": "j1", "kind": "remind", "note": "tick me",
      "enabled": True, "budget": 12,
      "schedule": {"kind": "once", "ts": 0}}])
# a broken workspace: a store whose payload is not JSON, so the tick's own
# read raises JSONDecodeError for that user only
_bad = _sqlite_store._connect(os.path.join(tick_root, "users", "bad"))
_bad.execute(
    "INSERT INTO archives (tool, version, payload, updated_at) "
    "VALUES ('jobs', 1, '{not json', 0)")

srvt = Server("tickproc", REBAR_TICK="1", REBAR_TICK_SECONDS="0.2",
              REBAR_TICK_BUDGET="5", REBAR_TICK_DRAIN="5",
              REBAR_TICK_USERS="all")
ready = srvt.wait_ready()
ran = False
deadline = time.time() + 20
while time.time() < deadline and srvt.proc.poll() is None:
    try:
        loaded = _sqlite_store.load_records(
            os.path.join(tick_root, "users", "second"), "jobs")
        jobs = loaded[1] if loaded else []
        if any(j.get("last_run_ts") for j in jobs):
            ran = True
            break
    except Exception:
        pass
    time.sleep(0.2)
gate("I15 a second workspace's standing job runs in the tick",
     ready and ran, "ready=%s ran=%s" % (ready, ran))

srvt.proc.terminate()
try:
    srvt.proc.wait(timeout=20)
except subprocess.TimeoutExpired:
    srvt.proc.kill()
    srvt.proc.wait(timeout=10)
tick_log = srvt.stderr_text()
srvt.stop()
gate("I16 the tick loop drains on SIGTERM",
     "tick drain" in tick_log and "tick stopped" in tick_log,
     tick_log[-400:])
gate("I17 a broken workspace is logged and the others still tick",
     "tick user=bad" in tick_log and "JSONDecodeError" in tick_log
     and "job tick user=second" in tick_log,
     [ln for ln in tick_log.splitlines()
      if "user=bad" in ln or "user=second" in ln][:4])

# a tick parked in a C call or an flock cannot be killed: it must be visible
# with its age, must not hold the round, and drain must name it as abandoned
park = threading.Event()


def parked_tick(user):
    if user == "slow":
        park.wait(5)
    return {"user": user, "jobs": 0, "actions": 0, "errors": [], "ms": 0}


api_runtime._tick_user = parked_tick
stop2 = threading.Event()
lock2 = threading.Lock()
inflight2 = {}
t0 = time.time()
_, outcomes2 = api_runtime._tick_round(inflight2, lock2, 0, stop2, 0.2)
elapsed2 = time.time() - t0
with lock2:
    if "slow" in inflight2:
        inflight2["slow"]["started"] -= 5.0  # pretend it has been stuck 5s
err = io.StringIO()
with contextlib.redirect_stderr(err):
    stuck = api_runtime._log_stuck(inflight2, lock2, warn_after=1.0, repeat=0.0)
by2 = dict(outcomes2)
gate("I-S1 a stuck tick is logged with its age and does not hold the round",
     by2.get("slow") == "timeout" and elapsed2 < 5
     and stuck and stuck[0][0] == "slow" and stuck[0][1] >= 5.0
     and "stuck age=" in err.getvalue(),
     (by2.get("slow"), elapsed2, stuck, err.getvalue()[-200:]))

err = io.StringIO()
with contextlib.redirect_stderr(err):
    left2, abandoned2 = api_runtime._tick_drain(inflight2, lock2, 0.2)
    api_runtime._drain_report(len(inflight2), left2, abandoned2)
gate("I-S2 drain reports the abandoned workspace and its age",
     left2 == 1 and abandoned2 and abandoned2[0][0] == "slow"
     and abandoned2[0][1] >= 5.0
     and "abandoned=slow(" in err.getvalue()
     and "tick user=slow abandoned age=" in err.getvalue(),
     (left2, abandoned2, err.getvalue()[-300:]))
park.set()
deadline = time.time() + 5
while time.time() < deadline:
    with lock2:
        if not inflight2:
            break
    time.sleep(0.02)
api_runtime._tick_user = real_tick_user

# leader election: one data root, one ticker at a time
os.environ["REBAR_DATA_ROOT"] = os.path.join(TMP, "leaderroot")
os.makedirs(os.path.join(os.environ["REBAR_DATA_ROOT"], "users", "solo"),
            exist_ok=True)
import leader as _leader  # noqa: E402

lock_a = _leader.LeaderLock(os.environ["REBAR_DATA_ROOT"])
lock_b = _leader.LeaderLock(os.environ["REBAR_DATA_ROOT"])
first = lock_a.acquire()
second = lock_b.acquire()
gate("I-L1 one data root has one leader", first and not second,
     (first, second, lock_a.owner()))
lock_a.release()
gate("I-L2 a follower takes the lock when the leader exits", lock_b.acquire())
lock_b.release()

os.environ["REBAR_TICK_LEADER"] = "1"
leader_on = api_runtime._leader_enabled()
os.environ["REBAR_TICK_LEADER"] = "0"
leader_off = api_runtime._leader_enabled()
os.environ["REBAR_TICK_LEADER"] = "1"
gate("I-L3 REBAR_TICK_LEADER switches the election",
     leader_on and not leader_off, (leader_on, leader_off))

os.environ["REBAR_TICK_SECONDS"] = "0.1"
os.environ["REBAR_TICK_BUDGET"] = "0.5"
os.environ["REBAR_TICK_DRAIN"] = "0.2"
os.environ["REBAR_TICK_USERS"] = "all"
rounds = {}
real_round = api_runtime._tick_round


def routed_round(inflight, lock, cursor, stop, budget):
    rounds.setdefault(threading.current_thread().name, []).append(1)
    return real_round(inflight, lock, cursor, stop, budget)


api_runtime._tick_round = routed_round
fast_tick = lambda user: {"user": user, "jobs": 0, "actions": 0,
                          "errors": [], "ms": 0}  # noqa: E731
api_runtime._tick_user = fast_tick


def run_loop(name):
    stop = threading.Event()
    thread = threading.Thread(target=api_runtime._tick_loop, args=(stop,),
                              name=name, daemon=True)
    thread.start()
    return stop, thread


stop_a, th_a = run_loop("loop-A")
deadline = time.time() + 10
while time.time() < deadline and not rounds.get("loop-A"):
    time.sleep(0.02)
stop_b, th_b = run_loop("loop-B")
time.sleep(0.5)
gate("I-L4 a follower does not tick while the leader lives",
     bool(rounds.get("loop-A")) and not rounds.get("loop-B"), sorted(rounds))
stop_a.set()
th_a.join(10)
deadline = time.time() + 10
while time.time() < deadline and not rounds.get("loop-B"):
    time.sleep(0.02)
gate("I-L5 a follower takes over within one round of the leader exiting",
     bool(rounds.get("loop-B")),
     sorted((k, len(v)) for k, v in rounds.items()))
stop_b.set()
th_b.join(10)

os.environ["REBAR_TICK_LEADER"] = "0"
rounds.clear()
stop_c, th_c = run_loop("loop-C")
stop_d, th_d = run_loop("loop-D")
time.sleep(0.5)
gate("I-L6 REBAR_TICK_LEADER=0 lets every process tick",
     bool(rounds.get("loop-C")) and bool(rounds.get("loop-D")), sorted(rounds))
stop_c.set()
stop_d.set()
th_c.join(10)
th_d.join(10)
os.environ["REBAR_TICK_LEADER"] = "1"
api_runtime._tick_round = real_round
api_runtime._tick_user = real_tick_user


print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
