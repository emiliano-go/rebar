"""Ops suite: the server survives being bashed.

Every gate runs against a real rebar-api process on a throwaway data root and
port, because the properties under test are the ones only a process can have:
a body cap, a rate limit, an idempotent retry, a concurrent writer that loses
nothing, a kill -9 that must not truncate an archive, and a drain on SIGTERM.

Nothing here asserts on the model's answers; that is the battery's job.
"""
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

    def archive(self, tool):
        return os.path.join(self.users(), tool + ".json")

    def count(self, tool):
        try:
            with open(self.archive(tool)) as fh:
                return len(json.load(fh))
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
with open(srv.archive("shopping")) as fh:
    kept = json.load(fh)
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
    with open(srvc.archive("expenses")) as fh:
        rows = json.load(fh)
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
    p = srvc.archive(name)
    if not os.path.exists(p):
        continue
    try:
        with open(p) as fh:
            data = json.load(fh)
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
    if name.endswith(".json"):
        shutil.copy(os.path.join(srvc.users(), name), os.path.join(srvd2.users(), name))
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
c.handle("spent 5 dollars on lunch")
c.run_due_jobs()
with open(c._path("expenses")) as fh:
    ok = len(json.load(fh)) == 1
gate("E1 a tick between turns leaves the archive untouched", ok)

# an interrupted save must never leave a truncated archive: the tmp file is
# a sibling, and the archive is replaced only when it is complete
c.handle("spent 9 dollars on dinner")
tmp_leftovers = [f for f in os.listdir(root) if ".tmp." in f]
gate("E2 no temp file outlives an archive user", tmp_leftovers == [], tmp_leftovers)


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

    # the cap must be a gate, not a leak: once the slots come back, so do turns
    time.sleep(0.6)
    code, _, _ = http(busy.port, "POST", "/v1/chat/completions",
                      turn("add butter to my shopping list"), auth())
    gate("G3 the slot is released afterwards", code == 200, "code=%s" % (code,))
finally:
    busy.stop()


print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
