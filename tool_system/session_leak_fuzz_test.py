#!/usr/bin/env python3
"""Concurrent session/user leak audit and fuzz for the rebar stack.

One server process, 2-5 users, interleaved turns: the shapes that can leak
between people are exercised together instead of one suite at a time.

  A  shared session store   the same session id from two users is two
                            conversations, even in one store file
  B  process state          controller cache and decision trace are per user
  C  concurrent HTTP turns  five users interleaved, same session id, same
                            tool, colliding idempotency keys: no answer,
                            trace, memory or record carries another's marker
  G  organisation workspace two members of one org, one session id: a member
                            cannot confirm another member's pending write
  H  proxy/cache headers    an authenticated answer is not cacheable by a
                            shared proxy (no-store), so a cache cannot hand
                            one user's body to the next
  M  MCP proxy sessions     one server-side session per workspace, pending
                            state per session, a reconnect starts a new one
  R  reload                 isolation survives a server restart
  F  residual files         no user's marker under another user's directory

Run: python3 tool_system/session_leak_fuzz_test.py [--seeds N] [--users N]
Hermetic: temp data root under TMPDIR, REBAR_TOTEM=0, no network.
Exit 0 = every gate held and no residual risk was found.
"""
import argparse
import http.client as http_client
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
if not os.environ.get("REBAR_MCP_HOME"):
    _sib = os.path.join(os.path.dirname(ROOT), "rebar-mcp")
    if os.path.isdir(_sib):
        os.environ["REBAR_MCP_HOME"] = _sib

os.environ["REBAR_TOTEM"] = "0"
BASE = tempfile.mkdtemp(prefix="rebar_leak_fuzz_")
DATA = os.path.join(BASE, "data")
os.makedirs(DATA, exist_ok=True)
SERVER_TMP = os.path.join(BASE, "server-tmp")
os.makedirs(SERVER_TMP, exist_ok=True)
os.environ.setdefault("REBAR_DATA_ROOT", DATA)
# One store file for every user on purpose: isolation must be the key and the
# owner filter, not a lucky directory layout.
os.environ["REBAR_SESSION_STORE"] = os.path.join(BASE, "shared",
                                                "session_context.json")
TOKENS = {"tok-a": "alice", "tok-b": "bob", "tok-c": "carol",
          "tok-d": "dave", "tok-e": "erin"}
os.environ["REBAR_API_KEYS"] = json.dumps(TOKENS)
os.environ["REBAR_ADMIN_USERS"] = "alice"

import api_views  # noqa: E402
import rebar_api  # noqa: E402
import session_context as sc  # noqa: E402
from trace_render import LAST_TRACE  # noqa: E402

USERS = ["alice", "bob", "carol", "dave", "erin"]
PASS = 0
FAILS = []
RISKS = []


def gate(name, cond, detail=""):
    global PASS
    if cond:
        PASS += 1
        print("PASS %s" % name, flush=True)
    else:
        FAILS.append(name)
        print("FAIL %s :: %s" % (name, str(detail)[:300]), flush=True)


def risk(name, detail=""):
    RISKS.append(name)
    print("RISK %s :: %s" % (name, str(detail)[:300]), flush=True)


def marker(user, n=0):
    """A unique, engine-safe token for one user and round."""
    return "LK%s%dQ" % (user.upper()[:5], n)


MARKERS = {u: [marker(u, i) for i in range(4)] for u in USERS}


def others(text, user):
    """Markers of other users that must never appear in `user`'s output."""
    return [m for u in USERS if u != user for m in MARKERS[u]
            if m in str(text)]


# --------------------------------------------------------------- A store
def store_gates():
    sc.STORE = os.environ["REBAR_SESSION_STORE"]
    sc._STORE_CACHE["key"] = None
    sc._STORE_CACHE["data"] = None
    sid = "shared-session-id"
    for u in USERS:
        sc.record_turn(sid, "my code is %s" % MARKERS[u][0], "noted",
                       user=u)
    for u in USERS:
        rows = sc.recent_rows(sid, user=u)
        text = json.dumps(rows)
        gate("A %s reads only her own turn under a shared session id" % u,
             MARKERS[u][0] in text and not others(text, u), text[:160])
    # A reader that names no user must not fall back to somebody's rows.
    nameless = json.dumps(sc.recent_rows(sid))
    gate("A a user-less read exposes no scoped rows",
         not any(m in nameless for u in USERS for m in MARKERS[u]),
         nameless[:160])
    # Concurrent appends to one store lose nothing and mix nothing.
    def write(u):
        for i in range(1, 4):
            sc.record_turn(sid, "turn %d from %s" % (i, u), "ok", user=u)
    threads = [threading.Thread(target=write, args=(u,)) for u in USERS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for u in USERS:
        text = json.dumps(sc.recent_rows(sid, limit=100, user=u))
        gate("A concurrent writes keep %s's rows separate" % u,
             not others(text, u), text[:120])


# ----------------------------------------------------- B controller/trace
def state_gates():
    api_views._CTL_CACHE.clear()
    ctls = {u: rebar_api.ctl(u) for u in USERS}
    gate("B every user has a distinct controller",
         len({id(c) for c in ctls.values()}) == len(USERS))
    gate("B every controller names its own workspace",
         all(ctls[u].data == os.path.join(os.environ["REBAR_DATA_ROOT"],
                                         "users", u) for u in USERS),
         {u: ctls[u].data for u in USERS})
    api_views._CTL_CACHE.clear()

    def write_trace(u):
        LAST_TRACE.set_user(u)
        LAST_TRACE["events"] = [{"step": "you", "text": MARKERS[u][0]}]
    threads = [threading.Thread(target=write_trace, args=(u,)) for u in USERS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for u in USERS:
        LAST_TRACE.set_user(u)
        text = json.dumps(LAST_TRACE.get("events"))
        gate("B %s's decision trace is her own" % u,
             MARKERS[u][0] in text and not others(text, u), text[:120])


# ---------------------------------------------------------- HTTP harness
def free_port():
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def _fastpath_env():
    lib = os.environ.get("REBAR_FASTPATH_LIB")
    if lib:
        return {"REBAR_FASTPATH_LIB": lib}
    cand = os.path.join(ROOT, "core-rs", "target", "release",
                        "librebar_core.so")
    return {"REBAR_FASTPATH_LIB": cand} if os.path.exists(cand) else {}


class Server:
    def __init__(self):
        self.port = free_port()
        self.proc = None
        self.log_path = os.path.join(BASE, "api.log")
        self._log = None

    def start(self):
        self._log = open(self.log_path, "ab")
        env = dict(os.environ)
        env.update({
            "REBAR_DATA_ROOT": DATA,
            "REBAR_API_PORT": str(self.port),
            "REBAR_API_KEYS": json.dumps(TOKENS),
            "REBAR_ADMIN_USERS": "alice",
            "REBAR_TOTEM": "0", "REBAR_TICK": "0", "REBAR_DECODER": "0",
            "REBAR_RATE_PER_MIN": "0", "REBAR_REQUEST_TIMEOUT": "60",
            "REBAR_SESSION_STORE": os.environ["REBAR_SESSION_STORE"],
            # The server's temp root is its own, so a leftover file there is
            # a real residual and not another task's scratch.
            "TMPDIR": SERVER_TMP,
        })
        env.update(_fastpath_env())
        self.proc = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "rebar_api.py")],
            env=env, stdout=self._log, stderr=subprocess.STDOUT, cwd=HERE)

    def wait_ready(self, seconds=90):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False
            try:
                if self.request("GET", "/healthz", timeout=2)[0] == 200:
                    return True
            except Exception:  # noqa: BLE001 - not up yet
                pass
            time.sleep(0.1)
        return False

    def request(self, method, path, body=None, headers=None, timeout=120):
        conn = http_client.HTTPConnection("127.0.0.1", self.port,
                                          timeout=timeout)
        data = None if body is None else (
            body if isinstance(body, bytes) else json.dumps(body).encode())
        try:
            conn.request(method, path, body=data, headers=headers or {})
            resp = conn.getresponse()
            return resp.status, resp.read(), dict(resp.getheaders())
        except Exception as exc:  # noqa: BLE001 - a dead socket is a result
            return 0, ("%s: %s" % (type(exc).__name__, exc)).encode(), {}
        finally:
            conn.close()

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if self._log is not None:
            self._log.close()
            self._log = None

    def restart(self):
        self.stop()
        self.start()
        return self.wait_ready()

    def log_text(self):
        try:
            with open(self.log_path, "rb") as fh:
                return fh.read().decode("utf-8", "replace")
        except OSError:
            return ""


def bearer(user):
    tok = next(t for t, u in TOKENS.items() if u == user)
    return {"Authorization": "Bearer %s" % tok}


def chat(srv, user, text, sid=None, org=None, idem=None, timeout=120):
    headers = dict(bearer(user))
    headers["Content-Type"] = "application/json"
    if sid:
        headers["X-Session-Id"] = sid
    if org:
        headers["X-Rebar-Org"] = org
    if idem:
        headers["Idempotency-Key"] = idem
    code, body, hdrs = srv.request(
        "POST", "/v1/chat/completions",
        {"model": "rebar", "messages": [{"role": "user", "content": text}]},
        headers, timeout=timeout)
    raw = body.decode("utf-8", "replace")
    content = ""
    try:
        content = json.loads(raw)["choices"][0]["message"]["content"]
    except Exception:  # noqa: BLE001 - a non-JSON body is the gate's detail
        pass
    return code, content, raw, hdrs


# ------------------------------------------------- C concurrent HTTP fuzz
ROUNDS = 3


def http_gates(srv):
    barrier = threading.Barrier(len(USERS))
    results = []

    def work(user):
        rnd = random.Random("seed:" + user)
        for i in range(ROUNDS):
            barrier.wait()
            m = MARKERS[user][i]
            tag = "%s%d" % (user, i)
            code, content, raw, _ = chat(
                srv, user, "Remember that my %s code is %s" % (tag, m),
                sid="leak-shared-session")
            results.append((user, "teach", code, raw))
            time.sleep(rnd.random() * 0.05)
            code, content, raw, _ = chat(
                srv, user, "what is my %s code" % tag,
                sid="leak-shared-session")
            results.append((user, "read", code, raw))
            # The same retry key from every user must replay only her own
            # answer (the key is scoped by user, not by process).
            code, content, raw, _ = chat(
                srv, user, "Remember that my retry code is %s" % m,
                sid="leak-shared-session", idem="shared-retry-key")
            results.append((user, "idem", code, raw))
            # The same tool for everyone, through the tool the sentence
            # names, then every per-user read route.
            code, content, raw, _ = chat(
                srv, user, "add %s to my shopping list" % m,
                sid="leak-shared-session")
            results.append((user, "tool", code, raw))
            for path in ("/v1/rebar/memory", "/v1/rebar/records",
                         "/v1/rebar/proactive/notifications",
                         "/v1/rebar/harness/caps", "/v1/rebar/me"):
                code, body, _ = srv.request("GET", path, headers=bearer(user))
                results.append((user, path, code,
                                body.decode("utf-8", "replace")))

    threads = [threading.Thread(target=work, args=(u,)) for u in USERS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    bad_status = [r for r in results
                  if r[1] in ("teach", "read", "idem", "tool") and r[2] != 200]
    gate("C every interleaved turn got an answer",
         not bad_status, bad_status[:2])
    leaks = []
    for user, what, code, raw in results:
        hit = others(raw, user)
        if hit:
            leaks.append((user, what, hit, str(raw)[:160]))
    gate("C no response carries another user's marker", not leaks,
         leaks[:3])
    me_leaks = []
    for user, what, code, raw in results:
        if what == "/v1/rebar/me" and code == 200:
            if user not in raw:
                me_leaks.append((user, raw[:120]))
            for u in USERS:
                if u != user and ('"user": "%s"' % u) in raw:
                    me_leaks.append((user, u, raw[:120]))
    gate("C /me names the caller and nobody else", not me_leaks, me_leaks[:3])

    # Explicit refusals: a member cannot read the operator directory or
    # forge a proxy identity, and the refusal carries no directory data.
    code, body, _ = srv.request("GET", "/v1/rebar/users", headers=bearer("bob"))
    text = body.decode("utf-8", "replace")
    gate("C a non-admin user directory read is refused",
         code == 403 and "alice" not in text, (code, text[:160]))
    code, body, _ = srv.request("GET", "/v1/rebar/users", headers=bearer("alice"))
    gate("C the operator may read the directory", code == 200, code)
    code, body, _ = srv.request(
        "GET", "/v1/rebar/records",
        headers={"X-Rebar-User": "bob"})
    gate("C an unproven proxy assertion is refused", code == 401, code)


# ------------------------------------------------ G organisation workspace
def org_gates(srv):
    code, body, _ = srv.request("POST", "/v1/rebar/orgs", {"name": "Leakco"},
                                bearer("alice"))
    gate("G the org is created", code == 200, (code, body[:160]))
    code, body, _ = srv.request("POST", "/v1/rebar/orgs/leakco/members",
                                {"user": "bob", "role": "member"},
                                bearer("alice"))
    gate("G bob joins the org", code == 200, (code, body[:160]))
    sid = "org-shared-session"

    def turn(user, text):
        return chat(srv, user, text, sid=sid, org="leakco")

    code, content, _raw, _ = turn("alice", "Remember that my sister is Maria")
    gate("G alice writes the org fact", code == 200 and "Maria" in content,
         (code, content[:160]))
    code, content, _raw, _ = turn("alice", "Remember that my sister is Ana")
    gate("G alice's re-teach asks to confirm", "confirm" in content.lower(),
         (code, content[:200]))
    code, content, _raw, _ = turn("bob", "confirm")
    gate("G bob cannot confirm alice's pending write",
         code == 200 and "updated" not in content.lower()
         and "Ana" not in content, (code, content[:200]))
    code, content, _raw, _ = turn("alice", "confirm")
    gate("G alice's own confirm applies", code == 200
         and "updated" in content.lower(), (code, content[:200]))
    code, content, _raw, _ = turn("alice", "what is my sister")
    gate("G the confirmed value is the one alice asked for",
         "Ana" in content, content[:160])

    # The organisation audit is an admin read: a plain member is refused,
    # and the refusal names no member's data.
    code, body, _ = srv.request("GET", "/v1/rebar/orgs/leakco/audit",
                                headers=bearer("bob"))
    text = body.decode("utf-8", "replace")
    gate("G a member cannot read the organisation audit",
         code in (401, 403) and "Maria" not in text, (code, text[:160]))
    code, body, _ = srv.request("GET", "/v1/rebar/orgs/leakco/audit",
                                headers=bearer("alice"))
    gate("G the owner can read the organisation audit", code == 200, code)


# ------------------------------------------------------ H proxy headers
def header_gates(srv):
    _code, _body, hdrs = srv.request("GET", "/v1/rebar/memory",
                                    headers=bearer("alice"))
    cc = hdrs.get("Cache-Control") or ""
    gate("H an authenticated read is not cacheable by a shared proxy",
         "no-store" in cc, hdrs)
    _code, _content, _body, hdrs = chat(srv, "alice", "hello")
    cc = hdrs.get("Cache-Control") or ""
    gate("H a chat answer is not cacheable", "no-store" in cc, hdrs)
    vary = hdrs.get("Vary") or ""
    gate("H the answer varies by the credentials that chose it",
         "Authorization" in vary or "no-store" in cc, vary)


# ------------------------------------------------------------- R reload
def reload_gates(srv):
    before = {}
    for u in USERS:
        code, content, raw, _ = chat(srv, u, "what is my %s0 code" % u,
                                    sid="leak-shared-session")
        before[u] = raw
        gate("R %s's answer before the reload is her own" % u,
             MARKERS[u][0] in raw and not others(raw, u), (code, raw[:160]))
    gate("R the server restarts on the same data root", srv.restart(),
         srv.log_text()[-500:])
    for u in USERS:
        code, content, raw, _ = chat(srv, u, "what is my %s0 code" % u,
                                    sid="leak-shared-session")
        gate("R %s's answer after the reload is unchanged and her own" % u,
             MARKERS[u][0] in raw and not others(raw, u), (code, raw[:160]))
    # Same session id, new process: the conversation is durable per user,
    # and one user's turn is still not the other's.
    code, content, raw, _ = chat(srv, "bob", "what is my alice0 code",
                                 sid="leak-shared-session")
    gate("R a reload does not merge shared session ids",
         MARKERS["alice"][0] not in raw, (code, raw[:160]))


# ---------------------------------------------------- M MCP proxy sessions
def mcp_gates():
    mcp_root = os.path.join(BASE, "mcp")
    os.makedirs(mcp_root, exist_ok=True)
    os.environ["REBAR_DATA_ROOT"] = mcp_root
    api_views._CTL_CACHE.clear()
    ctls = {u: rebar_api.ctl(u) for u in USERS}
    for u in USERS:
        ctls[u]._session()  # open the MCP session now, not on first turn
    sids = {u: ctls[u]._sid for u in USERS}
    gate("M every workspace has its own MCP session",
         len(set(sids.values())) == len(USERS), sids)
    gate("M every MCP session is bound to its own workspace",
         all(ctls[u].user == u for u in USERS),
         {u: ctls[u].user for u in USERS})

    def work(u):
        for i in range(2):
            ctls[u].handle("Remember that my mcp%d code is %s"
                           % (i, MARKERS[u][i]), session_id="mcp-shared")
    threads = [threading.Thread(target=work, args=(u,)) for u in USERS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for u in USERS:
        r = ctls[u].handle("what is my mcp0 code", session_id="mcp-shared")
        text = json.dumps(r, default=str)
        gate("M %s reads only her own MCP turn state" % u,
             MARKERS[u][0] in text and not others(text, u), text[:160])

    # Pending is per workspace and per session: two users with the same
    # session id still cannot confirm each other's write.
    ctls["alice"].handle("Remember that my sister is Maria",
                         session_id="mcp-shared")
    r = ctls["alice"].handle("Remember that my sister is Ana",
                            session_id="mcp-shared")
    gate("M alice's re-teach pends", r.get("status") == "pending_confirm",
         r.get("status"))
    r = ctls["bob"].handle("confirm", session_id="mcp-shared")
    gate("M bob cannot confirm alice's pending", r.get("status") == "abstain",
         r.get("reason", r.get("status")))
    gate("M bob's pending slot stays empty", ctls["bob"].pending is None,
         ctls["bob"].pending)
    r = ctls["alice"].handle("confirm", session_id="mcp-shared")
    gate("M alice's own confirm applies", r.get("status") == "done",
         r.get("status"))

    # Reconnect: a dropped cache entry reopens a new session; durable state
    # is still the same user's, and nobody else's.
    old = ctls["carol"]._sid
    api_views._CTL_CACHE.clear()
    fresh = rebar_api.ctl("carol")
    gate("M a reconnect opens a fresh MCP session", fresh._sid != old,
         (old, fresh._sid))
    r = fresh.handle("what is my mcp0 code", session_id="mcp-shared")
    text = json.dumps(r, default=str)
    gate("M the reconnected session keeps carol's own state",
         MARKERS["carol"][0] in text and not others(text, "carol"),
         text[:160])
    api_views._CTL_CACHE.clear()


# ------------------------------------------------------ F residual files
def residual_gates():
    leaked = []
    users_root = os.path.join(DATA, "users")
    for u in USERS:
        d = os.path.join(users_root, u)
        for root, _dirs, files in os.walk(d):
            for f in files:
                p = os.path.join(root, f)
                try:
                    with open(p, encoding="utf-8", errors="replace") as fh:
                        text = fh.read()
                except OSError:
                    continue
                hit = others(text, u)
                if hit:
                    leaked.append((u, p, hit))
    gate("F no user's marker is stored under another user's directory",
         not leaked, leaked[:3])
    temp_leaks = []
    for root, _dirs, files in os.walk(SERVER_TMP):
        for f in files:
            p = os.path.join(root, f)
            try:
                with open(p, encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            for u in USERS:
                if any(m in text for m in MARKERS[u]):
                    temp_leaks.append((p, u))
    gate("F no user's marker is left in the server's shared temp root",
         not temp_leaks, temp_leaks[:3])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1,
                    help="repeat the concurrent phase this many times")
    args = ap.parse_args(argv)
    global ROUNDS
    ROUNDS = max(1, args.seeds)

    store_gates()
    state_gates()
    srv = Server()
    srv.start()
    if not srv.wait_ready():
        print("FAIL server did not start")
        print(srv.log_text()[-2000:])
        return 1
    try:
        http_gates(srv)
        org_gates(srv)
        header_gates(srv)
        reload_gates(srv)
    finally:
        srv.stop()
    mcp_gates()
    residual_gates()
    print("\n%d passed, %d failed, %d residual risk(s)"
          % (PASS, len(FAILS), len(RISKS)))
    if FAILS:
        print("FAILED: " + ", ".join(FAILS))
        return 1
    print("SESSION-LEAK-FUZZ-OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
