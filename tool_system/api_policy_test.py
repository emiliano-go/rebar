#!/usr/bin/env python3
"""Management routes obey the access policy, and user URLs cannot SSRF.

A real rebar-api process on a throwaway data root and port, because the
subject is the wiring between the HTTP surface and the policy the engine
loads. Two deployments are compared:

  1. a policy that denies admin:* - every management route answers 403 and
     none of them reaches a spawn or a socket;
  2. no policy - the documented single-user default is unchanged, while a
     user-supplied URL pointing at the host itself is still refused by the
     outbound guard.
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
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
PY = sys.executable
KEY = "probe-key"
TMP = tempfile.mkdtemp(prefix="rebar_api_policy_", dir=os.environ.get("TMPDIR") or None)

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:180]))
    if not cond:
        fails += 1


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http(port, method, path, body=None, headers=None, timeout=30):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path),
                                 data=data, method=method)
    req.add_header("Authorization", "Bearer " + KEY)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers or {})
    except Exception as exc:
        return 0, str(exc).encode(), {}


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
            code, _b, _h = http(self.port, "GET", "/healthz", timeout=2)
            if code == 200:
                return True
            time.sleep(0.1)
        return False

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self._fh.close()


policy_file = os.path.join(TMP, "policy.json")
with open(policy_file, "w") as fh:
    json.dump({"*": {"deny": ["admin:*"],
                     "hide": {"shopping": ["bread"]}}}, fh)

gated = Server("gated", REBAR_POLICY_FILE=policy_file)
try:
    from core_py import sqlite_store
    _udir = os.path.join(gated.root, "users", "default")
    os.makedirs(_udir, exist_ok=True)
    sqlite_store.save_records(_udir, "shopping", [
        {"id": "s1", "item": "milk", "qty": 1, "bought": False},
        {"id": "s2", "item": "bread", "qty": 1, "bought": False}])
    gate("gated server starts", gated.ready())
    code, body, _ = http(gated.port, "POST", "/v1/rebar/connections/test", {
        "serverConfig": {"transport": "stdio", "command": "/bin/true"},
        "tool": "probe"})
    gate("connections/test is denied by admin policy", code == 403,
         (code, body[:160]))
    code, body, _ = http(gated.port, "POST", "/v1/rebar/canvas/connect", {
        "baseUrl": "http://127.0.0.1:1", "token": "t"})
    gate("canvas/connect is denied by admin policy", code == 403,
         (code, body[:160]))
    code, body, _ = http(gated.port, "POST", "/v1/rebar/proactive/tick", {})
    gate("proactive/tick is denied by admin policy", code == 403,
         (code, body[:160]))
    code, body, _ = http(gated.port, "GET", "/v1/rebar/mcp/profile")
    gate("the matching read route still answers", code == 200,
         (code, body[:160]))
    code, body, _ = http(gated.port, "GET", "/v1/rebar/records")
    gate("the records panel applies the policy's read filter",
         code == 200 and b"bread" not in body and b"milk" in body,
         (code, body[:200]))
finally:
    gated.stop()

# One workspace user is the operator here, named explicitly: the admin
# surface is no longer open just because CHAT_USER is the only user.
open_srv = Server("open", REBAR_ADMIN_USERS="default")
try:
    gate("open server starts", open_srv.ready())
    code, body, _ = http(open_srv.port, "POST",
                         "/v1/rebar/connections/test", {
                             "serverConfig": {"transport": "stdio",
                                              "command": ""},
                             "tool": "probe"})
    gate("no policy: the route still validates instead of 403",
         code == 400 and b"command is required" in body, (code, body[:160]))
    code, body, _ = http(open_srv.port, "POST", "/v1/rebar/canvas/connect", {
        "baseUrl": "http://127.0.0.1:1", "token": "t"})
    gate("a loopback URL is refused by the outbound guard",
         code == 400 and (b"refusing" in body or b"private" in body),
         (code, body[:200]))
    exports = os.path.join(open_srv.root, "users", "default", "exports")
    os.makedirs(exports, exist_ok=True)
    secret = os.path.join(TMP, "download_secret.txt")
    with open(secret, "w") as fh:
        fh.write("SECRET-DOWNLOAD\n")
    os.symlink(secret, os.path.join(exports, "evil.csv"))
    with open(os.path.join(exports, "good.csv"), "w") as fh:
        fh.write("a,b\n1,2\n")
    code, body, _ = http(open_srv.port, "GET",
                         "/ui/download?file=evil.csv")
    gate("a symlinked export is not downloadable",
         code == 404 and b"SECRET" not in body, (code, body[:120]))
    code, body, _ = http(open_srv.port, "GET",
                         "/ui/download?file=good.csv")
    gate("a real export is downloadable", code == 200 and b"1,2" in body,
         (code, body[:120]))
finally:
    open_srv.stop()

# No key is not an identity: the same loopback caller is refused unless the
# single-user local mode was asked for explicitly.
closed = Server("closed", REBAR_API_KEY="")
try:
    gate("keyless server starts", closed.ready())
    code, body, _ = http(closed.port, "GET", "/v1/rebar/records")
    gate("keyless caller is refused by default", code == 401,
         (code, body[:160]))
    gate("the refusal names the missing configuration",
         b"no API key is configured" in body, body[:200])
finally:
    closed.stop()

anon = Server("anon", REBAR_API_KEY="", REBAR_ALLOW_ANONYMOUS="1")
try:
    gate("anonymous server starts", anon.ready())
    code, body, _ = http(anon.port, "GET", "/v1/rebar/records")
    gate("anonymous loopback use is an explicit opt-in", code == 200,
         (code, body[:160]))
finally:
    anon.stop()

print("API-POLICY %s" % ("OK" if not fails else "FAILED %d" % fails))
sys.exit(1 if fails else 0)
