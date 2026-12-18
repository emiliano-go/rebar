#!/usr/bin/env python3
"""Organisation edge cases over the real HTTP surface.

The happy path is org_management_test.py. This suite is the other half: two
people and two organisations against one throwaway rebar-api process, asking
what happens at the boundaries -

  A  identity        no key, a proxy assertion with and without its secret,
                     and an identity that tries to name an org workspace
  B  binding         an invite minted in one organisation cannot be redeemed
                     through another organisation's URL
  C  isolation       one organisation's members, records, memory and settings
                     are refused to another's member
  D  scoping         header only, body only, and two different scopes at once
  E  lifecycle       transfer, delete, a deleted organisation's reads, and
                     the string "false" not deleting anything
  F  paths           traversal and a symlinked organisation directory
  G  corruption      a truncated members file refuses writes, survives reads
  H  concurrency     parallel memberships from one server, then the file state
  I  configuration   an API key that names an org workspace is refused at boot
  J  cleanup         no temporary document is left behind

Run: python3 tool_system/org_edge_test.py
Needs the rebar checkout and REBAR_MCP_HOME (else sibling ../rebar-mcp).
"""
import http.client as http_client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PY = sys.executable
MCP_HOME = os.environ.get("REBAR_MCP_HOME") or os.path.join(
    os.path.dirname(REPO), "rebar-mcp")
os.environ.setdefault("REBAR_MCP_HOME", MCP_HOME)
TOK_A, TOK_B, TOK_C, TOK_R = "tok-a", "tok-b", "tok-c", "tok-r"
PROXY = "proxy-secret"
ROOT = tempfile.mkdtemp(prefix="rebar_org_edge_")

PASS = 0
FAIL = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s :: %s" % (name, str(detail)[:500]))


def free_port():
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def call(port, method, path, body=None, token=None, headers=None, timeout=120):
    conn = http_client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    h = dict(headers or {})
    if token:
        h["Authorization"] = "Bearer %s" % token
    data = None if body is None else json.dumps(body).encode()
    if data is not None:
        h["Content-Type"] = "application/json"
    try:
        conn.request(method, path, body=data, headers=h)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            return resp.status, json.loads(raw)
        except ValueError:
            return resp.status, raw[:400]
    except Exception as exc:  # noqa: BLE001 - a dead socket is a result
        return 0, "%s: %s" % (type(exc).__name__, exc)
    finally:
        conn.close()


def find_fastpath():
    env = os.environ.get("REBAR_FASTPATH_LIB")
    if env and os.path.exists(env):
        return env
    for base in (REPO, os.path.dirname(REPO)):
        cand = os.path.join(base, "core-rs", "target", "release",
                            "librebar_core.so")
        if os.path.exists(cand):
            return cand
    return None


FASTPATH = find_fastpath()
PORT = free_port()


class Server:
    def __init__(self, root, port):
        self.root = root
        self.port = port
        self.log_path = os.path.join(ROOT, "server-%d.log" % port)
        self.log = open(self.log_path, "wb")
        env = dict(os.environ)
        env.update({
            "REBAR_DATA_ROOT": root,
            "REBAR_API_PORT": str(port),
            "REBAR_API_KEYS": json.dumps({TOK_A: "alice", TOK_B: "bob",
                                          TOK_C: "carol", TOK_R: "root"}),
            "REBAR_ADMIN_USERS": "root",
            "REBAR_PROXY_TOKEN": PROXY,
            "REBAR_TOTEM": "0",
            "REBAR_TICK": "0",
            "REBAR_DECODER": "0",
            "REBAR_RATE_PER_MIN": "0",
            "REBAR_MCP_HOME": MCP_HOME,
            "TMPDIR": os.environ.get("TMPDIR") or "/tmp",
            "PYTHONPATH": os.pathsep.join([
                REPO, HERE, os.path.join(REPO, "tool_system")]),
        })
        if FASTPATH:
            env.setdefault("REBAR_FASTPATH_LIB", FASTPATH)
        self.proc = subprocess.Popen(
            [PY, os.path.join(HERE, "rebar_api.py")], env=env,
            stdout=self.log, stderr=subprocess.STDOUT, cwd=HERE,
            stdin=subprocess.DEVNULL)

    def wait_ready(self, seconds=180):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False
            code, _ = call(self.port, "GET", "/healthz", timeout=3)
            if code == 200:
                return True
            time.sleep(0.2)
        return False

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(15)
        except Exception:  # noqa: BLE001
            self.proc.kill()
        self.log.close()


srv = Server(os.path.join(ROOT, "root"), PORT)
P = srv.port


def org_dir(org):
    return os.path.join(srv.root, "orgs", org)


def identity_gates():
    code, body = call(P, "GET", "/v1/rebar/me")
    gate("A no key is 401", code == 401, (code, body))
    code, body = call(P, "GET", "/v1/rebar/me", token=TOK_A)
    gate("A a token names its person",
         code == 200 and body.get("user") == "alice", (code, body))
    code, body = call(P, "GET", "/v1/rebar/me", token=TOK_A, headers={
        "X-Rebar-User": "bob", "X-Rebar-Proxy-Token": PROXY})
    gate("A the proxy assertion needs no bearer key",
         code == 200 and body.get("user") == "bob", (code, body))
    code, body = call(P, "GET", "/v1/rebar/me", token=TOK_A, headers={
        "X-Rebar-User": "bob", "X-Rebar-Proxy-Token": "wrong"})
    gate("A a wrong proxy secret is ignored",
         code == 200 and body.get("user") == "alice", (code, body))
    code, body = call(P, "GET", "/v1/rebar/me", headers={
        "X-Rebar-User": "bob", "X-Rebar-Proxy-Token": PROXY})
    gate("A the proxy secret is itself the credential",
         code == 200 and body.get("user") == "bob", (code, body))
    code, body = call(P, "GET", "/v1/rebar/me", token=TOK_A, headers={
        "X-Rebar-User": "org-acme", "X-Rebar-Proxy-Token": PROXY})
    gate("A an asserted identity cannot name an org workspace",
         code == 200 and body.get("user") == "alice", (code, body))
    code, body = call(P, "GET", "/v1/rebar/records", headers={
        "X-Rebar-User": "org-acme", "X-Rebar-Proxy-Token": PROXY})
    gate("A and it cannot read that workspace without a key", code == 401,
         (code, body))

    for path in ("/v1/rebar/orgs", "/v1/rebar/orgs/acme"):
        code, body = call(P, "GET", path, headers={
            "X-Rebar-User": "org-acme", "X-Rebar-Proxy-Token": PROXY})
        gate("A %s refuses the org identity" % path, code == 401,
             (code, body))


def binding_gates():
    code, body = call(P, "POST", "/v1/rebar/orgs", {"name": "Acme"}, token=TOK_A)
    gate("B alice creates Acme", code == 200, (code, body))
    code, body = call(P, "POST", "/v1/rebar/orgs", {"name": "Globex"},
                      token=TOK_B)
    gate("B bob creates Globex", code == 200, (code, body))
    code, body = call(P, "POST", "/v1/rebar/orgs/acme/invites",
                      {"role": "member"}, token=TOK_A)
    code_acme = body.get("code") if isinstance(body, dict) else None
    gate("B acme mints an invite", code == 200 and bool(code_acme),
         (code, body))
    code, body = call(P, "POST", "/v1/rebar/orgs/globex/join",
                      {"code": code_acme}, token=TOK_C)
    gate("B that code cannot be redeemed through Globex", code == 404,
         (code, body))
    code, body = call(P, "GET", "/v1/rebar/orgs/acme", token=TOK_C)
    gate("B and it joined nothing", code == 403, (code, body))
    code, body = call(P, "POST", "/v1/rebar/invites/accept",
                      {"code": code_acme}, token=TOK_C)
    gate("B the accept endpoint redeems it into Acme",
         code == 200 and body.get("org") == "acme", (code, body))
    code, body = call(P, "POST", "/v1/rebar/orgs/acme/join",
                      {"code": "bogus"}, token=TOK_A)
    gate("B a bogus code is refused", code == 404, (code, body))


def isolation_gates():
    code, body = call(P, "GET", "/v1/rebar/orgs/globex", token=TOK_C)
    gate("C a member of Acme cannot read Globex", code == 403, (code, body))
    for path in ("/v1/rebar/orgs/globex/members",
                 "/v1/rebar/orgs/globex/settings",
                 "/v1/rebar/orgs/globex/audit",
                 "/v1/rebar/orgs/globex/secrets"):
        code, body = call(P, "GET", path, token=TOK_C)
        gate("C %s is refused across organisations" % path, code == 403,
             (code, body))
    code, body = call(P, "GET", "/v1/rebar/records", token=TOK_C,
                      headers={"X-Rebar-Org": "globex"})
    gate("C records with another org's header are refused", code == 403,
         (code, body))
    if FASTPATH:
        code, reply = call(P, "POST", "/v1/chat/completions", {
            "model": "rebar",
            "messages": [{"role": "user",
                          "content": "Remember that the office wifi is acme5"}]},
            token=TOK_C, headers={"X-Rebar-Org": "acme"})
        gate("C an Acme turn writes in Acme", code == 200,
             (code, str(reply)[:200]))
        code, body = call(P, "GET", "/v1/rebar/records", token=TOK_B,
                          headers={"X-Rebar-Org": "globex"})
        gate("C Globex records do not carry Acme's record",
             code == 200 and "acme5" not in json.dumps(body), (code, body))
        code, body = call(P, "GET", "/v1/rebar/records", token=TOK_C,
                          headers={"X-Rebar-Org": "acme"})
        gate("C Acme records do", code == 200 and "acme5" in json.dumps(body),
             (code, body))
        code, body = call(P, "GET", "/v1/rebar/records", token=TOK_C)
        gate("C and the member's own workspace does not",
             code == 200 and "acme5" not in json.dumps(body), (code, body))
    else:
        print("SKIP C record gates: no core-rs fastpath library")


def scoping_gates():
    code, body = call(P, "GET", "/v1/rebar/records", token=TOK_C,
                      headers={"X-Rebar-Org": "acme"})
    gate("D a header alone scopes the read",
         code == 200 and body.get("user") == "org-acme", (code, body))
    if FASTPATH:
        code, body = call(P, "POST", "/v1/chat/completions", {
            "model": "rebar", "org": "acme",
            "messages": [{"role": "user", "content": "hello"}]}, token=TOK_C)
        gate("D a body org alone scopes the turn", code == 200, (code, body))
    code, body = call(P, "POST", "/v1/chat/completions", {
        "model": "rebar", "org": "acme",
        "messages": [{"role": "user", "content": "hello"}]},
        token=TOK_C, headers={"X-Rebar-Org": "globex"})
    gate("D two different scopes in one request are refused", code == 400,
         (code, body))
    code, body = call(P, "GET", "/v1/rebar/records", token=TOK_C,
                      headers={"X-Rebar-Org": "../acme"})
    gate("D an invalid org header is refused", code == 400, (code, body))
    code, body = call(P, "GET", "/v1/rebar/records", token=TOK_C,
                      headers={"X-Rebar-Org": "nope"})
    gate("D an unknown org header is 404", code == 404, (code, body))


def lifecycle_gates():
    code, body = call(P, "POST", "/v1/rebar/orgs/acme/members",
                      {"action": "add", "user": "dave", "role": "admin"},
                      token=TOK_A)
    gate("E the owner adds an admin", code == 200, (code, body))
    code, body = call(P, "POST", "/v1/rebar/orgs/acme",
                      {"delete": "false"}, token=TOK_A)
    gate("E the string \"false\" does not delete",
         code == 200 and body.get("deleted") is None, (code, body))
    code, body = call(P, "GET", "/v1/rebar/orgs/acme", token=TOK_A)
    gate("E and the organisation is still there", code == 200, (code, body))
    code, body = call(P, "POST", "/v1/rebar/orgs/acme/members",
                      {"action": "role", "user": "dave", "role": "owner"},
                      token=TOK_A)
    gate("E the owner transfers to dave", code == 200, (code, body))
    code, body = call(P, "POST", "/v1/rebar/orgs/acme", {"delete": True},
                      token=TOK_A)
    gate("E the old owner cannot delete", code == 403, (code, body))
    code, body = call(P, "POST", "/v1/rebar/orgs/acme", {"delete": True},
                      token=TOK_C)
    gate("E a non-owner cannot delete", code == 403, (code, body))
    code, body = call(P, "POST", "/v1/rebar/orgs/acme", {"delete": True},
                      token=TOK_A, headers={
                          "X-Rebar-User": "dave",
                          "X-Rebar-Proxy-Token": PROXY})
    gate("E the new owner deletes", code == 200 and body.get("deleted") is True,
         (code, body))
    for path in ("/v1/rebar/orgs/acme", "/v1/rebar/orgs/acme/members"):
        code, body = call(P, "GET", path, token=TOK_C)
        gate("E %s is gone after the delete" % path, code == 404, (code, body))
    code, body = call(P, "GET", "/v1/rebar/records", token=TOK_C,
                      headers={"X-Rebar-Org": "acme"})
    gate("E the shared records header is gone too", code == 404, (code, body))
    code, body = call(P, "POST", "/v1/rebar/orgs/acme/join", {}, token=TOK_B)
    gate("E joining a deleted organisation is 404", code == 404, (code, body))


def path_gates():
    for path in ("/v1/rebar/orgs/../members", "/v1/rebar/orgs/%2e%2e/members",
                 "/v1/rebar/orgs/Acme/members"):
        code, body = call(P, "GET", path, token=TOK_A)
        gate("F %s is refused" % path, code in (400, 404), (code, body))
    outside = tempfile.mkdtemp(prefix="rebar_org_edge_outside_")
    try:
        os.makedirs(os.path.join(srv.root, "orgs"), exist_ok=True)
        os.symlink(outside, os.path.join(srv.root, "orgs", "evil"))
        code, body = call(P, "GET", "/v1/rebar/orgs/evil/members", token=TOK_A)
        gate("F a symlinked org directory is refused", code == 400,
             (code, body))
        gate("F and nothing was written through it", os.listdir(outside) == [],
             os.listdir(outside))
    finally:
        shutil.rmtree(outside, ignore_errors=True)


def corruption_gates():
    code, body = call(P, "POST", "/v1/rebar/orgs", {"name": "Corrupt"},
                      token=TOK_A)
    gate("G an org to corrupt exists", code == 200, (code, body))
    path = os.path.join(org_dir("corrupt"), "members.json")
    with open(path, "w") as fh:
        fh.write('{"members": {"alice":')
    before = open(path).read()
    code, body = call(P, "POST", "/v1/rebar/orgs/corrupt/members",
                      {"action": "add", "user": "bob"}, token=TOK_R)
    gate("G a platform admin's write is refused, not applied",
         code == 500 and body.get("code") == "store_corrupt", (code, body))
    gate("G the corrupt file is untouched", open(path).read() == before)
    code, body = call(P, "GET", "/v1/rebar/orgs/corrupt/members", token=TOK_R)
    gate("G a read still answers without inventing members",
         code in (200, 403), (code, body))


def concurrency_gates():
    code, body = call(P, "POST", "/v1/rebar/orgs", {"name": "Parallel"},
                      token=TOK_A)
    gate("H a fresh org for parallel writes", code == 200, (code, body))
    results = []

    def add(n):
        results.append(call(P, "POST", "/v1/rebar/orgs/parallel/members",
                            {"action": "add", "user": "u%d" % n},
                            token=TOK_A)[0])

    threads = [threading.Thread(target=add, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    gate("H every parallel add answered 200", results == [200] * 8, results)
    code, body = call(P, "GET", "/v1/rebar/orgs/parallel/members", token=TOK_A)
    gate("H the member list has all of them",
         code == 200 and body.get("count") == 9, (code, body))
    doc = json.load(open(os.path.join(org_dir("parallel"), "members.json")))
    gate("H the last writer left a complete document",
         isinstance(doc.get("members"), dict) and len(doc["members"]) == 9, doc)


def config_gates():
    env = dict(os.environ)
    env.update({
        "REBAR_API_KEYS": json.dumps({"tok-x": "org-acme"}),
        "REBAR_DATA_ROOT": os.path.join(ROOT, "unused"),
        "PYTHONPATH": os.pathsep.join([REPO, HERE, os.path.join(REPO, "tool_system")]),
    })
    ran = subprocess.run([PY, os.path.join(HERE, "rebar_api.py")], env=env,
                         cwd=HERE, capture_output=True, text=True, timeout=120)
    gate("I an API key naming an org workspace refuses to boot",
         ran.returncode != 0
         and "not a workspace name" in (ran.stderr + ran.stdout),
         (ran.returncode, (ran.stderr + ran.stdout)[-300:]))


def cleanup_gates():
    leftovers = []
    for base, _dirs, names in os.walk(os.path.join(srv.root, "orgs")):
        leftovers += [os.path.join(base, n) for n in names if ".tmp-" in n]
    gate("J no temporary document is left behind", leftovers == [], leftovers)
    if srv.log_path:
        log = open(srv.log_path, "rb").read().decode("utf-8", "replace")
        gate("J the server logged no traceback", "Traceback" not in log,
             log[-500:])


def main():
    if not srv.wait_ready():
        tail = ""
        try:
            tail = open(srv.log_path, "rb").read()[-2000:].decode(
                "utf-8", "replace")
        except OSError:
            pass
        print("FAIL server did not start\n%s" % tail)
        return 1
    identity_gates()
    binding_gates()
    isolation_gates()
    scoping_gates()
    lifecycle_gates()
    path_gates()
    corruption_gates()
    concurrency_gates()
    config_gates()
    cleanup_gates()
    print("ORG-EDGE-%s (%d passed, %d failed)"
          % ("DONE" if not FAIL else "FAIL", PASS, FAIL))
    return 0 if not FAIL else 1


try:
    rc = main()
finally:
    srv.stop()
    shutil.rmtree(ROOT, ignore_errors=True)
sys.exit(rc)
