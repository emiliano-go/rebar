#!/usr/bin/env python3
"""Multi-user and organisation security of the HTTP/API surface.

The MCP boundary is proved in rebar-mcp's
tests/test_multiuser_org_security.py. This suite proves the layer above it:
who a request is, which workspace it reaches, and what a shared process
must never hand from one person to another.

  A  identity            bearer keys, the proxy assertion and its secret,
                         path-shaped claims, anonymous opt-in
  B  default policy      a multi-user identity gets a workspace path policy
                         even when no REBAR_POLICY is configured
  C  memory ownership    a legacy mirror row is hidden in a multi-user root
                         even though the proxied controller cannot report
                         its root
  D  session context     per-workspace files are collision free and a shared
                         session id is two conversations
  E  key configuration   a token map naming a path-shaped user fails closed
  F  HTTP live           caps are per user, records are per user, a download
                         cannot leave the caller's exports
  G  turn isolation      one user's taught value never reaches another

Run: python3 tool_system/multiuser_org_api_test.py
Needs rebar-mcp: REBAR_MCP_HOME or the sibling checkout.
Hermetic: temp data root under TMPDIR, REBAR_TOTEM=0, no network.
"""
import http.client as http_client
import json
import os
import socket
import subprocess
import sys
import tempfile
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
os.environ.pop("REBAR_POLICY", None)
os.environ.pop("REBAR_POLICY_FILE", None)
BASE = tempfile.mkdtemp(prefix="rebar_mu_org_api_")
DATA = os.path.join(BASE, "data")
os.makedirs(DATA, exist_ok=True)
os.environ["REBAR_DATA_ROOT"] = DATA
os.environ["REBAR_CHAT_USER"] = "default"

import api_views  # noqa: E402
import rebar_api  # noqa: E402
import session_context as sc  # noqa: E402
from rebartools import tool_ctl as _tool_ctl  # noqa: E402

FAILS = []
RISKS = []


def gate(name, cond, detail=""):
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:170]),
          flush=True)
    if not cond:
        FAILS.append(name)


def risk(name, detail=""):
    print("RISK %s %s" % (name, str(detail)[:170]), flush=True)
    RISKS.append(name)


# --------------------------------------------------------------- A identity
class _FakeHandler:
    def __init__(self, headers):
        self.headers = headers
        self._req_user = None
        self._principal = None
        self.client_address = ("127.0.0.1", 4242)

    _authorized = rebar_api.Handler._authorized
    _auth_user = rebar_api.Handler._auth_user
    _is_admin = rebar_api.Handler._is_admin
    _client_ip = rebar_api.Handler._client_ip
    _set_principal = rebar_api.Handler._set_principal
    _audit = rebar_api.Handler._audit


def identity_gates():
    saved = {k: getattr(rebar_api, k) for k in
             ("API_KEY", "API_KEYS", "PROXY_TOKEN", "ALLOW_ANONYMOUS",
              "ADMIN_USERS")}
    try:
        rebar_api.API_KEY = ""
        rebar_api.API_KEYS = {"tok-alice": "alice", "tok-bob": "bob"}
        rebar_api.PROXY_TOKEN = "proxy-secret"
        rebar_api.ALLOW_ANONYMOUS = False

        h = _FakeHandler({"Authorization": "Bearer tok-alice"})
        gate("A a bearer key is accepted and binds its own user",
             h._authorized() and h._auth_user() == "alice", h._auth_user())
        h = _FakeHandler({"Authorization": "Bearer nope"})
        gate("A an unknown bearer key is refused", not h._authorized())
        h = _FakeHandler({"X-Rebar-User": "bob"})
        gate("A X-Rebar-User alone claims nothing", not h._authorized())
        h = _FakeHandler({"X-Rebar-User": "bob",
                          "X-Rebar-Proxy-Token": "wrong"})
        gate("A a wrong proxy secret claims nothing", not h._authorized())
        h = _FakeHandler({"X-Rebar-User": "bob",
                          "X-Rebar-Proxy-Token": "proxy-secret"})
        gate("A a proven proxy assertion names the browser user",
             h._authorized() and h._auth_user() == "bob", h._auth_user())
        h = _FakeHandler({"X-Rebar-User": "../bob",
                          "X-Rebar-Proxy-Token": "proxy-secret"})
        gate("A a path-shaped asserted user is refused",
             not h._authorized(), h._auth_user())
        h = _FakeHandler({"Authorization": "Bearer \u00e9"})
        gate("A a non-ASCII header is a refusal, not a crash",
             not h._authorized())

        rebar_api.API_KEYS = {}
        rebar_api.PROXY_TOKEN = ""
        h = _FakeHandler({})
        gate("A no key and no anonymous switch refuses", not h._authorized())
        rebar_api.ALLOW_ANONYMOUS = True
        h = _FakeHandler({})
        gate("A anonymous use is an explicit opt-in named by CHAT_USER",
             h._authorized() and h._auth_user() == rebar_api.CHAT_USER)
        h = _FakeHandler({"X-Rebar-User": "bob"})
        gate("A an unproven assertion never becomes anonymous",
             not h._authorized())
        gate("A a single-user local install keeps its owner as operator",
             rebar_api._operator_users(
                 env={"REBAR_ADMIN_USERS": "",
                      "REBAR_DATA_ROOT": "/tmp/rebar-single-user-empty"})
             == {rebar_api.CHAT_USER},
             rebar_api._operator_users(
                 env={"REBAR_ADMIN_USERS": "",
                      "REBAR_DATA_ROOT": "/tmp/rebar-single-user-empty"}))
        gate("A a multi-user deployment grants no implicit operator",
             rebar_api._operator_users(
                 env={"REBAR_ADMIN_USERS": "",
                      "REBAR_MULTI_TENANT": "1"}) == set(),
             rebar_api._operator_users(
                 env={"REBAR_ADMIN_USERS": "",
                      "REBAR_MULTI_TENANT": "1"}))
        gate("A an explicit operator list is the whole answer",
             rebar_api._operator_users(
                 env={"REBAR_ADMIN_USERS": "root",
                      "REBAR_MULTI_TENANT": "1"}) == {"root"})
    finally:
        for k, v in saved.items():
            setattr(rebar_api, k, v)


# ----------------------------------------------------------- B default policy
class _FakeCtl:
    seen = []

    def __init__(self, **kwargs):
        _FakeCtl.seen.append(kwargs)


def policy_gates():
    saved = {k: getattr(rebar_api, k) for k in
             ("API_KEYS", "PROXY_TOKEN", "CHAT_USER")}
    saved_cls = _tool_ctl.ToolCtl
    api_views._CTL_CACHE.clear()
    try:
        _tool_ctl.ToolCtl = _FakeCtl
        for label, keys, proxy, user in (
                ("proxy-asserted identity", {}, "proxy-secret", "alice"),
                ("bearer key map", {"t": "alice"}, "", "alice"),
                ("a named user with no key", {}, "", "alice")):
            rebar_api.API_KEYS = keys
            rebar_api.PROXY_TOKEN = proxy
            rebar_api.CHAT_USER = "default"
            _FakeCtl.seen.clear()
            api_views._new_ctl(user)
            pol = _FakeCtl.seen[0].get("policy")
            own = os.path.join(DATA, "users", user, "facts.json")
            other = os.path.join(DATA, "users", "bob", "facts.json")
            gate("B %s gets a workspace path policy" % label,
                 pol is not None and pol.allowed(user, {
                     "tool": "docs", "action": "ingest", "path": own})[0]
                 and not pol.allowed(user, {
                     "tool": "docs", "action": "ingest", "path": other})[0],
                 (type(pol).__name__ if pol else None,
                  pol.allowed(user, {"tool": "docs", "action": "ingest",
                                     "path": other}) if pol else None))
        rebar_api.API_KEYS = {}
        rebar_api.PROXY_TOKEN = ""
        rebar_api.CHAT_USER = "default"
        _FakeCtl.seen.clear()
        api_views._new_ctl("default")
        gate("B the single local workspace keeps the open default",
             _FakeCtl.seen[0].get("policy") is None,
             _FakeCtl.seen[0].get("policy"))
        saved_root = os.environ.pop("REBAR_DATA_ROOT", None)
        saved_tool = os.environ.get("REBAR_TOOL_DATA")
        os.environ["REBAR_TOOL_DATA"] = DATA
        try:
            rebar_api.API_KEYS = {"t": "alice"}
            _FakeCtl.seen.clear()
            api_views._new_ctl("alice")
            pol = _FakeCtl.seen[0].get("policy")
            gate("B REBAR_TOOL_DATA alone is the root the policy grants",
                 pol is not None
                 and pol.allowed("alice", {
                     "tool": "docs", "action": "ingest",
                     "path": os.path.join(DATA, "users", "alice", "x")})[0]
                 and not pol.allowed("alice", {
                     "tool": "docs", "action": "ingest",
                     "path": os.path.join(DATA, "users", "bob", "x")})[0],
                 pol)
        finally:
            if saved_root is not None:
                os.environ["REBAR_DATA_ROOT"] = saved_root
            if saved_tool is None:
                os.environ.pop("REBAR_TOOL_DATA", None)
            else:
                os.environ["REBAR_TOOL_DATA"] = saved_tool
    finally:
        _tool_ctl.ToolCtl = saved_cls
        for k, v in saved.items():
            setattr(rebar_api, k, v)
        api_views._CTL_CACHE.clear()


# -------------------------------------------------------- C memory ownership
class _FakeTotem:
    def __init__(self, items):
        self.items = items

    def memory_search(self, query, tags=None, limit=10, include_expired=False,
                      include_stale=False, **kw):
        return [dict(i) for i in self.items]


class _NoRootCtl:
    """A controller shaped like the MCP proxy: no root attribute."""

    def __init__(self, user, items):
        self.user = user
        self._items = items

    def _totem(self):
        return _FakeTotem(self._items)


def _legacy_item():
    return {"id": "m-legacy", "type": "observation", "title": "old wifi",
            "statement": "the legacy wifi is oldnet", "tags": ["rebar"],
            "metadata": {"rebar": True},
            "createdAt": "2026-12-01T00:00:00Z", "status": "active"}


def memory_gates():
    for name in ("alice", "bob"):
        os.makedirs(os.path.join(DATA, "users", name), exist_ok=True)
    saved_env = {k: os.environ.get(k) for k in
                 ("REBAR_MULTI_TENANT", "REBAR_MEMORY_LEGACY_OWNER",
                  "REBAR_TOTEM", "REBAR_CHAT_USER", "REBAR_DATA_ROOT")}
    saved = {k: getattr(rebar_api, k) for k in ("API_KEYS", "CHAT_USER")}
    saved_ctl = rebar_api.ctl
    os.environ["REBAR_TOTEM"] = "1"
    os.environ["REBAR_CHAT_USER"] = "default"
    rebar_api.CHAT_USER = "default"
    rebar_api.API_KEYS = {}
    fake = _NoRootCtl("default", [_legacy_item()])
    rebar_api.ctl = lambda user=None: fake
    try:
        os.environ.pop("REBAR_MULTI_TENANT", None)
        os.environ.pop("REBAR_MEMORY_LEGACY_OWNER", None)
        payload = api_views._memory_payload()
        gate("C a legacy row is hidden in a multi-user root seen through "
             "the proxy", payload.get("legacy", {}).get("hidden") == 1
             and payload.get("total") == 0, payload.get("legacy"))
        single = os.path.join(BASE, "single-root")
        os.makedirs(os.path.join(single, "users", "default"), exist_ok=True)
        os.environ["REBAR_DATA_ROOT"] = single
        os.environ["REBAR_MULTI_TENANT"] = "0"
        payload = api_views._memory_payload()
        gate("C an explicit single-tenant answer shows it to the one "
             "workspace",
             payload.get("total") == 1
             and payload.get("legacy", {}).get("mode") == "single",
             (payload.get("total"), payload.get("legacy")))
        risk("C an explicit REBAR_MULTI_TENANT=0 with several workspaces "
             "assigns legacy rows to the first name, not to CHAT_USER")
    finally:
        rebar_api.ctl = saved_ctl
        for k, v in saved.items():
            setattr(rebar_api, k, v)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --------------------------------------------------------- D session context
def session_gates():
    old = sc.STORE
    sc.STORE = os.path.join(BASE, "ctx", "session_context.json")
    sc._STORE_CACHE.update({"key": None, "data": None})
    try:
        pairs = (("a@b", "a-b"), ("alice@corp", "alice-corp"),
                 ("dot.user", "dot-user"))
        for left, right in pairs:
            gate("D %r and %r own different files" % (left, right),
                 sc.store_path(left) != sc.store_path(right),
                 (sc.store_path(left), sc.store_path(right)))
        gate("D an ordinary name keeps its historical file",
             os.path.basename(sc.store_path("alice")) == "alice.json",
             sc.store_path("alice"))
        gate("D a path-shaped user cannot leave the store directory",
             os.path.dirname(sc.store_path("../../bob"))
             == os.path.dirname(sc.store_path("alice")),
             sc.store_path("../../bob"))
        sc.record_turn("same-id", "AT-TURN", "ok", user="a@b")
        sc.record_turn("same-id", "DASH-TURN", "ok", user="a-b")
        left = json.dumps(sc.recent_rows("same-id", user="a@b"))
        right = json.dumps(sc.recent_rows("same-id", user="a-b"))
        gate("D a reused session id is two conversations",
             "AT-TURN" in left and "DASH-TURN" not in left, left)
        gate("D and the other way round",
             "DASH-TURN" in right and "AT-TURN" not in right, right)
    finally:
        sc.STORE = old
        sc._STORE_CACHE.update({"key": None, "data": None})


# ------------------------------------------------------------- E key config
def key_config_gates():
    for bad in ('{"tok": "../bob"}', "tok=../bob", '{"tok": "a/b"}',
                '{"tok": ""}'):
        try:
            rebar_api._parse_api_keys(bad)
            raised = False
        except ValueError:
            raised = True
        gate("E a key map naming %r fails closed" % bad, raised)
    good = rebar_api._parse_api_keys('{"tok": "alice@corp"}')
    gate("E a real workspace name is accepted", good == {"tok": "alice@corp"},
         good)


# ---------------------------------------------------------------- F live HTTP
def free_port():
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


class _Server:
    def __init__(self):
        self.port = free_port()
        self.log = open(os.path.join(BASE, "api.log"), "wb")
        env = dict(os.environ)
        env.update({
            "REBAR_DATA_ROOT": DATA,
            "REBAR_API_PORT": str(self.port),
            "REBAR_API_KEYS": json.dumps({"tok-a": "alice", "tok-b": "bob"}),
            "REBAR_PROXY_TOKEN": "proxy-secret",
            "REBAR_TOTEM": "0", "REBAR_TICK": "0", "REBAR_DECODER": "0",
            "REBAR_RATE_PER_MIN": "0", "REBAR_REQUEST_TIMEOUT": "20",
        })
        self.proc = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "rebar_api.py")],
            env=env, stdout=self.log, stderr=subprocess.STDOUT, cwd=HERE)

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

    def wait_ready(self, seconds=60):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False
            if self.request("GET", "/healthz", timeout=2)[0] == 200:
                return True
            time.sleep(0.1)
        return False

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self.log.close()


def _bearer(user):
    return {"Authorization": "Bearer %s" % ("tok-a" if user == "alice"
                                           else "tok-b")}


def live_gates(srv):
    code, body, _ = srv.request("GET", "/v1/rebar/records")
    gate("F an unauthenticated read is 401", code == 401, (code, body[:80]))
    code, body, _ = srv.request(
        "GET", "/v1/rebar/records",
        headers={"X-Rebar-User": "bob", "X-Rebar-Proxy-Token": "wrong"})
    gate("F a spoofed proxy assertion without the secret is 401",
         code == 401, (code, body[:80]))
    code, body, _ = srv.request("GET", "/v1/rebar/records",
                                headers=_bearer("alice"))
    got = json.loads(body)
    gate("F a bearer read names its own workspace",
         code == 200 and got.get("user") == "alice", (code, got.get("user")))
    code, body, _ = srv.request(
        "GET", "/v1/rebar/records",
        headers={"X-Rebar-User": "bob",
                 "X-Rebar-Proxy-Token": "proxy-secret"})
    got = json.loads(body)
    gate("F the proxy assertion reaches the named workspace",
         code == 200 and got.get("user") == "bob", (code, got.get("user")))

    # caps are per workspace, written to the settings FILE
    code, body, _ = srv.request(
        "POST", "/v1/rebar/harness/caps",
        {"caps": {"session_max_turns": 5}}, _bearer("alice"))
    gate("F alice's caps write is accepted", code == 200, (code, body[:120]))
    settings = os.path.join(DATA, "users", "alice", "settings.json")
    gate("F the settings path is a file, not a directory",
         os.path.isfile(settings), (settings, os.path.isdir(settings)))
    saved = {}
    try:
        with open(settings) as fh:
            saved = json.load(fh)
    except Exception:  # noqa: BLE001 - reported by the gate below
        saved = {}
    gate("F the cap lands in alice's own settings file",
         ((saved.get("harness_caps") or {}).get("session_max_turns") == 5),
         saved.get("harness_caps"))
    code, body, _ = srv.request("GET", "/v1/rebar/harness/caps",
                                headers=_bearer("alice"))
    row = ((json.loads(body).get("caps") or {}).get("session_max_turns")
           or {}) if code == 200 else {}
    gate("F the caps read reports the saved value", row.get("value") == 5, row)
    srv.request("POST", "/v1/rebar/harness/caps",
                {"caps": {"session_max_turns": 7}}, _bearer("bob"))
    with open(settings) as fh:
        still = json.load(fh)
    gate("F another user's caps write does not touch alice's file",
         ((still.get("harness_caps") or {}).get("session_max_turns") == 5),
         still.get("harness_caps"))

    # the audit sub-resources over the real HTTP route: verify is readable by
    # an org admin, refused to a member, and the POST-only prune never falls
    # through to another resource on a GET
    code, body, _ = srv.request("POST", "/v1/rebar/orgs",
                                {"name": "Live Org"}, _bearer("alice"))
    made = json.loads(body) if code == 200 else {}
    org = ((made.get("org") or {}).get("id")
           if isinstance(made, dict) else None)
    gate("F an organisation is created over HTTP",
         code == 200 and bool(org), (code, body[:120]))
    if org:
        code, body, _ = srv.request(
            "GET", "/v1/rebar/orgs/%s/audit_verify" % org,
            headers=_bearer("alice"))
        got = json.loads(body) if code == 200 else {}
        gate("F an org admin verifies the audit over HTTP",
             code == 200 and got.get("ok") is True, (code, got))
        srv.request("POST", "/v1/rebar/orgs/%s/members" % org,
                    {"action": "add", "user": "bob"}, _bearer("alice"))
        code, body, _ = srv.request(
            "GET", "/v1/rebar/orgs/%s/audit_verify" % org,
            headers=_bearer("bob"))
        gate("F a member cannot verify the audit over HTTP",
             code == 403, (code, body[:120]))
        code, body, _ = srv.request(
            "GET", "/v1/rebar/orgs/%s/audit_prune" % org,
            headers=_bearer("alice"))
        gate("F a POST-only audit action is not served as a GET",
             code == 404, (code, body[:120]))

    # download: a name is a basename in the caller's own exports, never a path
    alice_exports = os.path.join(DATA, "users", "alice", "exports")
    bob_exports = os.path.join(DATA, "users", "bob", "exports")
    os.makedirs(alice_exports, exist_ok=True)
    os.makedirs(bob_exports, exist_ok=True)
    with open(os.path.join(alice_exports, "mine.csv"), "w") as fh:
        fh.write("mine")
    with open(os.path.join(bob_exports, "secret.csv"), "w") as fh:
        fh.write("BOB-EXPORT-SECRET")
    code, body, _ = srv.request(
        "GET", "/ui/download?file=../bob/exports/secret.csv",
        headers=_bearer("alice"))
    gate("F a download cannot climb into another workspace",
         code in (400, 404) and b"BOB-EXPORT-SECRET" not in body,
         (code, body[:80]))
    link = os.path.join(alice_exports, "link.csv")
    try:
        os.symlink(os.path.join(bob_exports, "secret.csv"), link)
        made = True
    except OSError:
        made = False
    if made:
        code, body, _ = srv.request("GET", "/ui/download?file=link.csv",
                                    headers=_bearer("alice"))
        gate("F a planted symlink is not followed",
             code == 404 and b"BOB-EXPORT-SECRET" not in body,
             (code, body[:80]))
        os.unlink(link)
    code, body, _ = srv.request("GET", "/ui/download?file=mine.csv",
                                headers=_bearer("alice"))
    gate("F the caller's own export still downloads",
         code == 200 and body == b"mine", (code, body[:40]))


# ------------------------------------------------------------ G turn isolation
def turn_gates(srv):
    code, body, _ = srv.request(
        "POST", "/v1/chat/completions",
        {"model": "rebar", "messages": [
            {"role": "user",
             "content": "remember that my code is ALICE-123"}]},
        _bearer("alice"))
    gate("G alice's teaching turn answers", code == 200, (code, body[:120]))
    code, body, _ = srv.request(
        "POST", "/v1/chat/completions",
        {"model": "rebar", "messages": [
            {"role": "user", "content": "what is my code"}]},
        _bearer("bob"))
    text = body.decode("utf-8", "replace")
    gate("G bob's read never carries alice's value",
         code == 200 and "ALICE-123" not in text, (code, text[:160]))
    code, body, _ = srv.request("GET", "/v1/rebar/records",
                                headers=_bearer("bob"))
    gate("G bob's records payload never carries alice's value",
         "ALICE-123" not in body.decode("utf-8", "replace"), body[:160])


def acl_gates(srv):
    """Spaces over the org route, and a turn that writes into one."""
    code, body, _ = srv.request("POST", "/v1/rebar/orgs",
                                {"name": "Acme"}, _bearer("alice"))
    org = (json.loads(body).get("org") or {}).get("id")
    gate("S alice creates an organisation", code == 200 and org == "acme",
         (code, body[:120]))
    if org != "acme":
        return
    srv.request("POST", "/v1/rebar/orgs/acme/members",
                {"user": "bob", "role": "member"}, _bearer("alice"))
    code, body, _ = srv.request(
        "GET", "/v1/rebar/orgs/acme/spaces", headers=_bearer("alice"))
    spaces = json.loads(body).get("spaces") or []
    gate("S an org member sees the org space",
         code == 200 and any(s.get("id") == "org:acme" for s in spaces),
         (code, spaces[:3]))
    code, body, _ = srv.request(
        "POST", "/v1/rebar/orgs/acme/spaces",
        {"action": "create", "kind": "team", "name": "bobteam"},
        _bearer("bob"))
    gate("S bob creates a team space", code == 200
         and json.loads(body).get("ok") is True, (code, body[:160]))
    code, body, _ = srv.request(
        "GET", "/v1/rebar/orgs/acme/spaces", headers=_bearer("alice"))
    spaces = json.loads(body).get("spaces") or []
    gate("S the org owner does NOT see a team they are not in",
         all(s.get("id") != "team:acme:bobteam" for s in spaces),
         [s.get("id") for s in spaces])

    marker = "milk"
    code, body, _ = srv.request(
        "POST", "/v1/chat/completions",
        {"model": "rebar", "space": "team:acme:bobteam",
         "messages": [{"role": "user",
                       "content": "add %s to my shopping list" % marker}]},
        {**_bearer("bob"), "X-Rebar-Org": "acme"})
    try:
        written = json.loads(body)["choices"][0]["message"]["content"]
    except Exception:  # noqa: BLE001 - a bad body is the gate's detail
        written = body.decode("utf-8", "replace")
    gate("S bob writes a turn inside the team space",
         code == 200 and marker in written.lower(), (code, written[:160]))

    def org_query(user):
        code, body, _ = srv.request(
            "POST", "/v1/chat/completions",
            {"model": "rebar", "messages": [
                {"role": "user", "content": "what is in my shopping"}]},
            {**_bearer(user), "X-Rebar-Org": "acme"})
        try:
            return code, json.loads(body)["choices"][0]["message"]["content"]
        except Exception:  # noqa: BLE001 - a bad body is the gate's detail
            return code, body.decode("utf-8", "replace")

    code, text = org_query("alice")
    gate("S the org owner's query does not read the team record",
         code == 200 and marker not in text.lower(), (code, text[:160]))
    code, text = org_query("bob")
    gate("S the team member's query reads it",
         code == 200 and marker in text.lower(), (code, text[:160]))
    srv.request("POST", "/v1/rebar/orgs/acme/spaces",
                {"action": "member_add", "space": "team:acme:bobteam",
                 "user": "alice", "role": "reader"}, _bearer("bob"))
    code, text = org_query("alice")
    gate("S sharing the team makes the record readable",
         code == 200 and marker in text.lower(), (code, text[:160]))


# ------------------------------------------------- H human org/permission cases
def _json(body):
    try:
        return json.loads(body)
    except Exception:  # noqa: BLE001 - a bad body is the gate's detail
        return {}


def human_gates(srv):
    """The org/multiuser cases as a person would phrase them.

    Every call goes over the real HTTP route with a real identity: a bearer
    key or the dashboard proxy assertion, and the X-Rebar-Org a browser
    sends when the chat is switched to an organisation.
    """
    proxy = {"X-Rebar-Proxy-Token": "proxy-secret"}

    def as_user(user):
        return {**proxy, "X-Rebar-User": user}

    def org_headers(user, org):
        return {**as_user(user), "X-Rebar-Org": org}

    def turn(user, text, org=None, extra=None):
        headers = org_headers(user, org) if org else as_user(user)
        headers.update(extra or {})
        code, body, _ = srv.request(
            "POST", "/v1/chat/completions",
            {"model": "rebar", "messages": [{"role": "user", "content": text}]},
            headers)
        return code, body.decode("utf-8", "replace")

    # "make an organisation and put three people in it"
    code, body, _ = srv.request("POST", "/v1/rebar/orgs",
                                {"name": "Human Org"}, _bearer("alice"))
    org = (_json(body).get("org") or {}).get("id")
    gate("H alice creates an organisation", code == 200 and org == "human-org",
         (code, body[:120]))
    if not org:
        return
    gate("H bob is added as a member",
         srv.request("POST", "/v1/rebar/orgs/%s/members" % org,
                     {"user": "bob", "role": "member"},
                     _bearer("alice"))[0] == 200)
    gate("H carol is added as a viewer",
         srv.request("POST", "/v1/rebar/orgs/%s/members" % org,
                     {"user": "carol", "role": "viewer"},
                     _bearer("alice"))[0] == 200)

    # "I said Acme in the body and Human Org in the tab"
    code, body, _ = srv.request(
        "POST", "/v1/chat/completions",
        {"model": "rebar", "org": org,
         "messages": [{"role": "user", "content": "hello"}]},
        {**_bearer("alice"), "X-Rebar-Org": "other-org"})
    gate("H two organisations in one request are a 400", code == 400,
         (code, body[:120]))
    code, body, _ = srv.request(
        "POST", "/v1/chat/completions",
        {"model": "rebar", "space": "team:human-org:one",
         "messages": [{"role": "user", "content": "hello"}]},
        {**_bearer("alice"), "X-Rebar-Space": "team:human-org:two"})
    gate("H two spaces in one request are a 400", code == 400,
         (code, body[:120]))

    # "switch the chat to the org and add milk"
    code, text = turn("bob", "add milk to my shopping list", org)
    gate("H a member runs a turn in the org", code == 200, (code, text[:120]))
    code, body, _ = srv.request("GET", "/v1/rebar/records",
                                headers=org_headers("alice", org))
    gate("H the org record is in the shared workspace",
         code == 200 and b"milk" in body.lower(), (code, body[:160]))
    code, body, _ = srv.request("GET", "/v1/rebar/records",
                                headers=as_user("bob"))
    gate("H the org record is not in bob's personal workspace",
         code == 200 and b"milk" not in body.lower(), (code, body[:160]))

    # "my personal list must not show up at the office"
    turn("bob", "add eggs to my shopping list")
    code, body, _ = srv.request("GET", "/v1/rebar/records",
                                headers=org_headers("alice", org))
    gate("H a personal record never appears in an org turn's workspace",
         b"eggs" not in body.lower(), body[:160])

    # "a viewer can read the org but cannot chat as it"
    code, body, _ = srv.request("GET", "/v1/rebar/records",
                                headers=org_headers("carol", org))
    gate("H a viewer may read the org workspace", code == 200,
         (code, body[:120]))
    code, text = turn("carol", "add zzviewermilk to my shopping list", org)
    gate("H a viewer cannot run an org turn", code == 403, (code, text[:120]))

    # "Erin is not in this org"
    code, text = turn("erin", "add zzoutsidermilk to my shopping list", org)
    gate("H a non-member cannot run an org turn", code == 403,
         (code, text[:120]))
    code, body, _ = srv.request("GET", "/v1/rebar/records",
                                headers=org_headers("erin", org))
    gate("H a non-member cannot read the org workspace", code == 403,
         (code, body[:120]))
    code, body, _ = srv.request("GET", "/v1/rebar/records",
                                headers=org_headers("bob", "../etc"))
    gate("H a path-shaped org header is refused",
         code in (400, 403) and b"root:" not in body, (code, body[:120]))

    # "who may change the org's settings and secrets"
    code, body, _ = srv.request(
        "POST", "/v1/rebar/orgs/%s/secrets" % org,
        {"name": "K", "value": "human-secret"}, _bearer("alice"))
    gate("H an admin sets a secret", code == 200, (code, body[:120]))
    code, body, _ = srv.request(
        "POST", "/v1/rebar/orgs/%s/secrets" % org,
        {"name": "K", "value": "x"}, _bearer("bob"))
    gate("H a member cannot set a secret", code == 403, (code, body[:120]))
    code, body, _ = srv.request("GET", "/v1/rebar/orgs/%s/secrets" % org,
                                headers=_bearer("bob"))
    gate("H a member cannot list secrets", code == 403, (code, body[:120]))
    code, body, _ = srv.request(
        "POST", "/v1/rebar/orgs/%s/settings" % org,
        {"settings": {"join_mode": "open"}}, _bearer("bob"))
    gate("H a member cannot change org settings", code == 403,
         (code, body[:120]))

    # "invite Erin, then take the invite back"
    code, body, _ = srv.request("POST", "/v1/rebar/orgs/%s/invites" % org,
                                {"action": "create"}, _bearer("alice"))
    invite = _json(body).get("code")
    gate("H an admin mints an invite", code == 200 and bool(invite),
         (code, body[:120]))
    if invite:
        code, body, _ = srv.request("POST", "/v1/rebar/invites/accept",
                                    {"code": invite}, as_user("erin"))
        gate("H Erin accepts the invite", code == 200, (code, body[:120]))
    code, body, _ = srv.request("POST", "/v1/rebar/orgs/%s/invites" % org,
                                {"action": "create"}, _bearer("alice"))
    second = _json(body)
    srv.request("POST", "/v1/rebar/orgs/%s/invites" % org,
                {"action": "revoke", "id": second.get("id")},
                _bearer("alice"))
    code, body, _ = srv.request("POST", "/v1/rebar/invites/accept",
                                {"code": second.get("code")}, as_user("frank"))
    gate("H a revoked invite is a 410", code == 410, (code, body[:120]))

    # "remove Bob and watch his next request"
    gate("H an admin removes bob",
         srv.request("POST", "/v1/rebar/orgs/%s/members" % org,
                     {"action": "remove", "user": "bob"},
                     _bearer("alice"))[0] == 200)
    code, text = turn("bob", "add zzremovedmilk to my shopping list", org)
    gate("H a removed member's next org turn is refused", code == 403,
         (code, text[:120]))

    # "delete the org and nothing answers for it any more"
    gate("H the owner deletes the org",
         srv.request("POST", "/v1/rebar/orgs/%s/delete" % org, {},
                     _bearer("alice"))[0] == 200)
    code, text = turn("alice", "hello", org)
    gate("H a deleted org refuses turns", code == 404, (code, text[:120]))
    code, body, _ = srv.request("GET", "/v1/rebar/records",
                                headers=org_headers("alice", org))
    gate("H a deleted org refuses reads", code == 404, (code, body[:120]))


def main():
    identity_gates()
    policy_gates()
    memory_gates()
    session_gates()
    key_config_gates()
    srv = _Server()
    try:
        if not srv.wait_ready():
            print(srv.log_text()[-3000:] if hasattr(srv, "log_text") else "")
            gate("F the API server starts", False)
        else:
            live_gates(srv)
            turn_gates(srv)
            acl_gates(srv)
            human_gates(srv)
    finally:
        srv.stop()
    print("\n%d gate(s) failed, %d residual risk(s) noted"
          % (len(FAILS), len(RISKS)))
    print("MULTIUSER-ORG-API-%s" % ("OK" if not FAILS else "FAILED"))
    import shutil
    shutil.rmtree(BASE, ignore_errors=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
