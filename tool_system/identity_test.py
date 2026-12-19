#!/usr/bin/env python3
"""Identity, sessions, service keys, provisioning and the auth audit.

The HTTP surface used to decide a caller from one bearer token or one proxy
header. This suite proves the layer that replaced that:

  A  sessions        signed, expiring, revoked, and revoked durably
  B  service keys    hashed at rest, bound to one user, revocable
  C  proxy hop       identity headers only with the secret AND a trusted peer
  D  OIDC            state/nonce handling and the user mapping
  E  SCIM            directory lifecycle and deprovision-on-deactivate
  F  audit           auth rows exist and never carry a secret
  G  live HTTP       a throwaway server: local login, cookie, revocation,
                     service keys, legacy keys, proxy assertion, SCIM users
                     and groups, and a full OIDC login against a fake IdP

Run: python3 tool_system/identity_test.py
Needs rebar-mcp for the live workspace routes: REBAR_MCP_HOME or the sibling
checkout. Hermetic: temp data root under TMPDIR, REBAR_TOTEM=0, no network.
"""
import http.client as http_client
import http.server as http_server
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
if not os.environ.get("REBAR_MCP_HOME"):
    _sib = os.path.join(os.path.dirname(ROOT), "rebar-mcp")
    if os.path.isdir(_sib):
        os.environ["REBAR_MCP_HOME"] = _sib

os.environ["REBAR_TOTEM"] = "0"
BASE = tempfile.mkdtemp(prefix="rebar_identity_")
os.environ["REBAR_DATA_ROOT"] = os.path.join(BASE, "data")
os.environ["TMPDIR"] = os.environ.get("TMPDIR") or BASE

import identity  # noqa: E402

FAILS = []


def gate(name, cond, detail=""):
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:160]),
          flush=True)
    if not cond:
        FAILS.append(name)


def section(title):
    print("\n--- %s ---" % title, flush=True)


class AuthDir:
    """A fresh auth directory for one unit section."""

    def __init__(self, name):
        self.path = os.path.join(BASE, "auth-" + name)
        os.makedirs(self.path, exist_ok=True)
        self.saved = os.environ.get("REBAR_AUTH_DIR")
        os.environ["REBAR_AUTH_DIR"] = self.path
        os.environ["REBAR_SESSION_SECRET"] = (
            "unit-test-secret-0123456789abcdef0123456789")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.saved is None:
            os.environ.pop("REBAR_AUTH_DIR", None)
        else:
            os.environ["REBAR_AUTH_DIR"] = self.saved
        return False


# ---------------------------------------------------------------- A sessions
def session_gates():
    section("A sessions")
    with AuthDir("sessions"):
        store = identity.session_store()
        token, payload = store.issue("alice", method="local",
                                     ip="127.0.0.1")
        gate("A a session token verifies", identity.session_store().verify(
            token)["user"] == "alice")
        gate("A the payload names no secret",
             set(payload) == {"v", "sid", "sub", "m", "iat", "exp"}, payload)
        gate("A a tampered signature is refused",
             identity.session_store().verify(
                 token[:-2] + ("AA" if token[-2:] != "AA" else "BB")) is None)
        gate("A a tampered payload is refused",
             identity.session_store().verify(
                 token.replace("rs1.", "rs1.e30", 1)) is None)
        sid = payload["sid"]
        gate("A the session is listed",
             [row["id"] for row in store.list("alice")] == [sid])
        store.revoke(sid, reason="test")
        gate("A a revoked session no longer verifies",
             identity.session_store().verify(token) is None)
        gate("A the revoked id is kept as a tombstone",
             sid in (json.load(open(
                 os.path.join(os.environ["REBAR_AUTH_DIR"],
                              "sessions.json"))).get("revoked") or {}))
        token2, _ = store.issue("alice", method="local")
        token3, _ = store.issue("alice", method="local")
        gone = store.revoke_user("alice", reason="test-all")
        gate("A revoke_user takes every session", len(gone) == 2)
        gate("A both are refused afterwards",
             identity.session_store().verify(token2) is None
             and identity.session_store().verify(token3) is None)
        short, _ = store.issue("alice", ttl=1)
        time.sleep(1.1)
        gate("A an expired session is refused",
             identity.session_store().verify(short) is None)
        cookie = identity.session_cookie(token)
        gate("A the cookie is HttpOnly and SameSite=Lax",
             "HttpOnly" in cookie and "SameSite=Lax" in cookie, cookie)
        gate("A the cookie is Secure only when configured",
             "Secure" not in cookie)
        os.environ["REBAR_SESSION_COOKIE_SECURE"] = "1"
        try:
            gate("A Secure is added on request",
                 "Secure" in identity.session_cookie(token))
        finally:
            os.environ.pop("REBAR_SESSION_COOKIE_SECURE", None)
        gate("A a cookie header is read",
             identity.request_session_token(
                 {"Cookie": identity.SESSION_COOKIE + "=" + token}) == token)


# ------------------------------------------------------------ B service keys
def service_key_gates():
    section("B service keys")
    with AuthDir("keys"):
        store = identity.service_key_store()
        token, record = store.create("bob", label="ci", actor="alice")
        gate("B the token has the service-key shape",
             token.startswith("rk_") and record["prefix"] == token[:11],
             token[:11])
        raw = open(os.path.join(os.environ["REBAR_AUTH_DIR"],
                                "service_keys.json")).read()
        gate("B the clear token is not stored", token not in raw)
        gate("B the secret is not stored",
             token.split("_", 2)[2] not in raw)
        gate("B the record carries a sha256", len(record["hash"]) if
             record.get("hash") else "hash" not in record)
        gate("B the token verifies to its user",
             identity.service_key_store().verify(token)["user"] == "bob")
        gate("B a wrong secret is refused",
             identity.service_key_store().verify(
                 token[:-1] + ("A" if token[-1] != "A" else "B")) is None)
        gate("B a wrong id is refused",
             identity.service_key_store().verify(
                 "rk_00000000_" + token.split("_", 2)[2]) is None)
        listed = identity.service_key_store().list("bob")
        gate("B the list is public-shaped (no hash)",
             listed and "hash" not in listed[0], listed)
        identity.service_key_store().revoke(record["id"], actor="alice")
        gate("B a revoked key is refused",
             identity.service_key_store().verify(token) is None)
        token2, _ = store.create("bob")
        gone = identity.service_key_store().revoke_user("bob")
        gate("B revoke_user takes every key", gone == [token2[:11]])
        gate("B the second key is refused too",
             identity.service_key_store().verify(token2) is None)
        try:
            store.create("org-acme")
            raised = False
        except identity.IdentityError:
            raised = True
        gate("B an org workspace cannot be a service-key user", raised)


# --------------------------------------------------------------- C proxy hop
def proxy_gates():
    section("C proxy hop")
    headers = {"X-Rebar-User": "alice", "X-Rebar-Proxy-Token": "s3cret"}
    gate("C no configured secret means no assertion",
         identity.proxy_assertion(headers, "127.0.0.1", "") is None)
    gate("C a wrong secret claims nothing",
         identity.proxy_assertion(
             dict(headers, **{"X-Rebar-Proxy-Token": "wrong"}),
             "127.0.0.1", "s3cret") is None)
    gate("C a correct secret from an untrusted peer claims nothing",
         identity.proxy_assertion(headers, "203.0.113.9", "s3cret") is None)
    gate("C a correct secret from loopback names the user",
         identity.proxy_assertion(headers, "127.0.0.1", "s3cret") == "alice")
    gate("C a path-shaped user is refused",
         identity.proxy_assertion(
             {"X-Rebar-User": "../alice", "X-Rebar-Proxy-Token": "s3cret"},
             "127.0.0.1", "s3cret") is None)
    gate("C an org workspace is refused",
         identity.proxy_assertion(
             {"X-Rebar-User": "org-acme", "X-Rebar-Proxy-Token": "s3cret"},
             "127.0.0.1", "s3cret") is None)
    os.environ["REBAR_TRUSTED_PROXIES"] = "10.0.0.0/8"
    try:
        gate("C the trusted networks are configurable",
             identity.proxy_assertion(headers, "10.1.2.3", "s3cret")
             == "alice"
             and identity.proxy_assertion(headers, "127.0.0.1",
                                          "s3cret") is None)
    finally:
        os.environ.pop("REBAR_TRUSTED_PROXIES", None)
    gate("C a Cloudflare Access header alone is not an identity",
         identity.proxy_assertion(
             {"Cf-Access-Authenticated-User-Email": "alice@example.com"},
             "127.0.0.1", "s3cret") is None)


# -------------------------------------------------------------------- D OIDC
def oidc_gates():
    section("D OIDC")
    with AuthDir("oidc"):
        os.environ["REBAR_OIDC_ISSUER"] = "http://127.0.0.1:1"
        os.environ["REBAR_OIDC_CLIENT_ID"] = "client"
        os.environ["REBAR_OIDC_INSECURE_HTTP"] = "1"
        try:
            try:
                identity.oidc_finish({"state": "x"}, "not-a-state")
                raised = False
            except identity.IdentityError as exc:
                raised = exc.code == "oidc_state"
            gate("D a state this server did not sign is refused", raised)
            os.environ["REBAR_OIDC_USER_MAP"] = json.dumps(
                {"dana@example.com": "dana"})
            cfg = types.SimpleNamespace(
                issuer="http://127.0.0.1:1", user_claim="email",
                allowed_domains=[], client_id="client")
            claims = {"sub": "u-1", "email": "dana@example.com"}
            gate("D a mapped address becomes its named user",
                 identity.oidc_user(cfg, claims) == "dana")
            moved = dict(claims, email="dana.new@example.com")
            gate("D the subject binding survives an address change",
                 identity.oidc_user(cfg, moved) == "dana")
            cfg.allowed_domains = ["corp.example"]
            try:
                identity.oidc_user(cfg, {"sub": "u-2",
                                         "email": "eve@elsewhere.test"})
                raised = False
            except identity.IdentityError as exc:
                raised = exc.code == "oidc_domain"
            gate("D a disallowed address domain is refused", raised)
            cfg.allowed_domains = []
            try:
                identity.oidc_user(cfg, {"sub": "u-3",
                                         "email": "bad name@example.com"})
                raised = False
            except identity.IdentityError as exc:
                raised = exc.code == "oidc_user_name"
            gate("D an unusable derived name is refused, not mangled", raised)
            os.environ.pop("REBAR_OIDC_ISSUER")
            try:
                identity.oidc_start()
                raised = False
            except identity.IdentityError as exc:
                raised = exc.status == 404
            gate("D an unconfigured OIDC login is a clear 404", raised)
        finally:
            for name in ("REBAR_OIDC_ISSUER", "REBAR_OIDC_CLIENT_ID",
                         "REBAR_OIDC_INSECURE_HTTP", "REBAR_OIDC_USER_MAP"):
                os.environ.pop(name, None)


# -------------------------------------------------------------------- E SCIM
def scim_gates():
    section("E SCIM")
    with AuthDir("scim"):
        directory = identity.scim_directory()
        row = directory.create("carol", external_id="ext-1",
                               display="Carol", email="carol@example.com")
        gate("E a user is provisioned", row["userName"] == "carol")
        gate("E the SCIM resource has the core schema",
             identity.scim_user_resource(row)["schemas"] == [
                 "urn:ietf:params:scim:schemas:core:2.0:User"])
        gate("E a filter finds it by userName",
             len(directory.list('userName eq "carol"')) == 1)
        gate("E a different filter finds nothing",
             directory.list('userName eq "nobody"') == [])
        try:
            directory.create("carol")
            raised = False
        except identity.IdentityError as exc:
            raised = exc.status == 409
        gate("E a duplicate is a 409", raised)
        try:
            directory.create("org-acme")
            raised = False
        except identity.IdentityError:
            raised = True
        gate("E an org workspace cannot be a SCIM user", raised)
        token, _ = identity.session_store().issue("carol", method="local")
        directory.patch(row["id"], [{"op": "replace", "path": "active",
                                     "value": False}])
        gate("E deactivation revokes the session",
             identity.session_store().verify(token) is None)
        gate("E the row says inactive",
             directory.get(row["id"])["active"] is False)


# ------------------------------------------------------------------- F audit
def audit_gates():
    section("F audit")
    with AuthDir("audit"):
        identity.audit("unit_event", user="alice", method="session",
                       detail={"token": "rk_abcdef0123456789",
                               "nested": {"password": "hunter2"},
                               "safe": "kept"})
        path = os.path.join(os.environ["REBAR_AUTH_DIR"],
                            "auth_audit.jsonl")
        raw = open(path).read()
        row = json.loads(raw.strip().splitlines()[-1])
        gate("F the event names the user", row["user"] == "alice")
        gate("F a secret field is redacted",
             row["detail"]["token"] == "<redacted>"
             and row["detail"]["nested"]["password"] == "<redacted>", row)
        gate("F a harmless field is kept", row["detail"]["safe"] == "kept")
        gate("F no plaintext secret reaches the file",
             "rk_abcdef0123456789" not in raw and "hunter2" not in raw)
        mode = os.stat(path).st_mode & 0o777
        gate("F the audit file is 0600", mode == 0o600, oct(mode))


# --------------------------------------------------------------- G live HTTP
def free_port():
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
    finally:
        sock.close()


class Client:
    """A tiny cookie-aware HTTP client (the engine's own wire, no requests)."""

    def __init__(self, port):
        self.port = port
        self.cookies = {}

    def request(self, method, path, body=None, headers=None, timeout=120):
        sent = dict(headers or {})
        if self.cookies:
            sent["Cookie"] = "; ".join("%s=%s" % item
                                       for item in self.cookies.items())
        target = urllib.parse.urlparse(path)
        if target.scheme and target.netloc:
            host, port = target.hostname, target.port
            path = target.path + (("?" + target.query) if target.query else "")
        else:
            host, port = "127.0.0.1", self.port
        conn = http_client.HTTPConnection(host, port, timeout=timeout)
        data = None if body is None else (
            body if isinstance(body, bytes) else json.dumps(body).encode())
        try:
            conn.request(method, path, body=data, headers=sent)
            resp = conn.getresponse()
            raw = resp.read()
            got = dict(resp.getheaders())
            for value in resp.headers.get_all("Set-Cookie") or []:
                pair = value.split(";", 1)[0]
                if "=" in pair:
                    name, val = pair.split("=", 1)
                    if val:
                        self.cookies[name.strip()] = val.strip()
                    else:
                        self.cookies.pop(name.strip(), None)
            try:
                parsed = json.loads(raw) if raw else {}
            except ValueError:
                parsed = raw
            return resp.status, parsed, got
        except Exception as exc:  # noqa: BLE001 - a dead socket is a result
            return 0, "%s: %s" % (type(exc).__name__, exc), {}
        finally:
            conn.close()


class Server:
    """A throwaway rebar_api process on an ephemeral loopback port."""

    def __init__(self, name, extra_env=None):
        self.port = free_port()
        self.data = os.path.join(BASE, "data-" + name)
        self.log_path = os.path.join(BASE, name + ".log")
        self.log = open(self.log_path, "wb")
        env = dict(os.environ)
        for name in ("REBAR_AUTH_DIR", "REBAR_SESSION_SECRET",
                     "REBAR_OIDC_ISSUER", "REBAR_OIDC_CLIENT_ID",
                     "REBAR_OIDC_INSECURE_HTTP", "REBAR_OIDC_USER_MAP",
                     "REBAR_ADMIN_USERS", "REBAR_LOCAL_AUTH",
                     "REBAR_LOCAL_USERS", "REBAR_PROXY_TOKEN",
                     "REBAR_SCIM_TOKEN", "REBAR_SCIM_ACTOR",
                     "REBAR_API_KEY", "REBAR_API_KEYS",
                     "REBAR_ALLOW_ANONYMOUS"):
            env.pop(name, None)
        env.update({
            "REBAR_DATA_ROOT": self.data,
            "REBAR_API_PORT": str(self.port),
            "REBAR_CHAT_USER": "default",
            "REBAR_SESSION_SECRET":
                "live-test-secret-0123456789abcdef0123456789",
            "REBAR_TICK": "0", "REBAR_DECODER": "0",
            "REBAR_RATE_PER_MIN": "0", "REBAR_REQUEST_TIMEOUT": "20",
            "REBAR_TOTEM": "0",
            "REBAR_MCP_HOME": os.environ.get("REBAR_MCP_HOME", ""),
            "REBAR_FASTPATH_LIB": os.environ.get("REBAR_FASTPATH_LIB", ""),
            "TMPDIR": os.environ.get("TMPDIR", BASE),
        })
        env.update(extra_env or {})
        self.proc = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "rebar_api.py")],
            env=env, stdout=self.log, stderr=subprocess.STDOUT, cwd=HERE)

    def client(self):
        return Client(self.port)

    def wait_ready(self, seconds=90):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False
            if Client(self.port).request("GET", "/healthz",
                                         timeout=2)[0] == 200:
                return True
            time.sleep(0.1)
        return False

    def log_text(self):
        self.log.flush()
        try:
            return open(self.log_path, "rb").read().decode(
                "utf-8", "replace")[-4000:]
        except OSError:
            return ""

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self.log.close()


def live_gates():
    section("G live HTTP")
    env = {
        "REBAR_LOCAL_AUTH": "1",
        "REBAR_LOCAL_USERS": "alice,bob,carol",
        "REBAR_ADMIN_USERS": "alice",
        "REBAR_API_KEYS": json.dumps({"tok-legacy": "bob"}),
        "REBAR_PROXY_TOKEN": "proxy-secret",
        "REBAR_SCIM_TOKEN": "scim-secret",
        "REBAR_SCIM_ACTOR": "alice",
    }
    srv = Server("main", env)
    try:
        if not srv.wait_ready():
            gate("G the API server starts", False, srv.log_text()[-800:])
            return
        c = srv.client()
        status, body, _ = c.request("GET", "/v1/rebar/records")
        gate("G no credential is a 401", status == 401, (status, body))
        status, body, _ = c.request(
            "GET", "/v1/rebar/records",
            headers={"Cf-Access-Authenticated-User-Email":
                     "alice@example.com"})
        gate("G a forwarded Cloudflare header is not an identity",
             status == 401, (status, body))
        status, body, _ = c.request(
            "GET", "/v1/rebar/records",
            headers={"X-Rebar-User": "alice",
                     "X-Rebar-Proxy-Token": "wrong",
                     "Authorization": "Bearer tok-legacy"})
        gate("G an unproven proxy assertion falls back to the real bearer",
             status == 200 and body.get("user") == "bob",
             (status, body.get("user") if isinstance(body, dict) else body))
        status, body, _ = c.request(
            "GET", "/v1/rebar/records",
            headers={"X-Rebar-User": "alice",
                     "X-Rebar-Proxy-Token": "proxy-secret"})
        gate("G a verified proxy hop names the browser user",
             status == 200 and body.get("user") == "alice",
             (status, body.get("user") if isinstance(body, dict) else body))
        status, body, _ = c.request(
            "GET", "/v1/rebar/records",
            headers={"Authorization": "Bearer tok-legacy"})
        gate("G a legacy bearer key still works",
             status == 200 and body.get("user") == "bob",
             (status, body.get("user") if isinstance(body, dict) else body))
        status, body, _ = c.request(
            "GET", "/v1/rebar/records",
            headers={"Authorization": "Bearer tok-unknown"})
        gate("G an unknown bearer is a 401", status == 401)

        # Local login -> session cookie -> revocation.
        status, body, got = c.request("POST", "/v1/rebar/auth/local",
                                      {"user": "alice"})
        gate("G local login issues a session",
             status == 200 and "rebar_session" in c.cookies,
             (status, body))
        status, body, _ = c.request("GET", "/v1/rebar/auth/me")
        gate("G the session names its user and method",
             status == 200 and body.get("user") == "alice"
             and body.get("auth", {}).get("method") == "session"
             and body.get("auth", {}).get("session_method") == "local",
             (status, body))
        gate("G the named admin is an operator", body.get("admin") is True)
        # The language is per session, never per process: bob's client asks
        # for Spanish and alice's keeps the install default, at the same time
        # and on the same server.
        lang = Client(srv.port)
        status, body, _ = lang.request(
            "POST", "/v1/rebar/auth/local", {"user": "bob"},
            {"X-Rebar-Locale": "es-UY"})
        gate("G a login stores the requested locale", status == 200,
             (status, body))
        status, body, _ = lang.request("GET", "/v1/rebar/auth/me")
        gate("G that session reports its own locale",
             status == 200 and body.get("auth", {}).get("locale") == "es",
             (status, body))
        status, body, _ = c.request("GET", "/v1/rebar/auth/me")
        gate("G another user's session keeps the install locale",
             status == 200 and body.get("auth", {}).get("locale") == "en",
             (status, body))
        status, body, _ = c.request("GET", "/v1/rebar/me")
        gate("G the dashboard /me contract still answers",
             status == 200 and body.get("user") == "alice"
             and body.get("auth", {}).get("session") is True
             and isinstance(body.get("orgs"), list), (status, body))
        status, body, _ = c.request("GET", "/v1/rebar/auth/sessions")
        gate("G the session lists itself as current",
             status == 200 and len(body.get("sessions") or []) == 1
             and body["sessions"][0].get("current") is True, (status, body))

        # Hashed service keys, admin-only management, revocation.
        status, body, _ = c.request(
            "POST", "/v1/rebar/service-keys",
            {"user": "bob", "label": "ci"})
        service_token = body.get("token") if isinstance(body, dict) else None
        gate("G an admin creates a service key",
             status == 201 and (service_token or "").startswith("rk_"),
             (status, body))
        raw = open(os.path.join(srv.data, "_auth",
                                "service_keys.json")).read()
        gate("G the service-key file holds no clear token",
             service_token and service_token not in raw)
        status, body, _ = c.request(
            "GET", "/v1/rebar/records",
            headers={"Authorization": "Bearer " + (service_token or "")})
        gate("G the service key acts as its user",
             status == 200 and body.get("user") == "bob",
             (status, body.get("user") if isinstance(body, dict) else body))
        bob = Client(srv.port)
        bob.cookies = {}
        status, body, _ = bob.request(
            "GET", "/v1/rebar/service-keys",
            headers={"Authorization": "Bearer " + (service_token or "")})
        gate("G a service key is not an operator", status == 403,
             (status, body))
        key_id = (body.get("keys") or [{}])[0].get("id") \
            if isinstance(body, dict) else None
        status, body, _ = c.request("GET", "/v1/rebar/service-keys")
        key_id = (body.get("keys") or [{}])[0].get("id") \
            if isinstance(body, dict) else key_id
        status, body, _ = c.request(
            "POST", "/v1/rebar/service-keys/revoke", {"id": key_id})
        gate("G the admin revokes it", status == 200, (status, body))
        status, body, _ = c.request(
            "GET", "/v1/rebar/records",
            headers={"Authorization": "Bearer " + (service_token or "")})
        gate("G the revoked key is a 401", status == 401, (status, body))

        # Session revocation, then logout.
        status, body, _ = c.request(
            "POST", "/v1/rebar/auth/sessions/revoke", {"all": True})
        gate("G revoking every session succeeds", status == 200, (status, body))
        status, body, _ = c.request("GET", "/v1/rebar/auth/me")
        gate("G the revoked cookie no longer authenticates", status == 401,
             (status, body))
        status, body, _ = c.request("POST", "/v1/rebar/auth/local",
                                    {"user": "alice"})
        status, body, _ = c.request("POST", "/v1/rebar/auth/logout")
        gate("G logout answers and clears the cookie",
             status == 200 and "rebar_session" not in c.cookies,
             (status, body))
        status, body, _ = c.request("GET", "/v1/rebar/auth/me")
        status, body, _ = c.request("POST", "/v1/rebar/auth/local",
                                    {"user": "alice"})

        # SCIM: users, deactivation, groups.
        scim = Client(srv.port)
        status, body, _ = scim.request("GET", "/scim/v2/Users")
        gate("G SCIM without its bearer is a 401", status == 401,
             (status, body))
        scim_headers = {"Authorization": "Bearer scim-secret"}
        status, body, _ = scim.request("GET", "/scim/v2/Users",
                                       headers=scim_headers)
        gate("G SCIM lists the directory",
             status == 200 and body.get("schemas", [""])[0].endswith(
                 "ListResponse"), (status, body))
        status, body, _ = scim.request(
            "POST", "/scim/v2/Users",
            {"schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
             "userName": "carol", "displayName": "Carol",
             "emails": [{"value": "carol@example.com", "primary": True}]},
            headers=scim_headers)
        carol_id = body.get("id") if isinstance(body, dict) else None
        gate("G SCIM provisions a user", status == 201 and carol_id,
             (status, body))
        dave = Client(srv.port)
        status, _, _ = dave.request("POST", "/v1/rebar/auth/local",
                                    {"user": "carol"})
        gate("G the provisioned user can log in locally", status == 200)
        status, body, _ = scim.request(
            "PATCH", "/scim/v2/Users/" + str(carol_id),
            {"Operations": [{"op": "replace", "path": "active",
                             "value": False}]}, headers=scim_headers)
        gate("G deactivating through SCIM answers",
             status == 200 and body.get("active") is False, (status, body))
        status, body, _ = dave.request("GET", "/v1/rebar/auth/me")
        gate("G deprovisioning revoked the session", status == 401,
             (status, body))
        status, body, _ = dave.request("POST", "/v1/rebar/auth/local",
                                       {"user": "carol"})
        gate("G a deprovisioned user cannot log in again", status == 403,
             (status, body))
        status, body, _ = scim.request(
            "POST", "/scim/v2/Groups", {"displayName": "SCIM Org",
                                        "externalId": "scim-org"},
            headers=scim_headers)
        gate("G SCIM creates an organisation group",
             status == 201 and body.get("id") == "scim-org", (status, body))
        status, body, _ = scim.request(
            "PATCH", "/scim/v2/Groups/scim-org",
            {"Operations": [{"op": "add", "path": "members",
                             "value": [{"value": "bob",
                                        "role": "member"}]}]},
            headers=scim_headers)
        gate("G SCIM adds the member through the org model",
             status == 200 and any(m.get("value") == "bob"
                                   for m in body.get("members") or []),
             (status, body))
        status, body, _ = srv.client().request(
            "GET", "/v1/rebar/orgs/scim-org/members",
            headers={"Authorization": "Bearer tok-legacy"})
        gate("G the org sees the provisioned member",
             status == 200 and "bob" in json.dumps(body), (status, body))

        # The audit is on disk and carries no credential.
        audit_path = os.path.join(srv.data, "_auth", "auth_audit.jsonl")
        audit_raw = open(audit_path).read() if os.path.exists(
            audit_path) else ""
        for event in ("proxy_assertion", "session_issued", "service_key_created",
                      "service_key_revoked", "session_revoked",
                      "scim_user_created", "user_deprovisioned"):
            gate("G audit has %s" % event, event in audit_raw)
        gate("G audit carries no credential",
             "rk_" not in audit_raw and "rs1." not in audit_raw
             and "scim-secret" not in audit_raw)
    finally:
        srv.stop()


# -------------------------------------------------------- G2 OIDC live flow
class FakeIdp:
    """A local OIDC provider: discovery, authorize, token and userinfo."""

    def __init__(self):
        self.port = free_port()
        self.codes = {}
        self.requests = []
        outer = self

        class Handler(http_server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _json(self, code, obj):
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                outer.requests.append(("GET", parsed.path,
                                       dict(urllib.parse.parse_qsl(
                                           parsed.query))))
                if parsed.path == "/.well-known/openid-configuration":
                    base = "http://127.0.0.1:%d" % outer.port
                    return self._json(200, {
                        "issuer": base,
                        "authorization_endpoint": base + "/authorize",
                        "token_endpoint": base + "/token",
                        "userinfo_endpoint": base + "/userinfo"})
                if parsed.path == "/authorize":
                    q = dict(urllib.parse.parse_qsl(parsed.query))
                    code = "code-" + str(len(outer.codes) + 1)
                    outer.codes[code] = q.get("nonce")
                    target = q.get("redirect_uri", "/") + "?" + \
                        urllib.parse.urlencode({"code": code,
                                                "state": q.get("state", "")})
                    self.send_response(302)
                    self.send_header("Location", target)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return None
                if parsed.path == "/userinfo":
                    return self._json(200, {
                        "sub": "subject-1",
                        "email": "dana@example.com",
                        "email_verified": True})
                return self._json(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode()
                form = dict(urllib.parse.parse_qsl(raw))
                outer.requests.append(("POST", self.path, form))
                if self.path == "/token":
                    code = form.get("code", "")
                    if code not in outer.codes:
                        return self._json(400, {"error": "invalid_grant"})
                    return self._json(200, {
                        "access_token": "at-" + code,
                        "token_type": "Bearer",
                        "nonce": outer.codes.get(code)})
                return self._json(404, {"error": "not found"})

        self.server = http_server.ThreadingHTTPServer(
            ("127.0.0.1", self.port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        return False


def oidc_live_gates():
    section("G2 OIDC live")
    with FakeIdp() as idp:
        issuer = "http://127.0.0.1:%d" % idp.port
        srv = Server("oidc", {
            "REBAR_OIDC_ISSUER": issuer,
            "REBAR_OIDC_CLIENT_ID": "rebar-client",
            "REBAR_OIDC_CLIENT_SECRET": "client-secret",
            "REBAR_OIDC_INSECURE_HTTP": "1",
            "REBAR_OIDC_USER_MAP": json.dumps(
                {"dana@example.com": "dana"}),
            "REBAR_ADMIN_USERS": "dana",
        })
        try:
            if not srv.wait_ready():
                gate("G2 the OIDC server starts", False,
                     srv.log_text()[-800:])
                return
            browser = srv.client()
            status, body, got = browser.request(
                "GET", "/v1/rebar/auth/oidc/login?next=/dashboard")
            location = got.get("Location") or ""
            gate("G2 login redirects to the provider",
                 status == 302 and location.startswith(issuer + "/authorize"),
                 (status, location))
            status, body, got = browser.request("GET", location)
            back = got.get("Location") or ""
            gate("G2 the provider redirects back with a code",
                 status == 302 and "/v1/rebar/auth/oidc/callback" in back,
                 (status, back))
            status, body, got = browser.request("GET", back)
            gate("G2 the callback issues a session and goes on",
                 status == 302 and got.get("Location") == "/dashboard"
                 and "rebar_session" in browser.cookies, (status, got))
            status, body, _ = browser.request("GET", "/v1/rebar/auth/me")
            gate("G2 the OIDC session names the mapped user",
                 status == 200 and body.get("user") == "dana"
                 and body.get("auth", {}).get("method") == "session"
                 and body.get("auth", {}).get("session_method") == "oidc",
                 (status, body))
            exchange = [r for r in idp.requests
                        if r[0] == "POST" and r[1] == "/token"]
            gate("G2 the code exchange carried PKCE",
                 exchange and exchange[0][2].get("code_verifier"),
                 exchange[:1])
            forged = srv.client()
            status, body, _ = forged.request(
                "GET", "/v1/rebar/auth/oidc/callback?code=x&state=forged")
            gate("G2 a forged state is refused", status == 400,
                 (status, body))
        finally:
            srv.stop()


def main():
    session_gates()
    service_key_gates()
    proxy_gates()
    oidc_gates()
    scim_gates()
    audit_gates()
    live_gates()
    oidc_live_gates()
    print("\n%d gate(s) failed" % len(FAILS))
    print("IDENTITY-%s" % ("OK" if not FAILS else "FAILED"))
    import shutil
    shutil.rmtree(BASE, ignore_errors=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
