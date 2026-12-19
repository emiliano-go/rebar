"""End to end: an organisation server, a remote client, and a local install.

Two real rebar-api processes on throwaway ports and data roots:

  * the organisation server runs in server mode with OIDC/SCIM configured,
    an exact origin list, a join policy and deployment quotas;
  * the local install runs with no profile at all, to prove that the default
    did not change and that a server-only policy is not applied there.

A remote client is the third participant, and it is just HTTP: discovery
before login, enrollment after it, an invite to join, and the org header on
every tenant-scoped call. The security gates are as important as the happy
path: no secret in discovery, no foreign origin, no cross-tenant record, no
plaintext invite code on disk.

Run: python3 tool_system/server_mode_api_test.py
"""
import http.client as http_client
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
MCP_HOME = os.environ.get("REBAR_MCP_HOME") or os.path.join(
    os.path.dirname(ROOT), "rebar-mcp")
os.environ.setdefault("REBAR_MCP_HOME", MCP_HOME)
sys.path.insert(0, os.path.join(ROOT, "integrations"))
from rebar_server import ServerDiscoveryError, probe_server  # noqa: E402

TOK_A, TOK_B, TOK_C, TOK_R = "tok-a", "tok-b", "tok-c", "tok-r"
TOK_L, TOK_M = "tok-l", "tok-m"
OIDC_SECRET = "oidc-secret-e2e"
SCIM_SECRET = "scim-secret-e2e"
FASTPATH = os.environ.get("REBAR_FASTPATH_LIB") or ""

PASS = 0
FAIL = 0
SKIP = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s :: %s" % (name, str(detail)[:500]))


def skip(name, why):
    global SKIP
    SKIP += 1
    print("SKIP %s :: %s" % (name, why))


def free_port():
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
    finally:
        sock.close()


class Server:
    """One real rebar-api child, with its own root, port and log."""

    def __init__(self, label, env_extra):
        self.label = label
        self.root = tempfile.mkdtemp(prefix="rebar_server_e2e_%s_" % label)
        self.port = free_port()
        self.log_path = os.path.join(self.root, "server.log")
        self.log = open(self.log_path, "w", encoding="utf-8")
        env = {
            "REBAR_DATA_ROOT": self.root,
            "REBAR_API_PORT": str(self.port),
            "REBAR_MCP_HOME": MCP_HOME,
            "REBAR_TOTEM": "0",
            "REBAR_TICK": "0",
            "REBAR_DECODER": "0",
            "REBAR_RATE_PER_MIN": "0",
            "REBAR_REQUEST_TIMEOUT": "20",
            "PYTHONPATH": os.pathsep.join(
                [HERE, ROOT, os.path.join(ROOT, "tool_system")]),
        }
        if FASTPATH:
            env["REBAR_FASTPATH_LIB"] = FASTPATH
        env.update(env_extra)
        self.env = env
        self.proc = subprocess.Popen(
            [PY, os.path.join(HERE, "rebar_api.py")], env=env,
            stdout=self.log, stderr=subprocess.STDOUT, cwd=HERE,
            stdin=subprocess.DEVNULL)

    def wait_ready(self, seconds=120):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False
            code, _obj, _headers = self.request("GET", "/healthz", timeout=3)
            if code == 200:
                return True
            time.sleep(0.2)
        return False

    def request(self, method, path, body=None, token=None, headers=None,
                timeout=120):
        conn = http_client.HTTPConnection("127.0.0.1", self.port,
                                          timeout=timeout)
        sent = dict(headers or {})
        if token:
            sent["Authorization"] = "Bearer %s" % token
        data = None if body is None else json.dumps(body).encode()
        if data is not None:
            sent["Content-Type"] = "application/json"
        try:
            conn.request(method, path, body=data, headers=sent)
            response = conn.getresponse()
            raw = response.read()
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = raw.decode("utf-8", "replace")
            return (response.status, parsed,
                    {k.lower(): v for k, v in response.getheaders()})
        except Exception as exc:  # noqa: BLE001 - a dead socket is a result
            return 0, "%s: %s" % (type(exc).__name__, exc), {}
        finally:
            conn.close()

    def log_tail(self, lines=40):
        try:
            with open(self.log_path, encoding="utf-8",
                      errors="replace") as fh:
                return "".join(fh.readlines()[-lines:])
        except OSError:
            return ""

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(15)
        except Exception:  # noqa: BLE001
            self.proc.kill()
        self.log.close()


# ------------------------------------------------------- the two profiles
SERVER_ENV = {
    "REBAR_SERVER_MODE": "server",
    "REBAR_SERVER_NAME": "Acme Rebar",
    "REBAR_SERVER_URL": "https://rebar.acme.test",
    "REBAR_SERVER_DASHBOARD_URL": "https://app.acme.test",
    "REBAR_ALLOWED_ORIGINS": "https://dash.acme.test,http://evil.example/path",
    "REBAR_JOIN_POLICY": "invite",
    "REBAR_SERVER_MAX_ORGS": "1",
    "REBAR_SERVER_MAX_MEMBERS": "2",
    "REBAR_SERVER_JOIN_RATE": "50",
    "REBAR_OIDC_ISSUER": "https://idp.acme.test",
    "REBAR_OIDC_CLIENT_ID": "rebar-web",
    "REBAR_OIDC_CLIENT_SECRET": OIDC_SECRET,
    "REBAR_OIDC_SCOPES": "openid email profile",
    "REBAR_SCIM_TOKEN": SCIM_SECRET,
    "REBAR_API_KEYS": json.dumps({TOK_A: "alice", TOK_B: "bob",
                                 TOK_C: "carol", TOK_R: "root"}),
    "REBAR_ADMIN_USERS": "root",
    "REBAR_PROXY_TOKEN": "proxy-e2e",
}

LOCAL_ENV = {
    # A server-only setting must not change a local install's behaviour.
    "REBAR_ALLOWED_ORIGINS": "https://should-be-ignored.example",
    "REBAR_JOIN_POLICY": "closed",
    "REBAR_SERVER_JOIN_RATE": "3",
    "REBAR_API_KEYS": json.dumps({TOK_L: "linda", TOK_M: "marta"}),
    "REBAR_ADMIN_USERS": "linda",
}

SERVER = Server("org", SERVER_ENV)
LOCAL = Server("local", LOCAL_ENV)

try:
    if not SERVER.wait_ready() or not LOCAL.wait_ready():
        print("SERVER-LOG\n" + SERVER.log_tail())
        print("LOCAL-LOG\n" + LOCAL.log_tail())
        raise SystemExit("a server did not become ready")

    # -- A discovery: before login, from a URL alone -------------------
    code, doc, headers = SERVER.request("GET", "/.well-known/rebar")
    gate("A discovery needs no credential", code == 200 and isinstance(doc, dict),
         (code, doc))
    if not isinstance(doc, dict):
        doc = {}
    gate("A discovery names the schema and the deployment",
         doc.get("schema") == "rebar.server/1" and doc.get("mode") == "server",
         doc.get("schema"))
    server_info = doc.get("server") or {}
    gate("A discovery carries identity, name, URLs and version",
         str(server_info.get("id", "")).startswith("srv_")
         and server_info.get("name") == "Acme Rebar"
         and server_info.get("url") == "https://rebar.acme.test"
         and server_info.get("dashboard_url") == "https://app.acme.test"
         and bool(server_info.get("version")), server_info)
    caps = doc.get("capabilities") or {}
    gate("A server mode is multi-tenant and offers orgs",
         caps.get("multi_tenant") is True and caps.get("orgs") is True
         and caps.get("oidc") is True and caps.get("scim") is True, caps)
    gate("A join policy is invite",
         (doc.get("join") or {}).get("policy") == "invite"
         and (doc.get("join") or {}).get("invite_required") is True,
         doc.get("join"))
    limits = doc.get("limits") or {}
    gate("A limits are advertised",
         limits.get("max_orgs") == 1
         and limits.get("max_members_per_org") == 2, limits)
    origins = (doc.get("cors") or {}).get("allowed_origins") or []
    gate("A only exact configured origins are advertised",
         "https://dash.acme.test" in origins
         and "https://rebar.acme.test" in origins
         and "https://app.acme.test" in origins
         and "http://evil.example/path" not in origins
         and all(origin.startswith("https://") for origin in origins),
         origins)
    oidc = (doc.get("auth") or {}).get("oidc") or {}
    gate("A OIDC is advertised by public client settings",
         oidc.get("enabled") is True and oidc.get("issuer")
         == "https://idp.acme.test" and oidc.get("client_id") == "rebar-web",
         oidc)
    raw = json.dumps(doc)
    leaked = [value for value in (OIDC_SECRET, SCIM_SECRET, TOK_A, TOK_R,
                                 SERVER.root) if value in raw]
    gate("A discovery leaks no secret, key or data path", leaked == [], leaked)
    gate("A discovery carries no user or organisation",
         "alice" not in raw and "carol" not in raw
         and "acme-corp" not in raw, raw[:200])
    code, same, _ = SERVER.request("GET", "/v1/rebar/server")
    gate("A the versioned discovery path answers the same server",
         code == 200 and (same.get("server") or {}).get("id")
         == server_info.get("id"), (code, same))
    code, health, _ = SERVER.request("GET", "/healthz")
    gate("A health stays unauthenticated and cheap", code == 200
         and health.get("ok") is True, (code, health))
    found = probe_server("http://127.0.0.1:%d" % SERVER.port)
    gate("A the remote client validates URL, schema and capabilities",
         found.get("schema") == "rebar.server/1"
         and found.get("capabilities", {}).get("orgs") is True
         and found.get("join", {}).get("policy") == "invite", found.get("mode"))
    try:
        probe_server("http://127.0.0.1:%d/not-an-origin" % SERVER.port)
        refused = False
    except ServerDiscoveryError:
        refused = True
    gate("A the remote client refuses a path-bearing server URL", refused)

    # -- B CORS is exact, never a wildcard ------------------------------
    code, _body, headers = SERVER.request(
        "OPTIONS", "/v1/chat/completions",
        headers={"Origin": "https://dash.acme.test"})
    gate("B a listed origin passes preflight",
         code == 204
         and headers.get("access-control-allow-origin")
         == "https://dash.acme.test"
         and headers.get("access-control-allow-credentials") == "true",
         (code, headers))
    code, _body, headers = SERVER.request(
        "OPTIONS", "/v1/chat/completions",
        headers={"Origin": "https://evil.example"})
    gate("B an unlisted origin fails preflight with no header",
         code == 403 and "access-control-allow-origin" not in headers,
         (code, headers))
    code, _body, headers = SERVER.request(
        "GET", "/.well-known/rebar", headers={"Origin": "https://evil.example"})
    gate("B an unlisted browser origin gets no CORS header",
         code == 200 and "access-control-allow-origin" not in headers,
         headers)
    code, _body, headers = SERVER.request(
        "GET", "/.well-known/rebar",
        headers={"Origin": "https://dash.acme.test"})
    gate("B a listed browser origin gets exactly itself",
         headers.get("access-control-allow-origin")
         == "https://dash.acme.test", headers)

    # -- C identity and enrollment state ------------------------------
    code, body, _ = SERVER.request("GET", "/v1/rebar/me")
    gate("C no key is 401", code == 401, (code, body))
    code, body, _ = SERVER.request("GET", "/v1/rebar/me", token=TOK_A)
    # /me carries the whole discovery document, so the identity is nested.
    got_id = ((body.get("server") or {}).get("server") or {}).get("id") \
        if isinstance(body, dict) and isinstance(body.get("server"), dict) \
        else None
    c1, c2 = code == 200, body.get("user") == "alice"
    c3 = got_id == server_info.get("id")
    gate("C a key names its person and the server", c1 and c2 and c3,
         (c1, c2, c3, repr(server_info.get("id")), repr(got_id)))
    code, body, _ = SERVER.request(
        "GET", "/v1/rebar/me", token=TOK_A,
        headers={"X-Rebar-User": "root"})
    gate("C an unproven identity header cannot become root",
         code == 200 and body.get("user") == "alice", (code, body))
    code, body, _ = SERVER.request("GET", "/v1/rebar/enroll", token=TOK_A)
    gate("C enrollment reports the wizard's steps",
         code == 200 and body.get("ok") is True
         and set((body.get("onboarding") or {}).get("required") or [])
         == {"profile", "org", "scope"}, (code, body))
    ident_path = os.path.join(SERVER.root, "_server", "server.json")
    gate("C server identity is a private file",
         os.path.isfile(ident_path)
         and stat.S_IMODE(os.stat(ident_path).st_mode) == 0o600, ident_path)

    # -- D create an organisation, then hit the deployment quota -------
    code, body, _ = SERVER.request(
        "POST", "/v1/rebar/enroll",
        {"action": "create_org", "name": "Acme Corp"}, token=TOK_A)
    gate("D enrollment creates an organisation",
         code == 200 and (body.get("result") or {}).get("org", {}).get("id")
         == "acme-corp", (code, body))
    code, body, _ = SERVER.request(
        "GET", "/v1/rebar/orgs/acme-corp", token=TOK_B)
    gate("D a non-member cannot read the organisation", code == 403,
         (code, body))
    code, body, _ = SERVER.request(
        "POST", "/v1/rebar/enroll",
        {"action": "create_org", "name": "Second Corp"}, token=TOK_A)
    gate("D the deployment's org quota is enforced",
         code == 409 and (body.get("code") == "quota_exceeded"),
         (code, body))

    # -- E invite, join, and the member quota ---------------------------
    code, body, _ = SERVER.request(
        "POST", "/v1/rebar/orgs/acme-corp/invites",
        {"role": "member", "max_uses": 5}, token=TOK_A)
    invite = body.get("code") if isinstance(body, dict) else None
    gate("E the owner mints an invite", code == 200 and bool(invite),
         (code, body))
    code, body, _ = SERVER.request(
        "POST", "/v1/rebar/enroll", {"action": "join", "code": invite},
        token=TOK_B)
    gate("E a new user joins with the code",
         code == 200 and any(org.get("id") == "acme-corp"
                             for org in body.get("orgs") or []),
         (code, body))
    code, body, _ = SERVER.request(
        "POST", "/v1/rebar/enroll", {"action": "join", "code": "not-a-code"},
        token=TOK_C)
    gate("E a wrong code is refused without echoing it",
         code == 404 and "not-a-code" not in json.dumps(body), (code, body))
    code, body, _ = SERVER.request(
        "POST", "/v1/rebar/orgs/join", {"org": "acme-corp"}, token=TOK_C)
    gate("E the invite policy refuses an open join without a code",
         code == 403 and (body.get("code") == "invite_required"),
         (code, body))
    code, body, _ = SERVER.request(
        "POST", "/v1/rebar/enroll", {"action": "join", "code": invite},
        token=TOK_C)
    gate("E the deployment's member quota is enforced",
         code == 409 and body.get("code") == "quota_exceeded", (code, body))
    invites_raw = open(os.path.join(SERVER.root, "orgs", "acme-corp",
                                    "invites.json"), encoding="utf-8").read()
    audit_raw = open(os.path.join(SERVER.root, "orgs", "acme-corp",
                                  "audit.jsonl"), encoding="utf-8").read()
    gate("E the invite code is stored hashed and never audited",
         invite not in invites_raw and invite not in audit_raw)
    code, body, _ = SERVER.request(
        "GET", "/scim/v2/Users", headers={"Authorization": "Bearer wrong"})
    gate("E SCIM refuses a wrong provisioning token", code == 401,
         (code, body))

    # -- F tenant isolation: one org turn, three readers ----------------
    if not FASTPATH:
        skip("F tenant isolation through a real turn",
            "REBAR_FASTPATH_LIB is not set: routing needs core-rs")
    else:
        code, body, _ = SERVER.request(
            "POST", "/v1/chat/completions",
            {"model": "rebar",
             "messages": [{"role": "user",
                           "content": "add milk to my shopping list"}]},
            token=TOK_B, headers={"X-Rebar-Org": "acme-corp"})
        gate("F a member runs a turn in the org", code == 200, (code, body))

        def records(token, org=None):
            headers = {"X-Rebar-Org": org} if org else None
            return SERVER.request("GET", "/v1/rebar/records", token=token,
                                  headers=headers)

        code, body, _ = records(TOK_A, "acme-corp")
        gate("F another member reads the org record",
             code == 200 and "milk" in json.dumps(body).lower(), (code, body))
        code, body, _ = records(TOK_B)
        gate("F the same person's personal workspace does not",
             code == 200 and "milk" not in json.dumps(body).lower(),
             (code, body))
        code, body, _ = records(TOK_C, "acme-corp")
        gate("F a non-member is refused the org scope",
             code == 403 and "milk" not in json.dumps(body).lower(),
             (code, body))
        code, body, _ = SERVER.request(
            "GET", "/v1/rebar/memory/recall?q=milk", token=TOK_C,
            headers={"X-Rebar-Org": "acme-corp"})
        gate("F the refusal covers memory reads too", code == 403,
             (code, body))

        def tree_has(path, needle):
            for dirpath, _dirs, files in os.walk(path):
                for name in files:
                    try:
                        with open(os.path.join(dirpath, name), "rb") as fh:
                            if needle.encode() in fh.read().lower():
                                return True
                    except OSError:
                        continue
            return False

        gate("F the org turn is on disk only under the org's tenant root",
             tree_has(os.path.join(SERVER.root, "orgs", "acme-corp"), "milk")
             and not tree_has(os.path.join(SERVER.root, "users", "bob"),
                              "milk"))

    # -- G operator view vs the public one -------------------------------
    code, body, _ = SERVER.request("GET", "/v1/rebar/server/config",
                                   token=TOK_R)
    admin = body.get("admin") if isinstance(body, dict) else {}
    named_root = admin.get("data_root") if isinstance(admin, dict) else None
    gate("G the operator view names root and tenant identity",
         code == 200 and named_root in (SERVER.root,
                                        os.path.realpath(SERVER.root)),
         (code, named_root))
    gate("G the operator view counts organisations and migration",
         admin.get("organisation_count") == 1
         and (admin.get("migration") or {}).get("migrated") is False,
         admin)
    gate("G the operator view warns about the OIDC redirect origin",
         any("OIDC redirect" in warning
             for warning in admin.get("warnings") or []),
         admin.get("warnings"))
    code, body, _ = SERVER.request("GET", "/v1/rebar/server/config",
                                   token=TOK_A)
    gate("G a non-admin cannot read the operator view", code == 403,
         (code, body))

    # -- H local mode is unchanged and still the default -----------------
    code, doc, _ = LOCAL.request("GET", "/.well-known/rebar")
    gate("H a local install discovers as local, not multi-tenant",
         code == 200 and doc.get("mode") == "local"
         and (doc.get("capabilities") or {}).get("multi_tenant") is False,
         (code, doc.get("mode") if isinstance(doc, dict) else doc))
    local_id = (doc.get("server") or {}).get("id", "") if isinstance(doc, dict) else ""
    gate("H a local identity is derived, not a deployment record",
         local_id.startswith("local_")
         and not os.path.exists(os.path.join(LOCAL.root, "_server",
                                            "server.json")), local_id)
    gate("H a server origin list is ignored in local mode",
         (doc.get("cors") or {}).get("allowed_origins") == [],
         (doc.get("cors") if isinstance(doc, dict) else None))
    code, _body, headers = LOCAL.request(
        "OPTIONS", "/v1/chat/completions",
        headers={"Origin": "https://should-be-ignored.example"})
    gate("H a remote browser origin is refused locally",
         code == 403 and "access-control-allow-origin" not in headers,
         (code, headers))
    code, _body, headers = LOCAL.request(
        "OPTIONS", "/v1/chat/completions",
        headers={"Origin": "http://127.0.0.1:3000"})
    gate("H the loopback dashboard still works",
         code == 204
         and headers.get("access-control-allow-origin")
         == "http://127.0.0.1:3000", (code, headers))
    code, body, _ = LOCAL.request(
        "POST", "/v1/rebar/enroll",
        {"action": "create_org", "name": "Local Org"}, token=TOK_L)
    gate("H the wizard works without a server profile",
         code == 200 and (body.get("result") or {}).get("org", {}).get("id")
         == "local-org", (code, body))
    code, body, _ = LOCAL.request(
        "POST", "/v1/rebar/orgs/local-org/invites",
        {"role": "member"}, token=TOK_L)
    local_invite = body.get("code") if isinstance(body, dict) else None
    code, body, _ = LOCAL.request(
        "POST", "/v1/rebar/invites/accept", {"code": local_invite},
        token=TOK_M)
    gate("H a server-only join policy does not apply locally",
         code == 200 and body.get("role") == "member", (code, body))
    codes = [LOCAL.request("POST", "/v1/rebar/enroll",
                           {"action": "join", "code": "bad-%d" % i},
                           token=TOK_M)[0] for i in range(8)]
    gate("H join attempts are rate limited", 429 in codes, codes)

finally:
    SERVER.stop()
    LOCAL.stop()

print("SERVER-MODE-API-DONE (%d passed, %d failed, %d skipped)"
      % (PASS, FAIL, SKIP))
sys.exit(0 if FAIL == 0 else 1)
