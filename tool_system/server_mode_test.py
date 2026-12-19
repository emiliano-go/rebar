"""Server profile: mode, identity, origins, limits, quotas and migration.

In process, against a throwaway data root: this suite pins the rules a
deployment relies on before any HTTP is involved, so an origin that must not
be trusted or a secret that must not be advertised fails here with the exact
value, not as a puzzling browser or curl result later.

Run: python3 tool_system/server_mode_test.py
"""
import json
import os
import stat
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import server_mode  # noqa: E402

PASS = 0
FAIL = 0

_ENV_KEYS = [
    "REBAR_SERVER_MODE", "REBAR_SERVER_ID", "REBAR_SERVER_NAME",
    "REBAR_SERVER_URL", "REBAR_SERVER_DASHBOARD_URL",
    "REBAR_ALLOWED_ORIGINS", "REBAR_SERVER_ALLOWED_ORIGINS",
    "REBAR_JOIN_POLICY", "REBAR_SERVER_JOIN_POLICY",
    "REBAR_SERVER_MAX_ORGS", "REBAR_SERVER_MAX_MEMBERS",
    "REBAR_SERVER_JOIN_RATE", "REBAR_SERVER_DISCOVERY_RATE",
    "REBAR_API_HOST", "REBAR_BIND_HOST", "REBAR_DATA_ROOT",
    "REBAR_TOOL_DATA", "REBAR_OIDC_ISSUER", "REBAR_OIDC_CLIENT_ID",
    "REBAR_OIDC_CLIENT_SECRET", "REBAR_OIDC_REDIRECT_URI",
    "REBAR_OIDC_SCOPES", "REBAR_SCIM_TOKEN",
    "REBAR_LOCAL_AUTH", "REBAR_LOCAL_USERS",
    "REBAR_LOCAL_AUTH_TOKEN", "REBAR_PROXY_TOKEN", "REBAR_API_KEY",
    "REBAR_API_KEYS", "REBAR_ALLOW_ANONYMOUS", "REBAR_RATE_PER_MIN",
    "REBAR_RATE_BURST", "REBAR_MAX_BODY", "REBAR_MAX_INFLIGHT",
    "REBAR_SESSION_TTL", "REBAR_VERSION",
]


def gate(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s :: %s" % (name, str(detail)[:500]))


class Env:
    """Set exactly the named variables for the block, restore afterwards."""

    def __init__(self, **values):
        self.values = values
        self.saved = {}

    def __enter__(self):
        for key in _ENV_KEYS:
            self.saved[key] = os.environ.get(key)
            os.environ.pop(key, None)
        for key, value in self.values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(value)
        return self

    def __exit__(self, *exc):
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        return False


ROOT = tempfile.mkdtemp(prefix="rebar_server_mode_")

# S1: local is the default, and it does not pretend to be multi-tenant.
with Env(REBAR_DATA_ROOT=ROOT):
    meta = server_mode.metadata()
    gate("S1 local is the default", server_mode.mode() == "local"
         and server_mode.is_server() is False, server_mode.mode())
    gate("S1 local metadata says local, not multi-tenant",
         meta["mode"] == "local"
         and meta["capabilities"]["multi_tenant"] is False
         and meta["capabilities"]["orgs"] is True, meta["mode"])
    gate("S1 loopback origin allowed, remote refused",
         server_mode.origin_allowed("http://127.0.0.1:3000")
         and server_mode.origin_allowed("http://localhost:5173")
         and not server_mode.origin_allowed("https://evil.example"),
         server_mode.allowed_origins())
    gate("S1 no identity file is written in local mode",
         not os.path.exists(server_mode.identity_path(ROOT)))
    gate("S1 local bind is loopback",
         server_mode.bind_host() == "127.0.0.1", server_mode.bind_host())

# S2: server mode is explicit, aliases are accepted, identity persists.
with Env(REBAR_DATA_ROOT=ROOT, REBAR_SERVER_MODE="multi-tenant",
         REBAR_SERVER_NAME="Acme Rebar",
         REBAR_SERVER_URL="https://rebar.acme.test",
         REBAR_SERVER_DASHBOARD_URL="https://app.acme.test"):
    gate("S2 server mode alias resolves", server_mode.mode() == "server")
    first = server_mode.ensure_identity(ROOT)
    path = server_mode.identity_path(ROOT)
    st = os.stat(path)
    gate("S2 identity file is 0600 in a 0700 directory",
         stat.S_IMODE(st.st_mode) == 0o600
         and stat.S_IMODE(os.stat(os.path.dirname(path)).st_mode) == 0o700,
         oct(stat.S_IMODE(st.st_mode)))
    second = server_mode.ensure_identity(ROOT)
    gate("S2 identity is stable", first["id"] == second["id"]
         and first["id"].startswith("srv_"), (first, second))
    meta = server_mode.metadata(ROOT)
    gate("S2 metadata carries identity, URL and version",
         meta["server"]["id"] == first["id"]
         and meta["server"]["name"] == "Acme Rebar"
         and meta["server"]["url"] == "https://rebar.acme.test"
         and meta["server"]["version"] == server_mode.version(),
         meta["server"])
    gate("S2 server metadata is multi-tenant",
         meta["mode"] == "server"
         and meta["capabilities"]["multi_tenant"] is True)
    gate("S2 public and dashboard origins are allowed",
         "https://rebar.acme.test" in meta["cors"]["allowed_origins"]
         and "https://app.acme.test" in meta["cors"]["allowed_origins"],
         meta["cors"])
    gate("S2 a server may bind a public interface",
         server_mode.bind_host() == "127.0.0.1")
    gate("S2 no filesystem path in public metadata",
         ROOT not in json.dumps(meta))

# S3: origins are exact, and widening is refused rather than normalised.
cases = {
    "https://dash.example": "https://dash.example",
    "https://dash.example:443": "https://dash.example",
    "http://dash.example:8080/": "http://dash.example:8080",
    "https://user:pw@dash.example": None,
    "https://dash.example/path": None,
    "null": None,
    "*": None,
    "https://*.example": None,
    "ftp://dash.example": None,
    "not a url": None,
    "": None,
}
for raw, want in cases.items():
    gate("S3 normalize %r" % raw, server_mode.normalize_origin(raw) == want,
         (server_mode.normalize_origin(raw), want))

origin_root = tempfile.mkdtemp(prefix="rebar_server_origins_")
with Env(REBAR_DATA_ROOT=origin_root, REBAR_SERVER_MODE="server",
         REBAR_ALLOWED_ORIGINS="https://dash.example, http://evil.example/x, *"):
    gate("S3 allowed origins are exact and invalid ones are dropped",
         server_mode.allowed_origins() == ["https://dash.example"],
         server_mode.allowed_origins())
    gate("S3 invalid origins are reported, not silently trusted",
         server_mode.invalid_origins() == ["http://evil.example/x", "*"],
         server_mode.invalid_origins())
    gate("S3 an unlisted origin is refused",
         not server_mode.origin_allowed("https://other.example"))
    gate("S3 a listed origin is allowed",
         server_mode.origin_allowed("https://dash.example"))

# S4: metadata is public. It may name the OIDC client, never a secret.
with Env(REBAR_DATA_ROOT=ROOT, REBAR_SERVER_MODE="server",
         REBAR_OIDC_ISSUER="https://idp.example",
         REBAR_OIDC_CLIENT_ID="rebar-client",
         REBAR_OIDC_CLIENT_SECRET="oidc-secret-value",
         REBAR_SCIM_TOKEN="scim-secret-value",
         REBAR_PROXY_TOKEN="proxy-secret-value",
         REBAR_API_KEY="api-secret-value",
         REBAR_LOCAL_AUTH="1", REBAR_LOCAL_USERS="ana",
         REBAR_LOCAL_AUTH_TOKEN="local-secret-value"):
    meta = server_mode.metadata(ROOT)
    blob = json.dumps(meta)
    leaked = [value for value in
              ("oidc-secret-value", "scim-secret-value", "proxy-secret-value",
               "api-secret-value", "local-secret-value") if value in blob]
    gate("S4 no credential appears in discovery", leaked == [], leaked)
    gate("S4 OIDC is advertised by its public client id",
         meta["auth"]["oidc"]["enabled"] is True
         and meta["auth"]["oidc"]["client_id"] == "rebar-client")
    gate("S4 SCIM is advertised as a capability only",
         meta["auth"]["scim"] == {"enabled": True}
         and "scim" in meta["capabilities"])
    gate("S4 local login is advertised without the user list",
         meta["auth"]["local"] == {"enabled": True, "users": 1,
                                   "login_url": "/v1/rebar/auth/local"},
         meta["auth"]["local"])

# S5/S6: policy and limits fail loudly on a typo instead of guessing.
with Env(REBAR_DATA_ROOT=ROOT, REBAR_JOIN_POLICY="open"):
    gate("S5 open join policy", server_mode.join_policy() == "open")
with Env(REBAR_DATA_ROOT=ROOT, REBAR_JOIN_POLICY="closed"):
    gate("S5 closed join policy", server_mode.join_policy() == "closed")
with Env(REBAR_DATA_ROOT=ROOT, REBAR_JOIN_POLICY="sometimes"):
    try:
        server_mode.join_policy()
        gate("S5 invalid join policy raises", False)
    except server_mode.ServerConfigError:
        gate("S5 invalid join policy raises", True)
with Env(REBAR_DATA_ROOT=ROOT, REBAR_SERVER_MAX_ORGS="3",
         REBAR_SERVER_MAX_MEMBERS="7", REBAR_SERVER_JOIN_RATE="9"):
    limits = server_mode.limits()
    gate("S6 limits are read", limits["max_orgs"] == 3
         and limits["max_members_per_org"] == 7
         and limits["join_rate_per_min"] == 9, limits)
with Env(REBAR_DATA_ROOT=ROOT, REBAR_SERVER_MAX_ORGS="-1"):
    try:
        server_mode.limits()
        gate("S6 a negative limit raises", False)
    except server_mode.ServerConfigError:
        gate("S6 a negative limit raises", True)

# S7: a public bind without any authentication is refused, not anonymous.
with Env(REBAR_DATA_ROOT=ROOT, REBAR_API_HOST="0.0.0.0"):
    gate("S7 local mode still binds loopback",
         server_mode.bind_host() == "127.0.0.1", server_mode.bind_host())
    gate("S7 loopback exposure is fine",
         server_mode.exposure_problem("127.0.0.1") is None)
with Env(REBAR_DATA_ROOT=ROOT, REBAR_SERVER_MODE="server",
         REBAR_API_HOST="0.0.0.0"):
    gate("S7 server mode honours the bind host",
         server_mode.bind_host() == "0.0.0.0", server_mode.bind_host())
    problem = server_mode.exposure_problem("0.0.0.0")
    gate("S7 a public bind without auth is refused", bool(problem), problem)
with Env(REBAR_DATA_ROOT=ROOT, REBAR_SERVER_MODE="server",
         REBAR_API_HOST="0.0.0.0", REBAR_API_KEY="k"):
    gate("S7 a key makes a public bind allowed",
         server_mode.exposure_problem("0.0.0.0") is None)
with Env(REBAR_DATA_ROOT=ROOT, REBAR_SERVER_MODE="server",
         REBAR_API_HOST="0.0.0.0", REBAR_ALLOW_ANONYMOUS="1"):
    gate("S7 anonymous is an explicit choice",
         server_mode.exposure_problem("0.0.0.0") is None)

# S8: deployment quotas count what exists and refuse at the cap.
quota_root = tempfile.mkdtemp(prefix="rebar_server_quota_")
for name in ("alpha", "beta"):
    os.makedirs(os.path.join(quota_root, "orgs", name))
with open(os.path.join(quota_root, "orgs", "alpha", "members.json"),
          "w", encoding="utf-8") as fh:
    json.dump({"members": {"ana": {}, "bo": {}}}, fh)
with Env(REBAR_DATA_ROOT=quota_root, REBAR_SERVER_MAX_ORGS="2"):
    gate("S8 org count includes existing organisations",
         server_mode.count_orgs(quota_root) == 2)
    refusal = server_mode.org_quota_refusal(quota_root)
    gate("S8 org quota refuses at the cap",
         refusal is not None and refusal["code"] == "quota_exceeded",
         refusal)
with Env(REBAR_DATA_ROOT=quota_root, REBAR_SERVER_MAX_ORGS="3"):
    gate("S8 org quota allows below the cap",
         server_mode.org_quota_refusal(quota_root) is None)
with Env(REBAR_DATA_ROOT=quota_root, REBAR_SERVER_MAX_MEMBERS="2"):
    gate("S8 member quota refuses at the cap",
         server_mode.member_quota_refusal("alpha", quota_root) is not None)
with Env(REBAR_DATA_ROOT=quota_root, REBAR_SERVER_MAX_MEMBERS="3"):
    gate("S8 member quota allows below the cap",
         server_mode.member_quota_refusal("alpha", quota_root) is None)
gate("S8 an unknown organisation does not crash the quota",
     server_mode.member_quota_refusal("missing", quota_root) is None)

# S9: an older identity document (or a legacy root file) migrates safely.
mig_root = tempfile.mkdtemp(prefix="rebar_server_migrate_")
with open(os.path.join(mig_root, "server.json"), "w", encoding="utf-8") as fh:
    json.dump({"server_id": "srv_legacy1234", "name": "Old"}, fh)
dry = server_mode.migrate(mig_root, apply=False)
gate("S9 dry run reports the migration and writes nothing",
     dry["migrated"] is True and dry["source"].endswith("server.json")
     and not os.path.exists(server_mode.identity_path(mig_root)), dry)
done = server_mode.migrate(mig_root, apply=True)
doc = json.load(open(server_mode.identity_path(mig_root), encoding="utf-8"))
gate("S9 apply preserves the id and fills the version",
     done["migrated"] is True and doc["version"] == 1
     and doc["server_id"] == "srv_legacy1234"
     and doc["name"] == "Old" and doc["public_url"] == "", doc)
gate("S9 migrated identity is private",
     stat.S_IMODE(os.stat(server_mode.identity_path(mig_root)).st_mode)
     == 0o600)
again = server_mode.migrate(mig_root, apply=False)
gate("S9 a current document is not migrated twice",
     again["migrated"] is False, again)

plain_root = tempfile.mkdtemp(prefix="rebar_server_plain_")
with open(os.path.join(plain_root, "server.json"), "w", encoding="utf-8") as fh:
    json.dump({"name": "some other tool"}, fh)
gate("S9 a legacy file without a server id is not adopted",
     server_mode.migrate(plain_root)["migrated"] is False)

corrupt_root = tempfile.mkdtemp(prefix="rebar_server_corrupt_")
os.makedirs(server_mode.server_dir(corrupt_root))
with open(server_mode.identity_path(corrupt_root), "w", encoding="utf-8") as fh:
    fh.write("{not json")
report = server_mode.migrate(corrupt_root)
gate("S9 a corrupt identity is reported, not overwritten",
     report["migrated"] is False and "unreadable" in report["reason"], report)
with Env(REBAR_DATA_ROOT=corrupt_root, REBAR_SERVER_MODE="server"):
    try:
        server_mode.ensure_identity(corrupt_root)
        gate("S9 server startup refuses a corrupt identity", False)
    except server_mode.ServerConfigError:
        gate("S9 server startup refuses a corrupt identity", True)
    gate("S9 the corrupt file is still there",
         open(server_mode.identity_path(corrupt_root), encoding="utf-8").read()
         == "{not json")

# S10: the version a client compares is overridable for a built artifact.
with Env(REBAR_DATA_ROOT=ROOT, REBAR_VERSION="9.9.9-test"):
    gate("S10 version override", server_mode.version() == "9.9.9-test")

print("SERVER-MODE-DONE (%d passed, %d failed)" % (PASS, FAIL))
sys.exit(0 if FAIL == 0 else 1)
