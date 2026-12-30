"""Deployment profile: is this Rebar a local workspace or an organisation server?

One engine serves both, so the difference is configuration, not code: a local
install is one person's workspace on loopback, an organisation server is a
multi-tenant deployment with a public URL, browser origins it may be read
from, a join policy and server-wide limits. This module is the one place that
resolves that profile, and it is deliberately boring:

  * ``local`` is the default. Nothing about an existing install changes
    unless ``REBAR_SERVER_MODE=server`` is set.
  * Discovery metadata is public by design (a client has to find the server
    before it can log in), so it carries capabilities, auth *public* client
    settings, join policy, origins and limits - never a secret, a member, an
    organisation list or a filesystem path.
  * An origin is allowed by exact scheme/host/port match. ``*``, ``null`` and
    a path-bearing origin are refused rather than normalised into something
    wider; loopback origins stay allowed because the local dashboard is the
    same page in both profiles.
  * Server identity lives beside the tenant data (``<data root>/_server``),
    is written atomically with 0600, and can be migrated from an older
    ``<data root>/server.json``.

The tenant boundary itself is not here: it is the per-organisation store in
core_py.tenant_store and the membership checks in rebar-mcp. This module only
decides what a deployment says about itself and what an operator may turn on.
"""
from core_py.loud import fell_back as _fell_back
import hashlib
import json
import os
import re
import tempfile
import time
import urllib.parse

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None

LOCAL = "local"
SERVER = "server"
MODES = (LOCAL, SERVER)
_SERVER_ALIASES = {"server", "org", "org-server", "organisation",
                   "organization", "multi-tenant", "multitenant", "saas"}
_LOCAL_ALIASES = {"local", "local-only", "standalone", "single", "single-user",
                  "dev", "development"}

JOIN_POLICIES = ("open", "invite", "closed")
DEFAULT_JOIN_POLICY = "invite"

IDENTITY_VERSION = 1
IDENTITY_DIR = "_server"
IDENTITY_FILE = "server.json"
SERVER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")
_NAME_RE = re.compile(r"^[^\x00-\x1f\x7f]{1,120}$")
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class ServerConfigError(ValueError):
    """An invalid server-mode setting, with the variable that carried it."""

    def __init__(self, name, message):
        super().__init__("%s: %s" % (name, message))
        self.name = name
        self.message = message


# ------------------------------------------------------------------ env
def _text(name, default=""):
    raw = os.environ.get(name)
    return default if raw is None else str(raw).strip()


def _first(*names, default=""):
    for name in names:
        value = _text(name)
        if value:
            return value
    return default


def _flag(name, default=False):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _csv(name):
    return [part.strip() for part in (_text(name) or "").split(",")
            if part.strip()]


def _number(name, default, minimum=0):
    raw = _text(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ServerConfigError(name, "must be a whole number, got %r" % raw)
    if value < minimum:
        raise ServerConfigError(name, "must be >= %d, got %d" % (minimum,
                                                                value))
    return value


# --------------------------------------------------------------- profile
def mode():
    """``local`` or ``server``, from REBAR_SERVER_MODE (local by default)."""
    raw = _text("REBAR_SERVER_MODE").lower()
    if not raw:
        return LOCAL
    if raw in _SERVER_ALIASES:
        return SERVER
    if raw in _LOCAL_ALIASES:
        return LOCAL
    raise ServerConfigError(
        "REBAR_SERVER_MODE",
        "must be local or server, got %r" % raw)


def is_server():
    return mode() == SERVER


def data_root():
    """The root that holds users/ and orgs/, resolved like the API does."""
    for name in ("REBAR_DATA_ROOT", "REBAR_TOOL_DATA"):
        value = _text(name)
        if value:
            return os.path.abspath(value)
    try:
        from rebartools import tool_ctl
        return os.path.abspath(tool_ctl.DATA)
    except Exception:  # noqa: BLE001 - a missing engine keeps a sane fallback
        _fell_back()
        return os.path.expanduser("~/.rebar")


def version():
    """The server version a client compares against its own."""
    env = _text("REBAR_VERSION")
    if env:
        return env
    if _DIST_VERSION:
        return _DIST_VERSION[0]
    declared = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml")
    if os.path.exists(declared):        # run from its checkout: the file that declares the version
        import tomllib
        with open(declared, "rb") as fh:
            _DIST_VERSION.append(tomllib.load(fh)["project"]["version"])
    else:                               # installed: its package says
        from importlib.metadata import version as _dist_version
        _DIST_VERSION.append(_dist_version("rebar"))
    return _DIST_VERSION[0]


_DIST_VERSION = []


def _valid_server_id(value):
    return isinstance(value, str) and bool(SERVER_ID_RE.match(value))


def _derived_id(root, kind):
    digest = hashlib.sha256(os.path.realpath(root).encode("utf-8")).hexdigest()
    return "%s_%s" % (kind, digest[:12])


# --------------------------------------------------------- server identity
def server_dir(root=None):
    return os.path.join(os.path.abspath(root or data_root()), IDENTITY_DIR)


def identity_path(root=None):
    return os.path.join(server_dir(root), IDENTITY_FILE)


def _read_identity(root):
    path = identity_path(root)
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except FileNotFoundError:
        return None, "missing"
    except (OSError, ValueError):
        return None, "unreadable"
    if not isinstance(doc, dict):
        return None, "unreadable"
    return doc, "file"


def _atomic_json(path, obj):
    """Write one JSON document atomically, 0600, in a 0700 directory."""
    directory = os.path.dirname(path)
    os.makedirs(directory, mode=0o700, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".server-", suffix=".json",
                              dir=directory)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _locked(directory):
    """A best-effort exclusive lock for identity migration/creation."""
    os.makedirs(directory, mode=0o700, exist_ok=True)
    handle = open(os.path.join(directory, ".lock"), "a+", encoding="utf-8")
    if fcntl is not None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    return handle


def ensure_identity(root=None, name=None):
    """Create the server identity file when server mode has none yet.

    Local mode never writes: a laptop's profile is not a deployment record.
    Env overrides are read, not persisted, so a container can set the name
    without mutating its data volume.
    """
    root = os.path.abspath(root or data_root())
    current, source = _read_identity(root)
    env_id = _text("REBAR_SERVER_ID")
    if env_id and not _valid_server_id(env_id):
        raise ServerConfigError("REBAR_SERVER_ID",
                                "must match %s" % SERVER_ID_RE.pattern)
    if not is_server():
        return identity(root)
    # A profile that cannot answer is a startup error, not a 500 on the first
    # request that happens to read it.
    if current is not None and int(current.get("version") or 0) >= IDENTITY_VERSION:
        join_policy()
        limits()
        return identity(root)
    lock = _locked(server_dir(root))
    try:
        current, source = _read_identity(root)
        if source == "unreadable":
            raise ServerConfigError(
                "REBAR_DATA_ROOT",
                "server identity %s is unreadable; move it aside or migrate it"
                % identity_path(root))
        join_policy()
        limits()
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        doc = dict(current or {})
        doc["version"] = IDENTITY_VERSION
        doc.setdefault("server_id",
                       env_id if _valid_server_id(env_id)
                       else "srv_%s" % os.urandom(8).hex())
        doc.setdefault("name", name or _text("REBAR_SERVER_NAME") or "Rebar")
        doc.setdefault("created_at", now)
        doc["updated_at"] = now
        if not doc.get("public_url"):
            doc["public_url"] = _text("REBAR_SERVER_URL")
        if not doc.get("dashboard_url"):
            doc["dashboard_url"] = _text("REBAR_SERVER_DASHBOARD_URL")
        _atomic_json(identity_path(root), doc)
        return _public_identity(doc, root)
    finally:
        lock.close()


def _public_identity(doc, root):
    mode_name = mode()
    env_id = _text("REBAR_SERVER_ID")
    server_id = (env_id if _valid_server_id(env_id) else
                 doc.get("server_id") if _valid_server_id(doc.get("server_id"))
                 else _derived_id(root, "srv" if mode_name == SERVER else "local"))
    name = _text("REBAR_SERVER_NAME") or doc.get("name") or "Rebar"
    return {
        "id": server_id,
        "name": str(name)[:120],
        "url": _text("REBAR_SERVER_URL") or doc.get("public_url") or "",
        "dashboard_url": (_text("REBAR_SERVER_DASHBOARD_URL")
                          or doc.get("dashboard_url") or ""),
        "version": version(),
    }


def identity(root=None):
    """The server's public identity; never writes and never fails open."""
    root = os.path.abspath(root or data_root())
    doc, _source = _read_identity(root)
    return _public_identity(doc or {}, root)


# ------------------------------------------------------------ public URLs
def normalize_origin(value):
    """One exact browser origin, or None when the value is not one.

    ``*``, ``null``, a path, a query or userinfo are all refused: each of them
    would have to be widened to become an origin, and widening is the bug.
    """
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or value == "null" or "*" in value:
        return None
    try:
        parsed = urllib.parse.urlsplit(value)
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    if parsed.username or parsed.password:
        return None
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        return None
    host = parsed.hostname.lower()
    if ":" in host:
        host = "[%s]" % host
    default = 443 if parsed.scheme == "https" else 80
    suffix = "" if port in (None, default) else ":%d" % port
    return "%s://%s%s" % (parsed.scheme, host, suffix)


def _valid_url(value):
    """A usable base URL (http/https, host, no credentials), or None."""
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip().rstrip("/")
    try:
        parsed = urllib.parse.urlsplit(value)
        parsed.port  # noqa: B018 - raises on a malformed port
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    if parsed.username or parsed.password:
        return None
    return value


def origin_of_url(value):
    """The origin part of a URL that may carry a path, or None."""
    try:
        parsed = urllib.parse.urlsplit(str(value or "").strip())
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    return normalize_origin("%s://%s" % (parsed.scheme, parsed.netloc))


def configured_origins():
    """Origins named by the operator, in order, invalid ones dropped."""
    raw = (_csv("REBAR_ALLOWED_ORIGINS")
           or _csv("REBAR_SERVER_ALLOWED_ORIGINS"))
    out = []
    for value in raw:
        origin = normalize_origin(value)
        if origin and origin not in out:
            out.append(origin)
    return out


def invalid_origins():
    raw = (_csv("REBAR_ALLOWED_ORIGINS")
           or _csv("REBAR_SERVER_ALLOWED_ORIGINS"))
    return [value for value in raw if normalize_origin(value) is None]


def allowed_origins():
    """Exact origins a browser page may read answers from.

    Server mode adds the public and dashboard origins to the operator list;
    local mode is loopback-only no matter what the environment says, because
    a local workspace has no remote page to trust.
    """
    if not is_server():
        return []
    out = []
    ident = identity()
    for value in configured_origins() + [
            origin_of_url(ident.get("url") or ""),
            origin_of_url(ident.get("dashboard_url") or "")]:
        if value and value not in out:
            out.append(value)
    return out


def _origin_is_loopback(origin):
    try:
        host = urllib.parse.urlsplit(origin).hostname or ""
    except ValueError:
        return False
    return host.lower() in _LOOPBACK_HOSTS


def origin_allowed(origin):
    """Whether this exact Origin header may read the answer."""
    normalized = normalize_origin(origin)
    if normalized is None:
        return False
    if _origin_is_loopback(normalized):
        return True
    if not is_server():
        return False
    return normalized in allowed_origins()


# ------------------------------------------------------- policy and limits
def join_policy():
    """Server-wide join restriction: open, invite (default) or closed."""
    raw = (_text("REBAR_JOIN_POLICY")
           or _text("REBAR_SERVER_JOIN_POLICY")
           or DEFAULT_JOIN_POLICY).lower()
    if raw not in JOIN_POLICIES:
        raise ServerConfigError(
            "REBAR_JOIN_POLICY",
            "must be open, invite or closed, got %r" % raw)
    return raw


def limits():
    """Server-wide caps, both advertised and enforced where noted.

    Per-organisation turn quotas and member caps are the engine's own
    settings; these are the limits of the deployment around them.
    """
    return {
        "max_orgs": _number("REBAR_SERVER_MAX_ORGS", 0),
        "max_members_per_org": _number("REBAR_SERVER_MAX_MEMBERS", 0),
        "join_rate_per_min": _number("REBAR_SERVER_JOIN_RATE", 20,
                                     minimum=1),
        "discovery_rate_per_min": _number(
            "REBAR_SERVER_DISCOVERY_RATE", 120, minimum=1),
        # The API's own knobs, read here so discovery does not have to import
        # the HTTP module (which would be a cycle).
        "rate_per_min": _number("REBAR_RATE_PER_MIN", 240),
        "rate_burst": _number("REBAR_RATE_BURST", 60),
        "max_body_bytes": _number("REBAR_MAX_BODY", 8 * 1024 * 1024),
        "max_inflight": _number("REBAR_MAX_INFLIGHT", 64, minimum=1),
        "session_ttl_s": _number("REBAR_SESSION_TTL", 43200, minimum=60),
    }


def bind_host():
    """The interface to bind: loopback unless a server profile says otherwise."""
    host = (_text("REBAR_API_HOST") or _text("REBAR_BIND_HOST")
            or "127.0.0.1")
    if not is_server() and host.lower() not in _LOOPBACK_HOSTS:
        return "127.0.0.1"
    return host


def _auth_configured():
    # Only a method that can authenticate a remote caller counts for a
    # public bind: SCIM provisions the directory but does not log a person
    # in, and REBAR_LOCAL_AUTH without a token is a loopback convenience.
    for name in ("REBAR_API_KEY", "REBAR_API_KEYS", "REBAR_PROXY_TOKEN",
                 "REBAR_OIDC_ISSUER", "REBAR_LOCAL_AUTH_TOKEN"):
        if _text(name):
            return True
    return False


def exposure_problem(host=None):
    """Why binding this interface would be unsafe, or None.

    A non-loopback bind with no authentication of any kind turns every
    workspace into an anonymous one. The explicit anonymous switch is the
    operator saying they know; silence is not.
    """
    host = (host or bind_host()).lower()
    if host in _LOOPBACK_HOSTS:
        return None
    if _auth_configured() or _flag("REBAR_ALLOW_ANONYMOUS"):
        return None
    return ("refusing to bind %s with no authentication configured: set "
            "REBAR_API_KEY/REBAR_API_KEYS, OIDC, a proxy token or "
            "REBAR_ALLOW_ANONYMOUS=1 for a throwaway server" % host)


# ------------------------------------------------------------- auth facts
def oidc_public():
    """What a client may know about the OIDC login, never its secret."""
    issuer = _text("REBAR_OIDC_ISSUER").rstrip("/")
    if not issuer:
        return {"enabled": False}
    out = {
        "enabled": True,
        "issuer": issuer,
        "client_id": _text("REBAR_OIDC_CLIENT_ID"),
        "redirect_uri": _text("REBAR_OIDC_REDIRECT_URI")
        or "http://127.0.0.1:%s/v1/rebar/auth/oidc/callback"
        % _text("REBAR_API_PORT", "8791"),
        "scopes": _text("REBAR_OIDC_SCOPES") or "openid email profile",
        "login_url": "/v1/rebar/auth/oidc/login",
        "callback_url": "/v1/rebar/auth/oidc/callback",
        "post_login": _text("REBAR_OIDC_POST_LOGIN", "/"),
    }
    return out


def scim_public():
    return {"enabled": bool(_text("REBAR_SCIM_TOKEN"))}


def local_auth_public():
    users = _csv("REBAR_LOCAL_USERS")
    return {"enabled": _flag("REBAR_LOCAL_AUTH")
            or bool(_text("REBAR_LOCAL_AUTH_TOKEN")),
            "users": len(users),
            "login_url": "/v1/rebar/auth/local"}


def capabilities():
    return {
        "orgs": True,
        "spaces": True,
        "acl": True,
        "invites": True,
        "service_keys": True,
        "sessions": True,
        "oidc": bool(_text("REBAR_OIDC_ISSUER")),
        "scim": bool(_text("REBAR_SCIM_TOKEN")),
        "local_auth": local_auth_public()["enabled"],
        "proxy_auth": bool(_text("REBAR_PROXY_TOKEN")),
        "multi_tenant": is_server(),
        "enrollment": True,
        "server_metadata": True,
    }


# --------------------------------------------------------------- metadata
def metadata(root=None):
    """The discovery document: public, stable, and free of secrets.

    This is what a remote client reads before it has a user: the version it
    must be compatible with, which auth flows exist, whether it may join an
    organisation, where the dashboard is, which origins a browser may come
    from, and the limits it will be held to.
    """
    ident = identity(root)
    policy = join_policy()
    caps = capabilities()
    return {
        "schema": "rebar.server/1",
        "mode": mode(),
        "server": ident,
        "capabilities": caps,
        "auth": {
            "methods": [name for name, on in (
                ("oidc", caps["oidc"]), ("local", caps["local_auth"]),
                ("session", True), ("service_key", True),
                ("api_key", bool(_text("REBAR_API_KEY")
                                 or _text("REBAR_API_KEYS"))),
                ("proxy", caps["proxy_auth"]),
                ("anonymous", _flag("REBAR_ALLOW_ANONYMOUS"))) if on],
            "oidc": oidc_public(),
            "scim": scim_public(),
            "local": local_auth_public(),
            "session": {"cookie": "rebar_session",
                        "ttl_s": limits()["session_ttl_s"]},
        },
        "join": {
            "policy": policy,
            "invite_required": policy != "open",
            "open_org_join": policy == "open",
            "invites_accepted": policy != "closed",
            "endpoints": {
                "enroll": "/v1/rebar/enroll",
                "invite_accept": "/v1/rebar/invites/accept",
                "orgs": "/v1/rebar/orgs",
            },
        },
        "dashboard": {"url": ident.get("dashboard_url") or ""},
        "cors": {"allowed_origins": allowed_origins()},
        "limits": limits(),
        "endpoints": {
            "discovery": "/.well-known/rebar",
            "health": "/healthz",
            "me": "/v1/rebar/me",
            "enroll": "/v1/rebar/enroll",
            "orgs": "/v1/rebar/orgs",
            "invite_accept": "/v1/rebar/invites/accept",
            "oidc_login": "/v1/rebar/auth/oidc/login",
            "scim": "/scim/v2" if caps["scim"] else None,
            "chat": "/v1/chat/completions",
        },
    }


def warnings(root=None):
    """Configuration that is legal but probably not what the operator meant."""
    out = []
    if _read_identity(root)[1] == "unreadable":
        out.append("the server identity file is unreadable: migrate it or "
                   "move it aside")
    for value in invalid_origins():
        out.append("REBAR_ALLOWED_ORIGINS ignores %r: not an exact "
                   "http(s) origin" % value)
    ident = identity(root)
    url = _valid_url(ident.get("url") or "")
    dash = _valid_url(ident.get("dashboard_url") or "")
    if is_server() and not url:
        out.append("server mode has no REBAR_SERVER_URL: discovery will "
                   "advertise no public URL")
    if url and url.startswith("http://") and not _origin_is_loopback(url):
        out.append("REBAR_SERVER_URL is http on a non-loopback host: use "
                   "https in front of a real deployment")
    if dash:
        origin = origin_of_url(dash)
        if origin and origin not in allowed_origins():
            out.append("the dashboard origin %s is not in the allowed "
                       "origins" % origin)
    oidc = oidc_public()
    if oidc.get("enabled") and oidc.get("redirect_uri"):
        origin = origin_of_url(oidc["redirect_uri"])
        if origin and origin not in allowed_origins():
            out.append("the OIDC redirect origin %s is not in the allowed "
                       "origins" % origin)
    if not is_server():
        host = (_text("REBAR_API_HOST") or _text("REBAR_BIND_HOST"))
        if host and host.lower() not in _LOOPBACK_HOSTS:
            out.append("local mode binds loopback: %s is ignored" % host)
        if _text("REBAR_SERVER_MODE"):
            out.append("REBAR_SERVER_MODE is not server: running local")
    return out


# ---------------------------------------------------------------- quotas
def orgs_root(root=None):
    return os.path.join(os.path.abspath(root or data_root()), "orgs")


def count_orgs(root=None):
    """Organisations on disk, including soft-deleted ones (they still exist).

    The tenant store's layout is the engine's, but the count is only a
    deployment quota, not an access decision: an unreadable directory counts
    as zero rather than refusing every create.
    """
    try:
        with os.scandir(orgs_root(root)) as entries:
            return sum(1 for entry in entries
                       if entry.is_dir(follow_symlinks=False)
                       and not entry.name.startswith("."))
    except OSError:
        return 0


def _member_count(root, org):
    path = os.path.join(orgs_root(root), str(org), "members.json")
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return None
    members = doc.get("members") if isinstance(doc, dict) else None
    return len(members) if isinstance(members, dict) else None


def _refusal(message):
    return {"ok": False, "code": "quota_exceeded", "error": message}


def org_quota_refusal(root=None):
    """A refusal dict when this deployment has no room for another org."""
    cap = limits()["max_orgs"]
    if cap <= 0:
        return None
    count = count_orgs(root)
    if count < cap:
        return None
    return _refusal("server organisation limit reached (%d)" % cap)


def member_quota_refusal(org, root=None, after_join=False):
    """A refusal dict when an organisation is at the deployment's ceiling.

    The engine has its own per-organisation ``max_members`` quota; this is the
    deployment's ceiling on top of it. It is checked on the paths that name an
    organisation; redeeming an invite is bounded by the engine's quota.
    """
    cap = limits()["max_members_per_org"]
    if cap <= 0 or not org:
        return None
    count = _member_count(root, org)
    if count is None:
        return None
    # Before a join the engine's own rule is "already at the cap refuses"
    # (len(members) >= cap). After one, the question is whether the join
    # pushed the organisation over it, so exactly cap members is fine.
    over = count > cap if after_join else count >= cap
    if over:
        return _refusal("server member limit reached for %s (%d)"
                        % (org, cap))
    return None


# -------------------------------------------------------------- migration
def migrate(root=None, apply=False):
    """Bring the server identity document to the current version.

    Version 0 is any older document (or a legacy ``<data root>/server.json``
    that named a server id). A migration keeps every existing key, fills the
    required ones, writes a ``.bak`` next to the file and is a dry run unless
    ``apply`` is true.
    """
    root = os.path.abspath(root or data_root())
    path = identity_path(root)
    legacy = os.path.join(root, "server.json")
    source = path
    doc, state = _read_identity(root)
    if doc is None and os.path.isfile(legacy):
        try:
            with open(legacy, encoding="utf-8") as fh:
                legacy_doc = json.load(fh)
        except (OSError, ValueError):
            legacy_doc = None
        if isinstance(legacy_doc, dict) and legacy_doc.get("server_id"):
            doc, source, state = legacy_doc, legacy, "legacy"
    if doc is None:
        return {"ok": True, "migrated": False, "path": path,
                "reason": "no server identity document" if state == "missing"
                else "server identity document is unreadable"}
    current = int(doc.get("version") or 0)
    if current >= IDENTITY_VERSION:
        return {"ok": True, "migrated": False, "path": path,
                "version": current}
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    new = dict(doc)
    new["version"] = IDENTITY_VERSION
    new.setdefault("server_id", "srv_%s" % os.urandom(8).hex())
    new.setdefault("name", "Rebar")
    new.setdefault("created_at", now)
    new.setdefault("updated_at", now)
    new.setdefault("public_url", "")
    new.setdefault("dashboard_url", "")
    backup = path + ".bak"
    result = {"ok": True, "migrated": True, "from": current,
              "to": IDENTITY_VERSION, "source": source, "path": path,
              "backup": backup, "applied": bool(apply)}
    if not apply:
        result["document"] = new
        return result
    os.makedirs(server_dir(root), mode=0o700, exist_ok=True)
    if os.path.isfile(path):
        with open(path, "rb") as fh:
            payload = fh.read()
        fd, tmp = tempfile.mkstemp(prefix=".server-bak-", dir=server_dir(root))
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
            os.replace(tmp, backup)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    lock = _locked(server_dir(root))
    try:
        _atomic_json(path, new)
    finally:
        lock.close()
    return result
