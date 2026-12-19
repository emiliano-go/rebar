"""Identity, sessions, service keys and provisioning for the REBAR API.

The HTTP surface used to have one notion of a caller: a bearer token from an
environment variable, a user name asserted by the dashboard proxy, or the
single CHAT_USER. This module is the layer that turns those into a principal
with a method, an optional session, and an explicit admin bit, and keeps the
small stores that need: sessions, hashed service keys, a SCIM directory and an
append-only auth audit under ``<data root>/_auth`` (0600, file-locked).

Design rules, each one a bug that is not allowed back:

  * A secret is written once and stored hashed. A service key keeps only its
    SHA-256 digest; a session token is signed and carries no secret at all.
  * An identity header is trusted only on a verified hop: the shared proxy
    secret *and* a source address inside REBAR_TRUSTED_PROXIES (loopback by
    default, since the engine binds loopback). Cloudflare Access headers are
    data at the engine, never an identity - only the dashboard proxy in front
    of it may translate one.
  * Admin is explicit. REBAR_ADMIN_USERS names operators; CHAT_USER is not one
    merely because it is the default workspace.
  * Revocation is durable. A revoked session id stays as a tombstone, so a
    replayed token is visible instead of merely invalid, and deactivating a
    person revokes every session and service key they hold.
  * Every auth decision that changes something writes one audit row, with
    secret-shaped fields removed before they reach the file.

Standard library only: the deployment interpreter is a venv with the model in
it and nothing else, and an identity layer that needs an install is missing on
the machine where it is needed.
"""
import base64
import contextlib
import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

# ------------------------------------------------------------------ names
# A workspace user name becomes a directory name, so it is one plain
# component. `org-<id>` is an organisation's shared workspace, not a person:
# an asserted identity must never read it without a membership check.
USER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,63}$")


def valid_user(name):
    """Whether a claimed user name is one this engine could have made."""
    return (isinstance(name, str) and bool(USER_NAME_RE.match(name))
            and name not in (".", "..")
            and not name.startswith("org-"))


class IdentityError(Exception):
    """A refused identity or provisioning operation, with an HTTP shape."""

    def __init__(self, code, message, status=400, headers=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.headers = dict(headers or {})

    def payload(self):
        return {"error": {"message": self.message, "code": self.code}}


# ---------------------------------------------------------------- config
def _flag(name, default=False):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _text(name, default=""):
    return (os.environ.get(name) or default).strip()


def _csv(name):
    return [part.strip() for part in (os.environ.get(name) or "").split(",")
            if part.strip()]


def data_root():
    """The served workspace root, resolved the way the API resolves it."""
    for name in ("REBAR_DATA_ROOT", "REBAR_TOOL_DATA"):
        root = (os.environ.get(name) or "").strip()
        if root:
            return root
    try:
        from rebartools import tool_ctl
        return tool_ctl.DATA
    except Exception:  # noqa: BLE001 - a missing engine keeps a sane fallback
        return os.path.expanduser("~/.rebar")


def auth_dir():
    """Where auth state lives: one directory, overridable for tests."""
    return _text("REBAR_AUTH_DIR") or os.path.join(data_root(), "_auth")


def session_ttl():
    try:
        return max(60, int(_text("REBAR_SESSION_TTL", "43200")))
    except ValueError:
        return 43200


def session_cookie_secure():
    return _flag("REBAR_SESSION_COOKIE_SECURE", False)


SESSION_COOKIE = "rebar_session"
OIDC_STATE_COOKIE = "rebar_oidc_state"
_SESSION_VERSION = "rs1"
_SECRET_WARNED = [False]


def session_secret():
    """The HMAC key for session and OIDC-state tokens.

    REBAR_SESSION_SECRET is the deployment answer and must be long. Without it
    (local use, a fresh checkout, a test) one secret is generated per auth
    directory and kept 0600, so sessions survive a restart without the process
    pretending it has a configured secret. The warning says which mode is on.
    """
    raw = _text("REBAR_SESSION_SECRET")
    if raw:
        if len(raw) < 32:
            raise IdentityError(
                "weak_session_secret",
                "REBAR_SESSION_SECRET must be at least 32 characters",
                500)
        return raw.encode("utf-8")
    path = os.path.join(auth_dir(), "session_secret")
    store = _JsonFile(path, lambda: {})
    with store.locked():
        try:
            with open(path, "rb") as fh:
                existing = fh.read().strip()
        except FileNotFoundError:
            existing = b""
        if existing:
            return existing
        made = secrets.token_urlsafe(48).encode()
        _write_bytes(path, made)
    if not _SECRET_WARNED[0]:
        _SECRET_WARNED[0] = True
        sys.stderr.write(
            "identity: REBAR_SESSION_SECRET is unset; using %s (dev fallback, "
            "set the variable in a deployment)\n" % path)
    return made


def trusted_proxy_networks():
    """Source networks from which an asserted identity header may be read."""
    return _csv("REBAR_TRUSTED_PROXIES") or ["127.0.0.0/8", "::1/128"]


def _ip_in(ip, network):
    """IPv4/IPv6 containment without a dependency."""
    import ipaddress
    try:
        return ipaddress.ip_address(ip) in ipaddress.ip_network(network,
                                                                strict=False)
    except ValueError:
        return False


def trusted_proxy_source(ip):
    if not ip:
        return False
    return any(_ip_in(ip, net) for net in trusted_proxy_networks())


def local_auth_enabled():
    """Whether the dev-only passwordless local login is on."""
    return _flag("REBAR_LOCAL_AUTH", False)


def local_auth_users():
    """Names a local login may become; empty means only CHAT_USER."""
    return _csv("REBAR_LOCAL_USERS")


def local_auth_token():
    """An optional secret for a local login from a non-loopback source."""
    return _text("REBAR_LOCAL_AUTH_TOKEN")


def scim_token():
    """The provisioning bearer; empty turns the SCIM surface off."""
    return _text("REBAR_SCIM_TOKEN")


def scim_actor():
    """The person group provisioning acts as; its org roles decide."""
    return _text("REBAR_SCIM_ACTOR")


# ----------------------------------------------------------------- audit
_SECRET_KEY_RE = re.compile(
    r"secret|token|password|credential|api[_-]?key|authorization|cookie|hash",
    re.I)
# A value that looks like a credential even under an innocent field name.
_SECRET_VALUE_RE = re.compile(r"^(rk|rs1|sk|ghp|gho|xox[abp])[_A-Za-z0-9.=-]{8,}$")
MAX_AUDIT_DETAIL = 240


def _clean_detail(value, depth=0):
    if depth > 3:
        return "<deep>"
    if isinstance(value, dict):
        out = {}
        for key, item in list(value.items())[:20]:
            if _SECRET_KEY_RE.search(str(key)):
                out[str(key)] = "<redacted>"
            else:
                out[str(key)[:60]] = _clean_detail(item, depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [_clean_detail(item, depth + 1) for item in value[:20]]
    if isinstance(value, str):
        if _SECRET_VALUE_RE.match(value):
            return "<redacted>"
        return value[:MAX_AUDIT_DETAIL]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:MAX_AUDIT_DETAIL]


def audit(event, outcome="ok", user=None, method=None, sid=None, ip=None,
          rid=None, detail=None):
    """Append one auth event to the audit log, never a secret.

    Auth decisions are the ones an incident review needs first, so this is a
    durable file rather than only a stderr line. A write failure is reported
    loudly and does not take the whole API down with it: a full disk must not
    turn every login into a 500.
    """
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "event": str(event), "outcome": str(outcome)}
    for key, value in (("user", user), ("method", method), ("sid", sid),
                       ("ip", ip), ("rid", rid)):
        if value:
            row[key] = str(value)[:80]
    if detail:
        row["detail"] = _clean_detail(detail)
    line = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    path = os.path.join(auth_dir(), "auth_audit.jsonl")
    try:
        os.makedirs(auth_dir(), mode=0o700, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError as exc:
        sys.stderr.write("identity: auth audit write failed (%s): %s\n"
                         % (type(exc).__name__, exc))
    if _flag("REBAR_AUTH_AUDIT_STDERR"):
        sys.stderr.write(line)
    return row


# ------------------------------------------------------------ file store
def _write_bytes(path, data, mode=0o600):
    """Atomically replace one file with bytes, keeping its mode."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, mode=0o700, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".auth-", dir=directory)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class _JsonFile:
    """One JSON document guarded by an advisory lock and an atomic write."""

    def __init__(self, path, empty):
        self.path = path
        self._empty = empty

    def read(self):
        try:
            with open(self.path, "rb") as fh:
                raw = fh.read()
        except FileNotFoundError:
            return self._empty()
        except OSError as exc:
            raise IdentityError("store_unreadable",
                                "cannot read %s: %s" % (self.path, exc), 500)
        try:
            doc = json.loads(raw or b"{}")
        except ValueError:
            raise IdentityError("store_corrupt",
                                "%s is not valid JSON" % self.path, 500)
        return doc if isinstance(doc, dict) else self._empty()

    @contextlib.contextmanager
    def locked(self):
        os.makedirs(os.path.dirname(self.path) or ".", mode=0o700,
                    exist_ok=True)
        fd = os.open(self.path + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def mutate(self, fn):
        """Read-modify-write under the lock; fn returns what the caller sees."""
        with self.locked():
            doc = self.read()
            out = fn(doc)
            _write_bytes(self.path,
                         json.dumps(doc, sort_keys=True,
                                    separators=(",", ":")).encode())
            return out


# ----------------------------------------------------------- service keys
SERVICE_KEY_RE = re.compile(r"^rk_([0-9a-f]{8})_([A-Za-z0-9_-]{16,})$")


def _key_hash(secret):
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def _public_key(record):
    return {key: record.get(key) for key in
            ("id", "prefix", "user", "label", "created", "expires", "revoked",
             "last_used")}


class ServiceKeyStore(_JsonFile):
    """Hashed bearer keys for a service or a person, never stored in clear."""

    def __init__(self, path):
        super().__init__(path, lambda: {"version": 1, "keys": {}})

    def create(self, user, label=None, expires_days=None, actor=None):
        if not valid_user(user):
            raise IdentityError("invalid_user",
                                "%r is not a workspace user name" % (user,))
        key_id = secrets.token_hex(4)
        secret = secrets.token_urlsafe(32)
        token = "rk_%s_%s" % (key_id, secret)
        now = int(time.time())
        try:
            days = float(expires_days) if expires_days not in (None, "") else 0
        except (TypeError, ValueError):
            raise IdentityError("invalid_expiry", "expires_days must be a number")
        record = {"id": key_id, "prefix": "rk_" + key_id,
                  "hash": _key_hash(secret), "user": user,
                  "label": str(label or "")[:64], "created": now,
                  "expires": int(now + days * 86400) if days > 0 else None,
                  "revoked": None, "last_used": None,
                  "actor": str(actor or "")[:64] or None}

        def add(doc):
            doc.setdefault("keys", {})[key_id] = record
            return _public_key(record)
        out = self.mutate(add)
        audit("service_key_created", user=user, detail={
            "prefix": record["prefix"], "label": record["label"],
            "actor": actor})
        return token, out

    def verify(self, token):
        match = SERVICE_KEY_RE.match(token or "")
        if not match:
            return None
        key_id, secret = match.group(1), match.group(2)
        doc = self.read()
        record = (doc.get("keys") or {}).get(key_id)
        if not isinstance(record, dict):
            audit("service_key_unknown", outcome="denied",
                  detail={"prefix": "rk_" + key_id})
            return None
        expected = str(record.get("hash") or "")
        if not hmac.compare_digest(expected, _key_hash(secret)):
            audit("service_key_bad_secret", outcome="denied",
                  detail={"prefix": record.get("prefix")})
            return None
        now = int(time.time())
        if record.get("revoked"):
            audit("service_key_revoked_use", outcome="denied",
                  user=record.get("user"),
                  detail={"prefix": record.get("prefix")})
            return None
        if record.get("expires") and int(record["expires"]) <= now:
            audit("service_key_expired", outcome="denied",
                  user=record.get("user"),
                  detail={"prefix": record.get("prefix")})
            return None
        if now - int(record.get("last_used") or 0) > 60:
            def touch(current):
                row = (current.get("keys") or {}).get(key_id)
                if row is not None:
                    row["last_used"] = now
                return None
            try:
                self.mutate(touch)
            except IdentityError:
                pass
        return {"user": record.get("user"), "id": key_id,
                "label": record.get("label")}

    def list(self, user=None):
        doc = self.read()
        rows = [_public_key(rec) for rec in (doc.get("keys") or {}).values()
                if isinstance(rec, dict)]
        if user is not None:
            rows = [row for row in rows if row.get("user") == user]
        return sorted(rows, key=lambda row: row.get("created") or 0)

    def revoke(self, key_id, actor=None):
        now = int(time.time())

        def drop(doc):
            record = (doc.get("keys") or {}).get(str(key_id))
            if record is None:
                return None
            record["revoked"] = now
            return _public_key(record)
        out = self.mutate(drop)
        if out:
            audit("service_key_revoked", user=out.get("user"),
                  detail={"prefix": out.get("prefix"), "actor": actor})
        return out

    def revoke_user(self, user, actor=None):
        now = int(time.time())

        def drop(doc):
            gone = []
            for record in (doc.get("keys") or {}).values():
                if record.get("user") == user and not record.get("revoked"):
                    record["revoked"] = now
                    gone.append(record.get("prefix"))
            return gone
        gone = self.mutate(drop)
        if gone:
            audit("service_keys_revoked_for_user", user=user,
                  detail={"prefixes": gone, "actor": actor})
        return gone


def service_key_store():
    return ServiceKeyStore(os.path.join(auth_dir(), "service_keys.json"))


# ---------------------------------------------------------------- sessions
def _b64e(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64d(text):
    if isinstance(text, str):
        text = text.encode("ascii")
    return base64.urlsafe_b64decode(text + b"=" * (-len(text) % 4))


def _sign_value(kind, payload):
    body = _b64e(json.dumps(payload, sort_keys=True,
                           separators=(",", ":")).encode())
    sig = _b64e(hmac.new(session_secret(), ("%s.%s" % (kind, body)).encode(),
                        hashlib.sha256).digest())
    return "%s.%s.%s" % (kind, body, sig)


def _unsign_value(kind, token):
    if not token or not isinstance(token, str):
        return None
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != kind:
        return None
    expected = _b64e(hmac.new(session_secret(),
                              ("%s.%s" % (kind, parts[1])).encode(),
                              hashlib.sha256).digest())
    if not hmac.compare_digest(parts[2], expected):
        return None
    try:
        payload = json.loads(_b64d(parts[1]))
    except (ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _ua_digest(user_agent):
    return hashlib.sha256((user_agent or "").encode("utf-8")).hexdigest()[:16]


class SessionStore(_JsonFile):
    """Signed session tokens plus durable revocation tombstones."""

    MAX_TOMBSTONES = 1000

    def __init__(self, path):
        super().__init__(path, lambda: {"version": 1, "sessions": {},
                                        "revoked": {}})

    def issue(self, user, method="local", ttl=None, ip=None, user_agent=None,
              locale=None):
        if not valid_user(user):
            raise IdentityError("invalid_user",
                                "%r is not a workspace user name" % (user,))
        ttl = int(ttl or session_ttl())
        now = int(time.time())
        sid = secrets.token_urlsafe(18)
        payload = {"v": 1, "sid": sid, "sub": user, "m": str(method)[:16],
                   "iat": now, "exp": now + ttl}
        token = _sign_value(_SESSION_VERSION, payload)
        record = {"user": user, "method": payload["m"], "created": now,
                  "expires": payload["exp"], "last_seen": now,
                  "ip": str(ip or "")[:64],
                  # The language this session's agent speaks. It is a
                  # server-side session setting, not part of the signed
                  # token, so it can change without reissuing the session.
                  "locale": str(locale or "")[:16],
                  "ua": _ua_digest(user_agent), "revoked": None}

        def add(doc):
            sessions = doc.setdefault("sessions", {})
            sessions[sid] = record
            _prune(doc, now)
            return record
        self.mutate(add)
        audit("session_issued", user=user, method=payload["m"], sid=sid,
              ip=ip)
        return token, payload

    def verify(self, token, ip=None, touch=True):
        payload = _unsign_value(_SESSION_VERSION, token)
        if payload is None:
            audit("session_bad_token", outcome="denied", ip=ip)
            return None
        sid = str(payload.get("sid") or "")
        user = payload.get("sub")
        exp = payload.get("exp")
        if (not sid or not valid_user(user) or not isinstance(exp, int)
                or payload.get("v") != 1):
            audit("session_malformed", outcome="denied", ip=ip)
            return None
        now = int(time.time())
        if exp <= now:
            audit("session_expired", outcome="denied", user=user, sid=sid,
                  ip=ip)
            return None
        doc = self.read()
        record = (doc.get("sessions") or {}).get(sid)
        if not isinstance(record, dict):
            if sid in (doc.get("revoked") or {}):
                audit("session_revoked_use", outcome="denied", user=user,
                      sid=sid, ip=ip)
            else:
                audit("session_unknown", outcome="denied", user=user, sid=sid,
                      ip=ip)
            return None
        if record.get("user") != user or int(record.get("expires") or 0) != exp:
            audit("session_mismatch", outcome="denied", user=user, sid=sid,
                  ip=ip)
            return None
        if int(record.get("expires") or 0) <= now or record.get("revoked"):
            audit("session_expired", outcome="denied", user=user, sid=sid,
                  ip=ip)
            return None
        if touch and now - int(record.get("last_seen") or 0) > 60:
            def seen(current):
                row = (current.get("sessions") or {}).get(sid)
                if row is not None:
                    row["last_seen"] = now
            try:
                self.mutate(seen)
            except IdentityError:
                pass
        return {"sid": sid, "user": user, "method": record.get("method"),
                "created": record.get("created"),
                "expires": record.get("expires"),
                "locale": record.get("locale") or ""}

    def revoke(self, sid, reason="logout", actor=None):
        now = int(time.time())

        def drop(doc):
            record = (doc.get("sessions") or {}).pop(str(sid), None)
            if record is None:
                return None
            record["revoked"] = now
            record["reason"] = str(reason)[:40]
            record["actor"] = str(actor or "")[:64] or None
            doc.setdefault("revoked", {})[str(sid)] = record
            _prune(doc, now)
            return record
        record = self.mutate(drop)
        if record:
            audit("session_revoked", user=record.get("user"), sid=sid,
                  detail={"reason": reason, "actor": actor})
        return record

    def revoke_user(self, user, reason="user_revoked", actor=None):
        now = int(time.time())

        def drop(doc):
            gone = []
            for sid, record in list((doc.get("sessions") or {}).items()):
                if record.get("user") != user:
                    continue
                doc["sessions"].pop(sid, None)
                record["revoked"] = now
                record["reason"] = str(reason)[:40]
                record["actor"] = str(actor or "")[:64] or None
                doc.setdefault("revoked", {})[sid] = record
                gone.append(sid)
            _prune(doc, now)
            return gone
        gone = self.mutate(drop)
        if gone:
            audit("sessions_revoked_for_user", user=user,
                  detail={"count": len(gone), "reason": reason,
                          "actor": actor})
        return gone

    def list(self, user=None):
        now = int(time.time())
        doc = self.read()
        rows = []
        for sid, record in (doc.get("sessions") or {}).items():
            if not isinstance(record, dict):
                continue
            if user is not None and record.get("user") != user:
                continue
            if int(record.get("expires") or 0) <= now:
                continue
            rows.append({"id": sid, "user": record.get("user"),
                         "method": record.get("method"),
                         "created": record.get("created"),
                         "expires": record.get("expires"),
                         "last_seen": record.get("last_seen"),
                         "locale": record.get("locale") or "",
                         "ip": record.get("ip")})
        return sorted(rows, key=lambda row: row.get("created") or 0)


def _prune(doc, now):
    sessions = doc.get("sessions") or {}
    for sid, record in list(sessions.items()):
        if int((record or {}).get("expires") or 0) <= now:
            sessions.pop(sid, None)
    revoked = doc.get("revoked") or {}
    if len(revoked) > SessionStore.MAX_TOMBSTONES:
        oldest = sorted(revoked, key=lambda sid: revoked[sid].get("revoked")
                        or 0)[:len(revoked) - SessionStore.MAX_TOMBSTONES]
        for sid in oldest:
            revoked.pop(sid, None)


def session_store():
    return SessionStore(os.path.join(auth_dir(), "sessions.json"))


def issue_session(user, method="local", ttl=None, ip=None, user_agent=None,
                  locale=None):
    """Issue one session token on the configured store."""
    return session_store().issue(user, method=method, ttl=ttl, ip=ip,
                                 user_agent=user_agent, locale=locale)


def verify_session(token, ip=None, touch=True):
    """The session a token names, or None; never raises for a bad token."""
    return session_store().verify(token, ip=ip, touch=touch)


def cookies(header):
    """Cookie header -> {name: value}; the last duplicate wins."""
    out = {}
    for part in (header or "").split(";"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def bearer(headers):
    raw = headers.get("Authorization") or ""
    if raw[:7].lower() != "bearer ":
        return ""
    return raw[7:].strip()


def request_session_token(headers):
    """The session token a request carries, bearer before cookie.

    An explicit Authorization header is the caller's statement about who it
    is; a browser cookie is ambient. Preferring the cookie let a stale
    dashboard session shadow a service key sent on the same request.
    """
    candidate = bearer(headers)
    if candidate.startswith(_SESSION_VERSION + "."):
        return candidate
    return cookie_session_token(headers)


def cookie_session_token(headers):
    return cookies(headers.get("Cookie")).get(SESSION_COOKIE) or ""


def looks_like_service_key(token):
    return bool(SERVICE_KEY_RE.match(token or ""))


def session_cookie(token, ttl=None, secure=None):
    ttl = int(ttl or session_ttl())
    secure = session_cookie_secure() if secure is None else secure
    return ("%s=%s; Path=/; HttpOnly; SameSite=Lax; Max-Age=%d%s"
            % (SESSION_COOKIE, token, ttl, "; Secure" if secure else ""))


def clear_session_cookie(secure=None):
    secure = session_cookie_secure() if secure is None else secure
    return ("%s=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0%s"
            % (SESSION_COOKIE, "; Secure" if secure else ""))


def state_cookie(value, max_age=600, secure=None):
    secure = session_cookie_secure() if secure is None else secure
    return ("%s=%s; Path=/; HttpOnly; SameSite=Lax; Max-Age=%d%s"
            % (OIDC_STATE_COOKIE, value, max_age,
               "; Secure" if secure else ""))


def clear_state_cookie(secure=None):
    return state_cookie("", 0, secure)


# ------------------------------------------------------------------ OIDC
class OidcConfig:
    """Operator-supplied OIDC settings, read at call time."""

    def __init__(self):
        self.issuer = _text("REBAR_OIDC_ISSUER").rstrip("/")
        if not self.issuer:
            raise IdentityError("oidc_not_configured",
                                "OIDC is not configured: set REBAR_OIDC_ISSUER",
                                404)
        self.client_id = _text("REBAR_OIDC_CLIENT_ID")
        if not self.client_id:
            raise IdentityError(
                "oidc_not_configured",
                "OIDC is half configured: REBAR_OIDC_CLIENT_ID is missing",
                503)
        self.client_secret = _text("REBAR_OIDC_CLIENT_SECRET")
        self.scopes = " ".join(_csv("REBAR_OIDC_SCOPES")
                               or ["openid", "email", "profile"])
        self.redirect_uri = _text(
            "REBAR_OIDC_REDIRECT_URI",
            "http://127.0.0.1:%s/v1/rebar/auth/oidc/callback"
            % _text("REBAR_API_PORT", "8791"))
        self.post_login = _text("REBAR_OIDC_POST_LOGIN", "/")
        self.user_claim = _text("REBAR_OIDC_USER_CLAIM", "email")
        self.allowed_domains = [part.lower().lstrip("@") for part in
                                _csv("REBAR_OIDC_ALLOWED_DOMAINS")]
        self.insecure_http = _flag("REBAR_OIDC_INSECURE_HTTP", False)
        self.timeout = 10

    def as_dict(self):
        return {"issuer": self.issuer, "client_id": self.client_id,
                "redirect_uri": self.redirect_uri,
                "scopes": self.scopes, "post_login": self.post_login,
                "user_claim": self.user_claim}


def oidc_config():
    """The configured OIDC client, or None when the deployment has none."""
    if not _text("REBAR_OIDC_ISSUER"):
        return None
    return OidcConfig()


def oidc_configured():
    """Whether an issuer is named, without validating the rest of the setup."""
    return bool(_text("REBAR_OIDC_ISSUER"))


_DISCOVERY = {}
_DISCOVERY_LOCK = threading.Lock()


def oidc_discovery(cfg):
    """The issuer's discovery document, cached for the process."""
    with _DISCOVERY_LOCK:
        cached = _DISCOVERY.get(cfg.issuer)
    if cached is not None:
        return cached
    url = cfg.issuer + "/.well-known/openid-configuration"
    if not cfg.insecure_http and not url.startswith("https://"):
        raise IdentityError("oidc_insecure", "OIDC issuer must be https "
                            "(REBAR_OIDC_INSECURE_HTTP=1 only for local tests)",
                            503)
    doc = _http_json(url, timeout=cfg.timeout)
    for key in ("authorization_endpoint", "token_endpoint"):
        if not isinstance(doc.get(key), str) or not doc[key]:
            raise IdentityError("oidc_bad_discovery",
                                "the issuer's discovery document has no %s"
                                % key, 502)
    if doc.get("issuer") and str(doc["issuer"]).rstrip("/") != cfg.issuer:
        raise IdentityError("oidc_bad_discovery",
                            "discovery issuer does not match REBAR_OIDC_ISSUER",
                            502)
    with _DISCOVERY_LOCK:
        _DISCOVERY[cfg.issuer] = doc
    return doc


def _http_json(url, data=None, headers=None, timeout=10):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(1024 * 1024)
            ctype = resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read(400).decode("utf-8", "replace")
        except Exception:  # noqa: BLE001 - the status is the useful part
            pass
        raise IdentityError("oidc_http_error",
                            "OIDC endpoint answered %s: %s"
                            % (exc.code, detail[:200]), 502)
    except (urllib.error.URLError, OSError) as exc:
        raise IdentityError("oidc_unreachable",
                            "cannot reach the OIDC endpoint: %s" % exc, 502)
    if "json" in ctype or raw[:1] in (b"{", b"["):
        try:
            return json.loads(raw)
        except ValueError:
            raise IdentityError("oidc_bad_response",
                                "the OIDC endpoint returned invalid JSON", 502)
    return raw.decode("utf-8", "replace")


def _pkce_pair():
    verifier = secrets.token_urlsafe(48)
    challenge = _b64e(hashlib.sha256(verifier.encode("ascii")).digest())
    return verifier, challenge


def oidc_start(next_path=None):
    """(authorization URL, state cookie) for the login redirect."""
    cfg = OidcConfig()
    discovery = oidc_discovery(cfg)
    state = secrets.token_urlsafe(24)
    nonce = secrets.token_urlsafe(24)
    verifier, challenge = _pkce_pair()
    now = int(time.time())
    payload = {"v": 1, "state": state, "nonce": nonce,
               "verifier": verifier,
               "next": str(next_path or cfg.post_login)[:300],
               "iat": now, "exp": now + 600}
    params = {"response_type": "code", "client_id": cfg.client_id,
              "redirect_uri": cfg.redirect_uri, "scope": cfg.scopes,
              "state": state, "nonce": nonce,
              "code_challenge": challenge, "code_challenge_method": "S256"}
    endpoint = discovery["authorization_endpoint"]
    sep = "&" if "?" in endpoint else "?"
    return endpoint + sep + urllib.parse.urlencode(params), \
        _sign_value("oidc", payload)


def oidc_finish(query, state_token, ip=None):
    """Complete a login: (user, claims, next path). Raises IdentityError."""
    cfg = OidcConfig()
    payload = _unsign_value("oidc", state_token)
    if payload is None:
        audit("oidc_bad_state", outcome="denied", ip=ip)
        raise IdentityError("oidc_state", "the login state is missing or "
                            "was not issued by this server", 400)
    if int(payload.get("exp") or 0) <= int(time.time()):
        audit("oidc_state_expired", outcome="denied", ip=ip)
        raise IdentityError("oidc_state", "the login state expired", 400)
    if not hmac.compare_digest(str(payload.get("state") or ""),
                               str(query.get("state") or "")):
        audit("oidc_state_mismatch", outcome="denied", ip=ip)
        raise IdentityError("oidc_state", "the login state does not match",
                            400)
    if query.get("error"):
        audit("oidc_provider_error", outcome="denied", ip=ip,
              detail={"error": str(query.get("error"))[:80]})
        raise IdentityError("oidc_denied",
                            "the identity provider refused the login: %s"
                            % str(query.get("error"))[:80], 401)
    code = str(query.get("code") or "")
    if not code:
        raise IdentityError("oidc_code", "the callback carries no code", 400)
    discovery = oidc_discovery(cfg)
    form = {"grant_type": "authorization_code", "code": code,
            "redirect_uri": cfg.redirect_uri,
            "code_verifier": payload.get("verifier") or "",
            "client_id": cfg.client_id}
    headers = {"Content-Type": "application/x-www-form-urlencoded",
               "Accept": "application/json"}
    if cfg.client_secret:
        pair = "%s:%s" % (cfg.client_id, cfg.client_secret)
        headers["Authorization"] = "Basic " + base64.b64encode(
            pair.encode("utf-8")).decode("ascii")
    token = _http_json(discovery["token_endpoint"],
                       data=urllib.parse.urlencode(form).encode(),
                       headers=headers, timeout=cfg.timeout)
    if not isinstance(token, dict):
        raise IdentityError("oidc_bad_response",
                            "the token endpoint returned no object", 502)
    userinfo_endpoint = discovery.get("userinfo_endpoint")
    access_token = token.get("access_token")
    if userinfo_endpoint and access_token:
        claims = _http_json(userinfo_endpoint, headers={
            "Authorization": "Bearer %s" % access_token,
            "Accept": "application/json"}, timeout=cfg.timeout)
        if not isinstance(claims, dict):
            raise IdentityError("oidc_bad_response",
                                "the userinfo endpoint returned no object",
                                502)
    elif token.get("id_token"):
        claims = _id_token_claims(str(token["id_token"]), discovery, cfg,
                                  str(payload.get("nonce") or ""))
    else:
        raise IdentityError("oidc_no_claims",
                            "the provider returned neither a userinfo "
                            "endpoint nor an id_token", 502)
    user = oidc_user(cfg, claims, ip=ip)
    audit("oidc_login", user=user, method="oidc", ip=ip,
          detail={"issuer": cfg.issuer,
                  "sub": str(claims.get("sub") or "")[:80]})
    return user, claims, str(payload.get("next") or cfg.post_login)


def _id_token_claims(token, discovery, cfg, nonce):
    """Validate an id_token's claims, verifying RS256 when possible.

    The token came from the token endpoint over TLS, but claims are only read
    after the issuer, audience, expiry and nonce are checked; a signature is
    verified too when a JWKS and the `cryptography` package are available.
    Without either, the login is refused rather than trusting bare claims.
    """
    parts = token.split(".")
    if len(parts) != 3:
        raise IdentityError("oidc_bad_id_token", "malformed id_token", 502)
    try:
        header = json.loads(_b64d(parts[0]))
        claims = json.loads(_b64d(parts[1]))
    except (ValueError, TypeError):
        raise IdentityError("oidc_bad_id_token", "unreadable id_token", 502)
    if not isinstance(header, dict) or not isinstance(claims, dict):
        raise IdentityError("oidc_bad_id_token", "unreadable id_token", 502)
    if str(claims.get("iss") or "").rstrip("/") != cfg.issuer:
        raise IdentityError("oidc_bad_id_token", "id_token issuer mismatch",
                            502)
    audience = claims.get("aud")
    audiences = audience if isinstance(audience, list) else [audience]
    if cfg.client_id not in audiences:
        raise IdentityError("oidc_bad_id_token", "id_token audience mismatch",
                            502)
    if int(claims.get("exp") or 0) <= int(time.time()):
        raise IdentityError("oidc_bad_id_token", "id_token expired", 502)
    if nonce and not hmac.compare_digest(str(claims.get("nonce") or ""),
                                        str(nonce)):
        raise IdentityError("oidc_bad_id_token", "id_token nonce mismatch",
                            502)
    jwks_uri = discovery.get("jwks_uri")
    if header.get("alg") == "RS256" and jwks_uri:
        jwks = _http_json(jwks_uri, timeout=cfg.timeout)
        key = None
        for candidate in (jwks or {}).get("keys") or []:
            if candidate.get("kid") == header.get("kid"):
                key = candidate
                break
        if key is None:
            raise IdentityError("oidc_bad_id_token", "no matching signing key",
                                502)
        try:
            _rs256_verify(("%s.%s" % (parts[0], parts[1])).encode(),
                          _b64d(parts[2]), key)
        except IdentityError:
            raise
        except Exception as exc:  # noqa: BLE001 - cryptography is optional
            raise IdentityError(
                "oidc_unverified",
                "cannot verify the id_token signature (%s); configure a "
                "userinfo endpoint" % type(exc).__name__, 502)
    else:
        raise IdentityError(
            "oidc_unverified",
            "the id_token algorithm %r cannot be verified here; configure a "
            "userinfo endpoint" % (header.get("alg"),), 502)
    return claims


def _rs256_verify(signing_input, signature, jwk):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding, rsa
    modulus = int.from_bytes(_b64d(jwk["n"]), "big")
    exponent = int.from_bytes(_b64d(jwk["e"]), "big")
    public = rsa.RSAPublicNumbers(exponent, modulus).public_key()
    public.verify(signature, signing_input, padding.PKCS1v15(),
                  hashes.SHA256())


def _oidc_bindings():
    path = os.path.join(auth_dir(), "oidc_bindings.json")
    return _JsonFile(path, lambda: {"version": 1, "bindings": {}}), path


def oidc_user(cfg, claims, ip=None):
    """Map verified claims to one workspace user, stably.

    ``<issuer>|<sub>`` is the identity; the binding file keeps it to the same
    workspace when the address changes. A first login derives a name from
    REBAR_OIDC_USER_MAP, else the claim's local part, and refuses rather than
    silently mangling an unusable one.
    """
    sub = str(claims.get("sub") or "")
    if not sub:
        raise IdentityError("oidc_no_subject", "the provider returned no sub",
                            401)
    email = str(claims.get("email") or "").strip()
    if cfg.allowed_domains:
        domain = email.rsplit("@", 1)[-1].lower() if "@" in email else ""
        if domain not in cfg.allowed_domains:
            audit("oidc_domain_refused", outcome="denied", ip=ip,
                  detail={"email": email})
            raise IdentityError("oidc_domain",
                                "this address is not in an allowed domain", 403)
    store, _path = _oidc_bindings()
    binding_key = "%s|%s" % (cfg.issuer, sub)
    doc = store.read()
    bound = (doc.get("bindings") or {}).get(binding_key)
    if bound and valid_user(bound):
        return bound
    claimed = str(claims.get(cfg.user_claim) or email
                  or claims.get("preferred_username") or "")
    mapped = None
    try:
        user_map = json.loads(_text("REBAR_OIDC_USER_MAP") or "{}")
    except ValueError:
        raise IdentityError("oidc_user_map",
                            "REBAR_OIDC_USER_MAP is not valid JSON", 503)
    if isinstance(user_map, dict):
        mapped = user_map.get(claimed) or user_map.get(claimed.lower())
    candidate = str(mapped or (claimed.split("@", 1)[0] if claimed else ""))
    if not valid_user(candidate):
        raise IdentityError(
            "oidc_user_name",
            "cannot derive a workspace user from %r; map it with "
            "REBAR_OIDC_USER_MAP" % claimed[:80], 403)

    def bind(current):
        current.setdefault("bindings", {})[binding_key] = candidate
    store.mutate(bind)
    audit("oidc_user_bound", user=candidate, method="oidc", ip=ip,
          detail={"issuer": cfg.issuer, "sub": sub[:80]})
    return candidate


# ------------------------------------------------------------------ SCIM
class ScimDirectory(_JsonFile):
    """Provisioned people, keyed by a stable SCIM id, never by a secret."""

    def __init__(self, path):
        super().__init__(path, lambda: {"version": 1, "users": {}})

    def _rows(self, doc):
        return doc.setdefault("users", {})

    def list(self, filter_text=None):
        rows = [row for row in self._rows(self.read()).values()
                if isinstance(row, dict)]
        name = _scim_filter_name(filter_text)
        if name is not None:
            rows = [row for row in rows
                    if str(row.get("userName") or "").lower()
                    == name.lower()]
        return sorted(rows, key=lambda row: row.get("userName") or "")

    def by_name(self, user_name):
        for row in self._rows(self.read()).values():
            if str(row.get("userName") or "").lower() == str(user_name).lower():
                return row
        return None

    def get(self, scim_id):
        row = self._rows(self.read()).get(str(scim_id))
        return row if isinstance(row, dict) else None

    def create(self, user_name, external_id=None, display=None, email=None):
        if not valid_user(user_name):
            raise IdentityError("invalid_user",
                                "userName %r is not a workspace user name"
                                % (user_name,), 400)
        if self.by_name(user_name):
            raise IdentityError("user_exists",
                                "%r is already provisioned" % user_name, 409)
        now = _iso_now()
        scim_id = secrets.token_hex(16)
        row = {"id": scim_id, "userName": user_name, "active": True,
               "externalId": None if external_id is None else str(external_id),
               "displayName": str(display or user_name),
               "emails": ([{"value": str(email), "primary": True}]
                          if email else []),
               "created": now, "modified": now}

        def add(doc):
            self._rows(doc)[scim_id] = row
            return row
        self.mutate(add)
        audit("scim_user_created", user=user_name,
              detail={"scim_id": scim_id, "external_id": external_id})
        return row

    def patch(self, scim_id, operations):
        now = _iso_now()

        def apply(doc):
            row = self._rows(doc).get(str(scim_id))
            if not isinstance(row, dict):
                raise IdentityError("not_found", "no such SCIM user", 404)
            for op in operations or []:
                if not isinstance(op, dict):
                    continue
                path = str(op.get("path") or "").lower()
                value = op.get("value")
                if path == "active":
                    row["active"] = _scim_bool(value)
                elif path == "username" and isinstance(value, str):
                    if not valid_user(value):
                        raise IdentityError("invalid_user",
                                            "invalid userName", 400)
                    row["userName"] = value
                elif path in ("displayname", "name.formatted"):
                    row["displayName"] = str(value or "")[:120]
                elif path in ("externalid",):
                    row["externalId"] = None if value is None else str(value)
                elif path == "emails" and isinstance(value, list):
                    row["emails"] = [item for item in value
                                     if isinstance(item, dict)][:5]
                elif not path and isinstance(value, dict):
                    # A SCIM PATCH may send attributes without a path.
                    for key, item in value.items():
                        low = str(key).lower()
                        if low == "active":
                            row["active"] = _scim_bool(item)
                        elif low == "username" and valid_user(item):
                            row["userName"] = item
                        elif low == "displayname":
                            row["displayName"] = str(item or "")[:120]
            row["modified"] = now
            return dict(row)
        row = self.mutate(apply)
        audit("scim_user_updated", user=row.get("userName"),
              detail={"scim_id": row.get("id"), "active": row.get("active")})
        if row.get("active") is False:
            deprovision(row.get("userName"), actor="scim")
        return row

    def deactivate(self, scim_id):
        return self.patch(scim_id, [{"op": "replace", "path": "active",
                                     "value": False}])


def _scim_filter_name(filter_text):
    if not filter_text:
        return None
    match = re.match(r'\s*userName\s+eq\s+"([^"]*)"\s*$', str(filter_text),
                     re.I)
    return match.group(1) if match else None


def _scim_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    return bool(value)


def _iso_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def scim_directory():
    return ScimDirectory(os.path.join(auth_dir(), "scim_users.json"))


def scim_user_resource(row, base="/scim/v2/Users"):
    """One SCIM 2.0 User resource from a directory row."""
    return {
        "schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
        "id": row.get("id"),
        "externalId": row.get("externalId"),
        "userName": row.get("userName"),
        "name": {"formatted": row.get("displayName") or row.get("userName")},
        "displayName": row.get("displayName") or row.get("userName"),
        "emails": row.get("emails") or [],
        "active": bool(row.get("active", True)),
        "meta": {"resourceType": "User", "created": row.get("created"),
                 "lastModified": row.get("modified"),
                 "location": "%s/%s" % (base, row.get("id"))},
    }


def scim_list_response(resources, total=None, start=1, count=None):
    return {
        "schemas": ["urn:ietf:params:scim:api:messages:2.0:ListResponse"],
        "totalResults": len(resources) if total is None else int(total),
        "startIndex": int(start),
        "itemsPerPage": len(resources) if count is None else int(count),
        "Resources": resources,
    }


def deprovision(user, actor=None):
    """Revoke everything one person holds; used when they are deactivated."""
    gone_sessions = session_store().revoke_user(user, actor=actor)
    gone_keys = service_key_store().revoke_user(user, actor=actor)
    audit("user_deprovisioned", outcome="ok", user=user,
          detail={"sessions": len(gone_sessions), "keys": len(gone_keys),
                  "actor": actor})
    return {"sessions": len(gone_sessions), "service_keys": len(gone_keys)}


# -------------------------------------------------------------- principals
def principal(user, method, session_id=None, admin=False, ip=None,
              locale=None):
    """What one request is, once authentication has decided."""
    return {"user": user, "method": method, "session_id": session_id,
            "admin": bool(admin), "ip": ip,
            "locale": str(locale or "")}


def proxy_assertion(headers, source_ip, proxy_token):
    """The user a verified proxy hop names, or None.

    Both halves are required: the shared secret proves the caller is the
    proxy, and the source address proves the request arrived on the hop the
    proxy owns. Without the address check a token leak anywhere on the host
    is a full identity claim.
    """
    asserted = headers.get("X-Rebar-User")
    if asserted is None:
        return None
    if not proxy_token:
        return None
    if not trusted_proxy_source(source_ip):
        return None
    given = headers.get("X-Rebar-Proxy-Token") or ""
    try:
        trusted = hmac.compare_digest(given, proxy_token)
    except TypeError:
        trusted = False
    name = asserted.strip()
    if not trusted or not valid_user(name):
        return None
    return name
