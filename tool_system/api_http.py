"""Part of rebar_api: HttpRoutes."""
from core_py.loud import fell_back as _fell_back
from http.server import BaseHTTPRequestHandler
from api_views import (_note_turn, _usage_block, ctl,
                       _recall, _recall_expand, _memory_is_past, _tier_payload)  # noqa: E402,F401
import json
from api_text import (COMPACTION_MARK, DSH_NOTICE_RE, SYS_REM_RE,  # noqa: E402,F401
                      _diagram_envelope, _kv_md, _normalize, _say,
                      _since, compaction_checkpoint, extract_user_text,
                      json_body_problem, reject_json_constant,
                      session_id_of, strip_answer_scaffolding, ui_metadata)
import random
import rebar_ops  # noqa: E402  (own module, after the path is set)
import locale_scope  # noqa: E402  (per-turn language, never a process global)
import sys
import time
import urllib.parse
from api_core import (
    MAX_BODY,
    METRICS,
    _BodyTooLarge,
    _INFLIGHT,
    IDEM,
    _OPENAI_ERROR_CODES,
    _OPENAI_ERROR_TYPES,
    _ORG_PATH_RE)  # noqa: E402

"""Part of rebar_api: HttpRoutes.

Split out of the HTTP surface; every method
here is mixed into the one Handler class in rebar_api.
"""

from api_core import *  # noqa: F401,F403  (shared names)
from api_cq import CqRoutes  # noqa: E402
class HttpRoutes(CqRoutes):
    def log_message(self, fmt, *args):
        sys.stderr.write("%s rebar-api %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def send_response(self, code, message=None):
        """Count every status the server produced, so /metrics is honest."""
        self._code = code
        METRICS.inc("rebar_http_total", {"code": str(code)})
        return BaseHTTPRequestHandler.send_response(self, code, message)

    def handle_one_request(self):
        """Time each request and emit one structured line for it.

        The human lines below ("rebar-api in: ...") say what the model
        decided; this one says how long it took and who asked, which is what
        a p95 has to be computed from. Bounded fields only, so the log stays
        cheap to keep.
        """
        self._code = 0
        self._rid = "%08x" % random.getrandbits(32)
        self._tool = None
        self._idem = ""         # the key this request claimed, if any
        self._sent = []         # what a keyed stream has said so far
        self._gone = False      # the caller of a keyed stream hung up
        self._req_user = None
        self._principal = None   # who this request is, once authenticated
        self._auth_error = None  # a store/config failure to report as itself
        self._org = None          # organisation scope of this turn, if any
        self._org_role = None
        self._requested_org = None  # named by the request, checked later
        self._requested_space = None  # the space this turn writes into
        self._sse = False      # a chunked SSE body has started
        self._head = False     # HEAD: send headers, no body
        self._locale_token = None  # per-request language scope, reset in finally
        _INFLIGHT[0] += 1
        t0 = time.time()
        try:
            return BaseHTTPRequestHandler.handle_one_request(self)
        finally:
            if (self._code and not self.close_connection
                    and getattr(self, "command", None)
                    in ("GET", "HEAD", "OPTIONS")):
                # These handlers never read a request body. Leaving one in
                # the socket did not just waste it: the next request on a
                # keep-alive connection was parsed from those bytes (a GET
                # with a 20-byte body answered 200 and then 400 for the
                # body glued to the next request line). Drain it, bounded,
                # or close when it cannot be drained safely.
                if not self._discard_body():
                    self.close_connection = True
            if self._idem:
                IDEM.release(self._idem)
            _INFLIGHT[0] -= 1
            locale_scope.reset(self._locale_token)
            if self._code:
                ms = (time.time() - t0) * 1000.0
                METRICS.observe("rebar_request_seconds", ms / 1000.0,
                                {"path": self._route()})
                rebar_ops.log(rid=self._rid,
                              method=getattr(self, "command", "-") or "-",
                              path=self._route(),
                              code=self._code, ms=round(ms, 1),
                              tool=self._tool)

    def _route(self):
        """A path label with the query stripped, for bounded cardinality."""
        return urllib.parse.urlparse(getattr(self, "path", "/") or "/").path[:40] or "/"

    def _raw(self, code, body, ctype="application/json", headers=None):
        """Send bytes as-is, for /metrics and replayed idempotent answers."""
        headers = dict(headers or {})
        for name, value in self._cors_headers().items():
            headers.setdefault(name, value)
        self._private_cache(headers)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-Id", getattr(self, "_rid", ""))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        if not getattr(self, "_head", False):
            self.wfile.write(body)

    def _cors_headers(self):
        """CORS headers for an allowed browser origin, else nothing.

        Local mode allows loopback pages only. Server mode adds the exact
        origins the operator named (and the public/dashboard origins), never a
        wildcard: an origin that is not on that list gets no header at all.
        """
        origin = self.headers.get("Origin") or ""
        if server_mode.origin_allowed(origin):
            headers = {"Access-Control-Allow-Origin": origin,
                       "Vary": "Origin"}
            if server_mode.is_server():
                # The session is a cookie, so a cross-origin dashboard needs
                # credentials. Safe only because the origin above is exact.
                headers["Access-Control-Allow-Credentials"] = "true"
            return headers
        return {}

    @staticmethod
    def _private_cache(headers):
        """Forbid a shared cache from storing an answer about one caller.

        The same URL answers different people with different bodies (a
        bearer or a session cookie chooses the workspace), so a proxy that
        stores one response would hand it to the next caller. `no-store` is
        the directive that covers both credential kinds; a route that is
        genuinely public can still override it with its own header.
        """
        headers.setdefault("Cache-Control", "no-store")
        headers.setdefault("Pragma", "no-cache")
        return headers

    @staticmethod
    def _error_envelope(code, obj):
        """Name an error the way OpenAI clients read it.

        Routes keep writing their own short `{"error": {"message": ...}}` (and
        a few write a bare string); this fills in `type`, `param` and `code`
        from the status so every SDK sees one shape, without each route
        having to know the OpenAI vocabulary.
        """
        if code < 400 or not isinstance(obj, dict) or "error" not in obj:
            return obj
        err = obj.get("error")
        if isinstance(err, str):
            err = {"message": err}
        elif isinstance(err, dict):
            err = dict(err)
        else:
            return obj
        err.setdefault("message", "request failed")
        err.setdefault("type", _OPENAI_ERROR_TYPES.get(code, "api_error"))
        err.setdefault("param", None)
        err.setdefault("code", _OPENAI_ERROR_CODES.get(code))
        out = dict(obj)
        out["error"] = err
        return out

    def _json(self, code, obj, headers=None):
        obj = self._error_envelope(code, obj)
        body = json.dumps(obj).encode()
        headers = dict(headers or {})
        ctype = headers.pop("Content-Type", "application/json")
        if getattr(self, "_idem", "") and code == 200:      # before it is sent: a lost connection is what a key is for
            IDEM.keep(self._idem, code, ctype, body)
        for name, value in self._cors_headers().items():
            headers.setdefault(name, value)
        self._private_cache(headers)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-Id", getattr(self, "_rid", ""))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        if not getattr(self, "_head", False):
            self.wfile.write(body)

    @staticmethod
    def _flag(value):
        """A request flag, read strictly: the string "false" is not true."""
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value == 1
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes")
        return False

    def _org_route(self, path):
        """(org, sub) for an organisation path, or None when it is not one."""
        m = _ORG_PATH_RE.match(path)
        return (m.group(1), m.group(2)) if m else None

    def _org_reply(self, out, ok=200):
        """One answer from the organisation model, with its refusal status."""
        if not isinstance(out, dict):
            return self._json(ok, {"result": out})
        if out.get("ok") is False:
            code = str(out.get("code") or "")
            status = self._ORG_STATUS.get(code, 400)
            headers = {}
            if code == "rate_limited" and out.get("retry_after"):
                headers["Retry-After"] = str(out["retry_after"])
            return self._json(status, out, headers)
        return self._json(ok, out)

    def do_OPTIONS(self):
        origin = self.headers.get("Origin") or ""
        if not server_mode.origin_allowed(origin):
            self.close_connection = True
            return self._raw(403, b"", "text/plain")
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", origin)
        if server_mode.is_server():
            self.send_header("Access-Control-Allow-Credentials", "true")
        self.send_header("Access-Control-Allow-Methods",
                         "GET, HEAD, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers",
                         "Authorization, Content-Type, Idempotency-Key, "
                         "X-Rebar-UI, X-Rebar-Org")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Vary", "Origin")
        self.end_headers()

    def do_HEAD(self):
        """HEAD is GET without the body: same status and headers."""
        self._head = True
        return self.do_GET()

    def _method_not_allowed(self):
        if not self._discard_body():
            self.close_connection = True
        return self._json(405, {"error": {"message": "method not allowed"}},
                          {"Allow": "GET, HEAD, POST, OPTIONS"})

    def _mcp_reply(self, cid, created, model, got, sse, stream, ptok):
        """Answer a turn that the harness's own tools decided.

        A `tool_calls` entry is a decision the harness executes. Non-empty text
        is the reported result of a tool that already ran, shown as-is and
        never rewritten. Both wire shapes are served because the request chose
        one and the harness matches on it."""
        calls = got.get("tool_calls") or []
        out = strip_answer_scaffolding(got.get("content") or "")
        reasoning = got.get("trace") or ""
        # completion counts the answer and the reasoning it was built from
        usage, ctok = _usage_block(ptok, out, reasoning)
        # a tool decision is not a model turn and carries no wall time
        _note_turn("harness", ptok, ctok, None)
        finish = "tool_calls" if calls else "stop"
        told = {"trace": got.get("events") or [], "evidence": got.get("evidence") or []}
        if not stream:
            msg = {"role": "assistant", "content": out,
                   **told, "reasoning_content": reasoning}
            if calls:
                msg["tool_calls"] = calls
            return self._json(200, {
                "id": cid, "object": "chat.completion", "created": created,
                "model": model,
                "choices": [{"index": 0, "message": msg,
                             "finish_reason": finish}],
                "evidence": told["evidence"], "usage": usage})
        if sse is None:
            return None
        if reasoning:
            sse({"id": cid, "object": "chat.completion.chunk",
                 "created": created, "model": model,
                 "choices": [{"index": 0,
                              "delta": {"reasoning_content": reasoning},
                              "finish_reason": None}]})
        if calls:
            # the streamed delta carries an index per call, which the wire
            # format expects even for a single call
            delta = [dict(c, index=i) for i, c in enumerate(calls)]
            sse({"id": cid, "object": "chat.completion.chunk",
                 "created": created, "model": model,
                 "choices": [{"index": 0, "delta": {"tool_calls": delta},
                              "finish_reason": None}]})
        elif out:
            sse({"id": cid, "object": "chat.completion.chunk",
                 "created": created, "model": model,
                 "choices": [{"index": 0, "delta": {"content": out},
                              "finish_reason": None}]})
        sse({"id": cid, "object": "chat.completion.chunk",
             "created": created, "model": model, **told,
             "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        return self._sse_end(sse)

    def _sse_end(self, sse):
        """Close one SSE answer the way OpenAI clients expect.

        `data: [DONE]` is the sentinel every OpenAI SDK waits for before it
        ends the iterator; the chunked terminator closes the HTTP body. The
        sentinel goes out even for an empty answer, so a client never has to
        guess whether a stream ended or was cut.
        """
        if sse is not None:
            sse("[DONE]")
        if self._idem:
            IDEM.keep(self._idem, 200, "text/event-stream", b"".join(self._sent))
        if self._gone:
            self._sse = False
            return None
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        self._sse = False
        return None

    def _read_chunked(self):
        """Decode one chunked request body, bounded by MAX_BODY.

        HTTP/1.1 clients may send a body with Transfer-Encoding: chunked and
        no Content-Length. Reading zero bytes for those answered an empty turn
        while the chunks stayed in the socket to be parsed as a bogus next
        request, so the body is either decoded here or the request is refused.
        """
        parts = []
        total = 0
        while True:
            line = self.rfile.readline(65537)
            if not line:
                raise ValueError("truncated chunked body")
            if not line.endswith(b"\n"):
                raise ValueError("chunk size line is not newline-terminated")
            try:
                size = int(line.split(b";", 1)[0].strip(), 16)
            except ValueError:
                raise ValueError("bad chunk size %r" % line[:40])
            if size < 0:
                raise ValueError("negative chunk size")
            if size == 0:
                # trailers, then the end of the body
                while True:
                    trailer = self.rfile.readline(65537)
                    if trailer in (b"\r\n", b"\n", b""):
                        break
                return b"".join(parts)
            total += size
            if total > MAX_BODY:
                raise _BodyTooLarge()
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError("truncated chunk")
            parts.append(data)
            # the CRLF after each chunk is framing, not payload: ignoring it
            # made a body with a wrong terminator parse as if it were valid
            if self.rfile.read(2) != b"\r\n":
                raise ValueError("bad chunk terminator")

    def _read_body(self):
        """One JSON object from the request body, or None after answering.

        None is also the answer to a literal JSON `null`, so that case is
        refused here instead of being mistaken for "already handled" (which
        sent no response at all). Every route that takes a body goes through
        this, so the length rules, the chunked decoding and the object
        requirement cannot drift apart between them.
        """
        te = (self.headers.get("Transfer-Encoding") or "").strip().lower()
        if te and "chunked" not in te:
            self.close_connection = True
            return self._json(501, {"error": {"message":
                                              "unsupported transfer encoding"}})
        if te and self.headers.get("Content-Length") is not None:
            # Two framing headers are a request-smuggling shape: a proxy may
            # believe the length while this process believes the chunks.
            self.close_connection = True
            return self._json(400, {"error": {"message":
                                              "both transfer-encoding and "
                                              "content-length"}})
        if "chunked" in te:
            try:
                raw = self._read_chunked()
            except OSError:
                # the socket deadline fired mid-body: answer like the
                # Content-Length path does instead of turning it into a 500
                self.close_connection = True
                return self._json(408, {"error": {"message":
                                                  "request body timed out"}})
            except _BodyTooLarge:
                METRICS.inc("rebar_rejected_total", {"why": "body"})
                self.close_connection = True
                return self._json(413, {"error": {"message":
                                                  "body larger than %d bytes"
                                                  % MAX_BODY}})
            except ValueError as e:
                METRICS.inc("rebar_rejected_total", {"why": "body"})
                self.close_connection = True
                return self._json(400, {"error": {"message":
                                                  "bad request: %s" % e}})
        else:
            lengths = {v.strip()
                       for v in (self.headers.get_all("Content-Length") or [])}
            if len(lengths) > 1:
                self.close_connection = True
                return self._json(400, {"error": {"message":
                                                  "conflicting content lengths"}})
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except (TypeError, ValueError):
                self.close_connection = True
                return self._json(411, {"error": {"message":
                                                  "length required"}})
            if n < 0:
                METRICS.inc("rebar_rejected_total", {"why": "body"})
                self.close_connection = True
                return self._json(400, {"error": {"message":
                                                  "negative content length"}})
            if n > MAX_BODY:
                # refuse before reading: a declared 1 GB body must not become
                # a 1 GB read. The connection closes because the body is unread.
                METRICS.inc("rebar_rejected_total", {"why": "body"})
                self.close_connection = True
                return self._json(413, {"error": {"message":
                                                  "body larger than %d bytes"
                                                  % MAX_BODY}})
            try:
                raw = self.rfile.read(n)
            except OSError:
                self.close_connection = True
                return self._json(408, {"error": {"message":
                                                  "request body timed out"}})
        try:
            req = json.loads(raw or b"{}",
                             parse_constant=reject_json_constant)
        except (ValueError, RecursionError) as e:       # what was sent, not a fault of ours
            METRICS.inc("rebar_rejected_total", {"why": "json"})
            return self._json(400, {"error": {"message": "bad request: %s" % e}})
        if not isinstance(req, dict):
            METRICS.inc("rebar_rejected_total", {"why": "json"})
            return self._json(400, {"error": {"message":
                                              "body must be a JSON object"}})
        problem = json_body_problem(req)
        if problem:
            # Valid JSON syntax, but not representable text or too deep:
            # every writer downstream (log, MCP stdin, archive) encodes UTF-8
            # strictly and every serialiser recurses.
            METRICS.inc("rebar_rejected_total", {"why": "json"})
            return self._json(400, {"error": {"message": problem}})
        return req

    def _discard_body(self):
        """Read and drop an unread request body; True when the connection
        can carry another request afterwards.

        An early answer (405, 404, 403, 429) that leaves the body in the
        socket does not just waste it: the next request on a keep-alive
        connection is parsed from those bytes, which is how a stray JSON
        body became a 501. Draining is bounded by MAX_BODY, and anything
        that cannot be drained safely closes the connection instead.
        """
        te = (self.headers.get("Transfer-Encoding") or "").strip().lower()
        if te and "chunked" in te:
            try:
                self._read_chunked()
                return True
            except (ValueError, _BodyTooLarge, OSError):
                return False
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            return False
        if n < 0 or n > MAX_BODY:
            return False
        try:
            while n:
                part = self.rfile.read(min(n, 65536))
                if not part:
                    return False
                n -= len(part)
        except OSError:
            return False
        return True

    do_PUT = do_DELETE = do_PATCH = _method_not_allowed
    def _client_ip(self):
        """The peer address; a unit-test handler may have none."""
        addr = getattr(self, "client_address", None)
        if isinstance(addr, tuple) and addr:
            return str(addr[0])
        return str(addr or "")
    def _audit(self, event, outcome="ok", detail=None):
        principal = getattr(self, "_principal", None) or {}
        identity.audit(event, outcome=outcome,
                       user=getattr(self, "_req_user", None),
                       method=principal.get("method"),
                       sid=principal.get("session_id"),
                       ip=self._client_ip(), rid=getattr(self, "_rid", ""),
                       detail=detail)
    def _set_principal(self, user, method, session_id=None, locale=None):
        self._req_user = user
        # The language of this turn, taken from the session (or the request's
        # explicit header) and held in this thread's context only. Retrieval
        # never reads it: an archive answers the same query the same way for
        # every member of the workspace.
        if locale:
            locale_scope.reset(getattr(self, "_locale_token", None))
            self._locale_token = locale_scope.use(locale)
        self._principal = identity.principal(
            user, method, session_id=session_id,
            admin=user in ADMIN_USERS, ip=self._client_ip(),
            locale=locale)
    def _query(self):
        return urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
    def _redirect(self, location, headers=None):
        """A 302 with no body, for the browser half of an OIDC login."""
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
    def _login_limited(self):
        ok, retry = _LOGIN_RATE.take("login:" + self._client_ip())
        if ok:
            return None
        identity.audit("login_rate_limited", outcome="denied",
                       ip=self._client_ip(),
                       rid=getattr(self, "_rid", ""))
        return self._json(429, {"error": {
            "message": "too many login attempts, retry in %ds" % retry}},
            {"Retry-After": str(retry)})
    @staticmethod
    def _safe_next(target, fallback="/"):
        """Only a local absolute path may be a post-login redirect."""
        target = str(target or "")
        if target.startswith("/") and not target.startswith("//"):
            return target
        return fallback
    def _scim_authorized(self):
        """True/False when SCIM is configured, None when it is off."""
        token = identity.scim_token()
        if not token:
            return None
        given = identity.bearer(self.headers)
        try:
            return hmac.compare_digest(given, token)
        except TypeError:
            return False
    @staticmethod
    def _scim_error(status, message, scim_type=None):
        body = {"schemas": ["urn:ietf:params:scim:api:messages:2.0:Error"],
                "detail": str(message)[:200], "status": str(status)}
        if scim_type:
            body["scimType"] = str(scim_type)
        return body
    def _scim_reply(self, status, body):
        return self._json(status, body,
                          {"Content-Type": "application/scim+json"})
    def _scim_users(self, method, ident):
        directory = identity.scim_directory()
        if method == "GET" and ident is None:
            qs = self._query()
            rows = directory.list((qs.get("filter") or [None])[-1])
            total = len(rows)
            try:
                start = max(1, int((qs.get("startIndex") or ["1"])[-1]))
                count = min(100, max(0, int((qs.get("count") or ["50"])[-1])))
            except ValueError:
                start, count = 1, 50
            page = rows[start - 1:start - 1 + count]
            return self._scim_reply(200, identity.scim_list_response(
                [identity.scim_user_resource(row) for row in page],
                total=total, start=start, count=len(page)))
        if method == "POST" and ident is None:
            body = self._read_body()
            if body is None:
                return
            emails = body.get("emails") or []
            email = (emails[0] or {}).get("value") if emails else None
            name = body.get("name") or {}
            display = body.get("displayName") or name.get("formatted") \
                or " ".join(part for part in (name.get("givenName"),
                                             name.get("familyName")) if part)
            try:
                row = directory.create(
                    str(body.get("userName") or ""),
                    external_id=body.get("externalId"),
                    display=display, email=email)
            except identity.IdentityError as exc:
                return self._scim_reply(exc.status, self._scim_error(
                    exc.status, exc.message, exc.code))
            return self._scim_reply(201, identity.scim_user_resource(row))
        if ident is None:
            return self._scim_reply(405, self._scim_error(
                405, "method not allowed"))
        row = directory.get(ident)
        if row is None:
            return self._scim_reply(404, self._scim_error(
                404, "no such user"))
        if method == "GET":
            return self._scim_reply(200, identity.scim_user_resource(row))
        if method in ("PATCH", "PUT"):
            body = self._read_body()
            if body is None:
                return
            operations = body.get("Operations") or body.get("operations")
            if method == "PUT":
                operations = [{"op": "replace", "path": "", "value": body}]
            try:
                row = directory.patch(ident, operations or [])
            except identity.IdentityError as exc:
                return self._scim_reply(exc.status, self._scim_error(
                    exc.status, exc.message, exc.code))
            return self._scim_reply(200, identity.scim_user_resource(row))
        if method == "DELETE":
            row = directory.deactivate(ident)
            return self._scim_reply(200, identity.scim_user_resource(row))
        return self._scim_reply(405, self._scim_error(
            405, "method not allowed"))
    def _scim_actor_name(self):
        return identity.scim_actor() or ""
    def _scim_groups(self, method, ident):
        actor = self._scim_actor_name()
        if not _valid_user(actor):
            return self._scim_reply(503, self._scim_error(
                503, "group provisioning needs REBAR_SCIM_ACTOR, a workspace "
                     "user with organisation rights"))
        if method == "GET" and ident is None:
            out = ctl(actor).org_list(all_orgs=self._is_platform_admin(actor))
            orgs = out.get("orgs") if isinstance(out, dict) else []
            resources = [self._scim_group_resource(actor, str(org.get("id")))
                         for org in (orgs or [])[:100]]
            return self._scim_reply(200, identity.scim_list_response(
                resources, total=len(resources)))
        if method == "POST" and ident is None:
            body = self._read_body()
            if body is None:
                return
            name = str(body.get("displayName") or "").strip()
            if not name:
                return self._scim_reply(400, self._scim_error(
                    400, "displayName is required"))
            slug = str(body.get("externalId") or "").strip() or None
            refusal = server_mode.org_quota_refusal(server_mode.data_root())
            if refusal is not None:
                return self._scim_org_error(refusal)
            out = ctl(actor).org_create(name, slug=slug)
            if not (isinstance(out, dict) and out.get("ok")):
                return self._scim_org_error(out)
            org = (out.get("org") or {}).get("id") or out.get("id")
            return self._scim_reply(201, self._scim_group_resource(
                actor, str(org)))
        if ident is None:
            return self._scim_reply(405, self._scim_error(
                405, "method not allowed"))
        if method == "GET":
            return self._scim_reply(200, self._scim_group_resource(
                actor, ident))
        if method == "PATCH":
            body = self._read_body()
            if body is None:
                return
            operations = body.get("Operations") or body.get("operations") \
                or []
            for op in operations:
                if not isinstance(op, dict):
                    continue
                action = str(op.get("op") or "").lower()
                path = str(op.get("path") or "")
                value = op.get("value")
                members = value if isinstance(value, list) else \
                    (value.get("members") if isinstance(value, dict) else [])
                if path.lower().startswith("members") and action in (
                        "add", "replace"):
                    for member in members or []:
                        uid = str((member or {}).get("value") or "")
                        role = str((member or {}).get("role") or "member")
                        out = ctl(actor).org_member_add(ident, uid, role=role)
                        if not (isinstance(out, dict) and out.get("ok")):
                            return self._scim_org_error(out)
                elif path.lower().startswith("members") and action == "remove":
                    for member in members or []:
                        uid = str((member or {}).get("value") or "")
                        out = ctl(actor).org_member_remove(ident, uid)
                        if not (isinstance(out, dict) and out.get("ok")):
                            return self._scim_org_error(out)
            return self._scim_reply(200, self._scim_group_resource(
                actor, ident))
        if method == "DELETE":
            return self._scim_reply(403, self._scim_error(
                403, "organisation deletion is not a provisioning "
                     "operation; remove members instead"))
        return self._scim_reply(405, self._scim_error(
            405, "method not allowed"))
    def _is_platform_admin(self, user):
        return user in ADMIN_USERS
    def _scim_group_resource(self, actor, org):
        members = []
        out = ctl(actor).org_members(org)
        for row in ((out.get("members") if isinstance(out, dict) else [])
                    or []):
            members.append({"value": row.get("user"),
                            "display": row.get("user"),
                            "role": row.get("role"), "type": "User"})
        info = ctl(actor).org_get(org)
        doc = (info.get("org") if isinstance(info, dict) else {}) or {}
        return {"schemas": ["urn:ietf:params:scim:schemas:core:2.0:Group"],
                "id": org, "externalId": org,
                "displayName": doc.get("name") or org,
                "members": members,
                "meta": {"resourceType": "Group",
                         "location": "/scim/v2/Groups/" + str(org)}}
    def _scim_org_error(self, out):
        code = str((out or {}).get("code") or "error") \
            if isinstance(out, dict) else "error"
        status = self._ORG_STATUS.get(code, 400)
        return self._scim_reply(status, self._scim_error(
            status, (out or {}).get("error") if isinstance(out, dict)
            else "organisation operation failed", code))
    def _scim_method(self, method):
        """PATCH/PUT/DELETE exist only for the SCIM provisioning surface."""
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/scim/v2/"):
            return self._scim_route(method, path)
        return self._method_not_allowed()
    def do_PATCH(self):
        return self._scim_method("PATCH")
    def do_PUT(self):
        return self._scim_method("PUT")
    def do_DELETE(self):
        return self._scim_method("DELETE")

    def _scim_route(self, method, path):
        allowed = self._scim_authorized()
        if allowed is None:
            return self._json(404, {"error": {"message": "not found"}})
        if not allowed:
            identity.audit("scim_auth_refused", outcome="denied",
                           ip=self._client_ip(),
                           rid=getattr(self, "_rid", ""))
            return self._scim_reply(401, self._scim_error(
                401, "invalid SCIM bearer token"))
        rest = path[len("/scim/v2/"):].strip("/") if path.startswith(
            "/scim/v2/") else ""
        parts = [part for part in rest.split("/") if part]
        resource = parts[0] if parts else ""
        ident = parts[1] if len(parts) > 1 else None
        if resource == "ServiceProviderConfig" and method == "GET":
            return self._scim_reply(200, {
                "schemas": ["urn:ietf:params:scim:schemas:core:2.0:"
                            "ServiceProviderConfig"],
                "patch": {"supported": True},
                "bulk": {"supported": False, "maxOperations": 0,
                         "maxPayloadSize": 0},
                "filter": {"supported": True, "maxResults": 100},
                "changePassword": {"supported": False},
                "sort": {"supported": False},
                "etag": {"supported": False},
                "authenticationSchemes": [{
                    "type": "oauthbearertoken", "name": "Bearer",
                    "description": "REBAR_SCIM_TOKEN"}]})
        if resource == "Users":
            return self._scim_users(method, ident)
        if resource == "Groups":
            return self._scim_groups(method, ident)
        return self._scim_reply(404, self._scim_error(404, "not found"))
