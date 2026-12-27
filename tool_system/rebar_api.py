"""REBAR Tool Model as an OpenAI-compatible chat model: the Handler.

The HTTP surface is assembled here from the mixins in api_http, api_org,
api_get, api_turn and api_post; shared state and helpers live in api_core.
Every public name the old single module exported is re-exported below so
entrypoints, clients and tests keep importing from rebar_api.
"""
import os.path as _path
import sys as _sys

# run as a script, only tool_system/ is importable; core_py and organ sit one level up
_sys.path.insert(1, _path.dirname(_path.dirname(_path.abspath(__file__))))

from api_core import *  # noqa: F401,F403
from api_core import (  # noqa: F401  (underscore names star-import skips)
    ADMIN_ROUTES, ADMIN_USERS, ALIASES_PAGE, ALLOW_ANONYMOUS, API_KEY, API_KEYS, BaseHTTPRequestHandler, CHAT_USER, COMPACTION_MARK, COST, DSH_NOTICE_RE, FILE_HANDLE_RE, HERE, IDEM, LAST_TRACE, MAX_BODY, MAX_INFLIGHT, MCP_TOOLS, MEMORY_FORMAT, METRICS, MODEL_CREATED, MODEL_ID, PORT, PROXY_TOKEN, RATE, RATE_BURST, RATE_PER_MIN, REQUEST_TIMEOUT, STARTED, SYS_REM_RE, TRACE_FOOTER, ThreadingHTTPServer, UI_PAGE, UPLOAD_MAX_BYTES, WHY_RE, _BodyTooLarge, _COST_LOCK, _DECODER, _DECODER_LOCK, _DEC_SEEN, _EXPORT_NAME_BAD, _INFLIGHT, _OPENAI_ERROR_CODES, _OPENAI_ERROR_TYPES, _ORG_PATH_RE, _ORG_SUBS, _TURN_SLOTS, _chat_shape_error, _code_source_note, _content_chunks, _cost_payload, _decoder_counts, _diagram_envelope, _export_name, _functools, _kv_md, _learning_payload, _mcp_turn, _memory_export, _memory_is_past, _memory_payload, _mermaid, _model_entry, _normalize, _note_turn, _operator_users, _parse_api_keys, _parse_users, _pipeline_payload, _proactive_payload, _recall, _recall_expand, _recall_words, _receipt, _record_route_words, _records_payload, _render_b0, _render_b1, _render_b10, _render_b11, _render_b12, _render_b13, _render_b14, _render_b15, _render_b16, _render_b17, _render_b18, _render_b19, _render_b2, _render_b20, _render_b21, _render_b22, _render_b23, _render_b24, _render_b3, _render_b4, _render_b5, _render_b6, _render_b7, _render_b8, _render_b9, _render_core, _render_docs, _render_done, _render_parts, _render_pr, _say, _sc, _since, _stage_upload, _sync_pipeline_schedule, _tier_payload, _valid_user, api_errors, build_trace_document, canvas_integration, compaction_checkpoint, compose_trace, ctl, dashboard_connections, datetime, decoder_state, extract_user_text, format_event_line, format_trace, harness_status, hashlib, hmac, json, json_body_problem, mcp_can_own_turn, mcp_client, os, proactive_mod, proactive_pipeline, random, re, rebar_access, rebar_ops, reject_json_constant, render, session_id_of, set_decoder_state, signal, stat, strip_answer_scaffolding, sys, tempfile, threading, time, tool_ctl, ui_metadata, urllib, verified_file_handles, verify,
)
from api_http import HttpRoutes
from api_org import OrgRoutes
from api_get import GetRoutes
from api_turn import TurnRoutes
from api_post import PostRoutes
from api_dispatch import DispatchRoutes
import locale_scope  # noqa: E402  (per-turn language, never a process global)


class Handler(OrgRoutes, HttpRoutes, GetRoutes, TurnRoutes, DispatchRoutes, PostRoutes,
              BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = REQUEST_TIMEOUT

    def _ctl(self, user=None):
        """The controller for this request, read at call time.

        Tests replace `rebar_api.ctl`; a method in a mixin must see the
        replacement, so the lookup stays in this module's namespace.
        """
        return ctl(user)


    def _authorized(self):
        """Decide who the caller is, in the order that can speak for a person.

        The order is the security property: a verified proxy hop (the
        dashboard in front of Cloudflare Access), then a session, then a
        hashed service key, then the legacy environment keys, and only last
        the explicit anonymous local mode. A credential that is present but
        invalid is a refusal at its step - never a fall-through to a weaker
        one, which is how a spoofed header used to become an anonymous turn.
        """
        if getattr(self, "_principal", None):
            return True
        self._principal = None
        # 1. The dashboard proxy is the only caller that can speak for a
        # browser user; it proves itself with a shared secret on a trusted
        # hop and names the user it authenticated. Cloudflare Access is
        # translated by that proxy, never read here.
        proxy_refused = False
        if self.headers.get("X-Rebar-User") is not None:
            user = identity.proxy_assertion(
                self.headers, self._client_ip(), PROXY_TOKEN)
            if user:
                self._set_principal(user, "proxy")
                self._audit("proxy_assertion")
                return True
            # An unproven assertion is ignored for the identity decision, but
            # it is remembered: falling through to anonymous would turn a
            # spoofed header into a valid caller. Falling through to a real
            # bearer or session is not a downgrade and stays allowed.
            proxy_refused = True
            self._audit("proxy_assertion_refused", outcome="denied",
                        detail={"source": self._client_ip(),
                                "configured": bool(PROXY_TOKEN)})
        # 2. An explicit bearer: a session, a hashed service key, or a legacy
        # key. The header wins over the cookie - a browser session is
        # ambient, while the header is the caller's statement about who it is.
        given = identity.bearer(self.headers)
        if given.startswith("rs1."):
            try:
                record = identity.verify_session(given, ip=self._client_ip())
            except identity.IdentityError as exc:
                self._auth_error = exc
                return False
            if not record:
                return False
            self._set_principal(record["user"], "session", record["sid"],
                                locale=locale_scope.from_request(self.headers)
                                or record.get("locale"))
            self._principal["session_method"] = record.get("method")
            return True
        if identity.looks_like_service_key(given):
            try:
                record = identity.service_key_store().verify(given)
            except identity.IdentityError as exc:
                self._auth_error = exc
                return False
            if not record:
                return False
            self._set_principal(record["user"], "service_key")
            self._audit("service_key_used",
                        detail={"key": record.get("id")})
            return True
        # 3. The browser cookie, when no bearer was sent.
        token = "" if given else identity.cookie_session_token(self.headers)
        if token:
            try:
                record = identity.verify_session(token, ip=self._client_ip())
            except identity.IdentityError as exc:
                self._auth_error = exc
                return False
            if not record:
                return False
            self._set_principal(record["user"], "session", record["sid"],
                                locale=locale_scope.from_request(self.headers)
                                or record.get("locale"))
            self._principal["session_method"] = record.get("method")
            return True
        # 4. The legacy environment keys: one bearer bound to CHAT_USER, or a
        # token map. Kept while deployments move to sessions and service
        # keys; they cannot be revoked without a restart, which is why the
        # transition is documented rather than silent.
        tokens = {}
        if API_KEY:
            tokens[API_KEY] = CHAT_USER
        if API_KEYS:
            tokens.update(API_KEYS)
        if not tokens:
            if proxy_refused or not ALLOW_ANONYMOUS:
                return False
            self._set_principal(CHAT_USER, "anonymous")
            return True
        h = self.headers.get("Authorization", "")
        matched_user = None
        for tok, user in tokens.items():
            try:
                matched = hmac.compare_digest(h, "Bearer %s" % tok)
            except TypeError:
                # compare_digest refuses non-ASCII str; the header is
                # latin-1 text, so such a value simply cannot be a key
                matched = False
            if matched:
                matched_user = user
        if matched_user is not None:
            self._set_principal(matched_user, "api_key")
            return True
        return False
    def _unauthorized(self):
        """The 401 body, naming the missing configuration when there is one."""
        failure = getattr(self, "_auth_error", None)
        if failure is not None:
            # A corrupt store or a half-configured secret is not "no key":
            # answer with its own status and code so an operator can see it.
            return self._json(failure.status, failure.payload())
        if not (API_KEY or API_KEYS) and not ALLOW_ANONYMOUS:
            if identity.oidc_configured():
                message = ("not signed in: start at "
                           "/v1/rebar/auth/oidc/login")
            elif identity.local_auth_enabled():
                message = ("not signed in: POST /v1/rebar/auth/local for a "
                           "local session, or send a bearer key")
            else:
                message = ("no API key is configured: set REBAR_API_KEY or "
                           "REBAR_API_KEYS, or REBAR_ALLOW_ANONYMOUS=1 for a "
                           "single-user local server")
        else:
            message = "invalid API key"
        return self._json(401, {"error": {"message": message}},
                          {"WWW-Authenticate": 'Bearer realm="rebar"'})
    def _auth_user(self):
        """The authenticated user, or the chat user for an anonymous turn."""
        return getattr(self, "_req_user", None) or CHAT_USER
    def _is_admin(self):
        """Whether the caller may change this install's server configuration."""
        return bool(getattr(self, "_req_user", None)) \
            and self._req_user in ADMIN_USERS
    def _require_admin(self):
        """Answer 403 and return False unless the caller is an operator."""
        if self._is_admin():
            return True
        self._audit("admin_denied", outcome="denied",
                    detail={"path": self._route()})
        self._json(403, {"error": {"message": "admin user required"}})
        return False
    def _rate_limited(self):
        """A 429 response when this principal is over its rate, else None.

        One bucket per authenticated user, not per process: behind a tunnel
        every request arrives from 127.0.0.1, so an address-keyed limiter was
        one global bucket for every tenant. Applied before any route runs, so
        a management route costs a token like a turn does.
        """
        ok, retry = RATE.take(self._auth_user())
        if ok:
            return None
        METRICS.inc("rebar_rejected_total", {"why": "rate"})
        if not self._discard_body():
            self.close_connection = True
        self._json(429, {"error": {
            "message": "too many turns, retry in %ds" % retry,
            "type": "rate_limit_error", "code": "rate_limit_exceeded"}},
            {"Retry-After": str(retry)})
        return True


if __name__ == "__main__":
    from api_runtime import main
    main()
