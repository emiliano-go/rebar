"""Part of rebar_api: GetRoutes."""
from ui_page import ALIASES_PAGE, UI_PAGE  # noqa: E402,F401
from api_views import (_cost_payload, ctl,
                       _learning_payload, _memory_export,
                       _memory_payload, _records_payload,
                       _recall, _recall_expand, _memory_is_past, _tier_payload)  # noqa: E402,F401
import canvas_integration  # noqa: E402
import dashboard_connections  # noqa: E402
import harness_status  # noqa: E402  (caps, store usage, cache split)
from api_mcp_turn import (MCP_TOOLS, _mcp_turn, _record_route_words,  # noqa: E402,F401
                          mcp_can_own_turn, mcp_client)
import os
import proactive as proactive_mod  # noqa: E402
import pipeline as proactive_pipeline  # noqa: E402
import re
import rebar_ops  # noqa: E402  (own module, after the path is set)
import locale_scope  # noqa: E402  (per-turn language, never a process global)
import stat
import sys
import time
import urllib.parse
from api_core import (
    IDEM,
    METRICS,
    MODEL_ID,
    RATE,
    STARTED,
    _INFLIGHT,
    _export_name,
    _model_entry,
    _pipeline_payload,
    _proactive_payload,
    decoder_state)  # noqa: E402

"""Part of rebar_api: GetRoutes.

Split out of the HTTP surface; every method
here is mixed into the one Handler class in rebar_api.
"""

from api_core import *  # noqa: F401,F403  (shared names)

_UNHANDLED = object()


class GetRoutes:
    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        # Discovery is how a client that has only a URL learns what this server
        # is. It runs before the workspace gate because there is no user yet,
        # and it answers capabilities and public auth settings only.
        if path in ("/.well-known/rebar", "/v1/rebar/server",
                    "/v1/rebar/server/"):
            return self._server_metadata_get()
        # Login and provisioning run before the workspace gate: they are how a
        # caller becomes someone, or how an IdP manages the directory, and
        # neither is a turn in a person's workspace.
        if path.startswith("/scim/v2/"):
            return self._scim_route("GET", path)
        if path in ("/v1/rebar/auth/oidc/login",
                    "/v1/rebar/auth/oidc/login/"):
            return self._oidc_login_get()
        if path in ("/v1/rebar/auth/oidc/callback",
                    "/v1/rebar/auth/oidc/callback/"):
            return self._oidc_callback_get()
        if path.startswith("/v1/rebar/") or path in ("/metrics",
                                                    "/ui/download"):
            # The read routes are cheap per call but not free (a memory export
            # walks the store): one principal gets one bucket, like a turn.
            if not self._authorized():
                return self._unauthorized()
            if self._rate_limited():
                return
        if path in ("/v1/rebar/capabilities", "/v1/rebar/capabilities/"):
            return self._cq_capabilities_get()
        if path in ("/v1/rebar/ocr/status", "/v1/rebar/ocr/status/"):
            return self._cq_ocr_status_get()
        out = self._get_ui(path)
        if out is not _UNHANDLED:
            return out
        out = self._get_status(path)
        if out is not _UNHANDLED:
            return out
        out = self._get_memory_reads(path)
        if out is not _UNHANDLED:
            return out
        out = self._get_integration_reads(path)
        if out is not _UNHANDLED:
            return out
        out = self._get_proactive_reads(path)
        if out is not _UNHANDLED:
            return out
        out = self._get_identity_reads(path)
        if out is not _UNHANDLED:
            return out
        org_route = self._org_route(path)
        if org_route is not None:
            if not self._authorized():
                return self._unauthorized()
            return self._org_get(*org_route)
        return self._json(404, {"error": {"message": "not found"}})

    def _get_ui(self, path):
        """The HTML pages and the export download."""
        if path == "/ui":
            return self._raw(200, UI_PAGE.encode("utf-8"),
                             "text/html; charset=utf-8")
        if path == "/ui/aliases":
            return self._raw(200, ALIASES_PAGE.encode("utf-8"),
                             "text/html; charset=utf-8")
        if path == "/ui/download":
            if not self._authorized():
                return self._unauthorized()
            # Keyless on loopback like the records reads, and basename-only:
            # the exports directory of this install is the whole surface, so
            # no path a caller names can reach anything the engine did not
            # just write there.
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            name = _export_name((qs.get("file") or [""])[0])
            if name is None:
                return self._json(400, {"error": {"message": "bad export name"}})
            exports = os.path.join(ctl(self._auth_user()).data, "exports")
            fpath = os.path.join(exports, name)
            try:
                # A link planted at the export's name would make the download
                # read its target. Resolve, require the exports dir, then open
                # with O_NOFOLLOW so a swap between the two cannot win.
                if os.path.commonpath([os.path.realpath(fpath),
                                       os.path.realpath(exports)]) \
                        != os.path.realpath(exports):
                    raise OSError("outside exports")
                fd = os.open(fpath, os.O_RDONLY
                             | getattr(os, "O_NOFOLLOW", 0))
            except (OSError, ValueError):
                return self._json(404, {"error": {"message":
                                                  "no such export"}})
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                os.close(fd)
                return self._json(404, {"error": {"message":
                                                  "no such export"}})
            with os.fdopen(fd, "rb") as fh:
                body = fh.read()
            ctype = {
                ".xlsx": "application/vnd.openxmlformats-officedocument."
                         "spreadsheetml.sheet",
                ".csv": "text/csv",
                ".json": "application/json",
                ".md": "text/markdown; charset=utf-8",
                ".pdf": "application/pdf",
                ".docx": "application/vnd.openxmlformats-officedocument."
                         "wordprocessingml.document",
            }.get(os.path.splitext(name)[1].lower(), "application/octet-stream")
            return self._raw(200, body, ctype, {
                "Content-Disposition": 'attachment; filename="%s"' % name})
        return _UNHANDLED

    def _get_status(self, path):
        """Health, metrics and the model listing."""
        if path in ("/healthz", "/health"):
            # cheap and unauthenticated on purpose: a supervisor asks often
            # and this answer costs nothing and exposes no record
            _dec = decoder_state()
            try:
                from organ.visual_organ import visual_organ_status as _vis_status
                _vis = _vis_status()
            except Exception:
                _vis = {"ready": False, "ocr_available": False}
            try:
                from organ.pointer_copy_runtime import pointer_copy_status as _pc_status
                _pc = _pc_status()
            except Exception:
                _pc = {"enabled": False, "ready": False, "loaded": False}
            return self._json(200, {
                "ok": True, "model": MODEL_ID, "user": CHAT_USER,
                "uptime_s": round(time.time() - STARTED, 1),
                "rss_mb": rebar_ops.rss_mb(),
                "inflight": _INFLIGHT[0],
                # which tier can answer, and how far the warm-up got: both are
                # read from state, neither loads anything
                "tier": _tier_payload()["declared"],
                "decoder": _dec["state"], "decoder_ms": _dec["ms"],
                "decoder_backend": _dec["backend"],
                "decoder_detail": _dec["detail"],
                "visual_organ": _vis,
                "pointer_copy_gen_head": _pc})
        if path == "/metrics":
            if not self._authorized():
                return self._unauthorized()
            METRICS.set("rebar_inflight", _INFLIGHT[0])
            METRICS.set("rebar_idempotency_entries", IDEM.count())
            METRICS.set("rebar_rate_keys", RATE.keys())
            METRICS.set("rebar_uptime_seconds", round(time.time() - STARTED, 1))
            METRICS.set("rebar_rss_mb", rebar_ops.rss_mb())
            # only if the decoder is already in this process: the health of a
            # service must not load a model in order to report on it
            dec = sys.modules.get("intent_decoder")
            if dec is not None:
                st = dec.stats()
                METRICS.set("rebar_decoder_cached", st["size"])
                METRICS.set("rebar_decoder_hits", st["hits"])
                METRICS.set("rebar_decoder_misses", st["misses"])
                METRICS.set("rebar_decoder_loaded", 1 if st["loaded"] else 0)
                # Which arithmetic serves, and whether torch is even allowed
                # here: the served path is Rust, so a 1 under torch_allowed in
                # a serving process is a policy violation, not a setting.
                METRICS.set("rebar_decoder_rust_loaded",
                            1 if st.get("rust_loaded") else 0)
                METRICS.set("rebar_decoder_torch_allowed",
                            1 if st.get("torch_allowed") else 0)
                METRICS.set("rebar_decoder_serving",
                            1 if st.get("serving") else 0)
            return self._raw(200, METRICS.render().encode("utf-8"),
                             "text/plain; version=0.0.4; charset=utf-8")
        if path in ("/v1/models", "/models"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, {"object": "list", "data": [_model_entry()]})
        model_prefix = next((p for p in ("/v1/models/", "/models/")
                             if path.startswith(p)), None)
        if model_prefix is not None:
            # Same key as the list: a model id is not a secret, but the
            # surface that names what this server answers is one surface.
            if not self._authorized():
                return self._unauthorized()
            mid = urllib.parse.unquote(path[len(model_prefix):]).strip("/")
            if mid == MODEL_ID:
                return self._json(200, _model_entry())
            return self._json(404, {"error": {
                "message": "model %r does not exist" % mid,
                "type": "invalid_request_error", "param": "model",
                "code": "model_not_found"}})
        return _UNHANDLED

    def _get_memory_reads(self, path):
        """Records, memory, recall and learning reads."""
        if path in ("/v1/rebar/records", "/v1/rebar/records/"):
            if not self._authorized():
                return self._unauthorized()
            c, refusal = self._org_read_ctl()
            if refusal is not None:
                return self._org_reply(refusal)
            return self._json(200, _records_payload(user=self._auth_user(),
                                                    controller=c))
        if path in ("/v1/rebar/memory", "/v1/rebar/memory/"):
            if not self._authorized():
                return self._unauthorized()
            c, refusal = self._org_read_ctl()
            if refusal is not None:
                return self._org_reply(refusal)
            return self._json(200, _memory_payload(user=self._auth_user(),
                                                   controller=c))
        if path in ("/v1/rebar/memory/export", "/v1/rebar/memory/export/"):
            if not self._authorized():
                return self._unauthorized()
            c, refusal = self._org_read_ctl()
            if refusal is not None:
                return self._org_reply(refusal)
            return self._json(200, _memory_export(user=self._auth_user(),
                                                  controller=c), {
                "Content-Disposition":
                    'attachment; filename="rebar-memory.json"'})
        if path in ("/v1/rebar/memory/recall", "/v1/rebar/memory/recall/"):
            if not self._authorized():
                return self._unauthorized()
            c, refusal = self._org_read_ctl()
            if refusal is not None:
                return self._org_reply(refusal)
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            asked = query.get("q") or [""]
            # as of a moment: "what did I believe on 1 March" is a different
            # question from "what do I believe", and only one of the two answers
            # may still be true
            as_of = (query.get("as_of") or [""])[0] or None
            return self._json(200, _recall(asked[0], as_of=as_of,
                                           user=self._auth_user(),
                                           controller=c))
        if path in ("/v1/rebar/learning", "/v1/rebar/learning/"):
            if not self._authorized():
                return self._unauthorized()
            # keyless on loopback for the same reason the records and memory
            # reads are: it says what this install has learned, not who asked
            c, refusal = self._org_read_ctl()
            if refusal is not None:
                return self._org_reply(refusal)
            return self._json(200, _learning_payload(user=self._auth_user(),
                                                     controller=c))
        return _UNHANDLED

    def _get_integration_reads(self, path):
        """Aliases, capabilities, canvas, connections, MCP and pipelines."""
        if path in ("/v1/rebar/aliases", "/v1/rebar/aliases/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, self._aliases_payload())
        if path in ("/v1/rebar/capabilities", "/v1/rebar/capabilities/"):
            if not self._authorized():
                return self._unauthorized()
            c, refusal = self._org_read_ctl()
            if refusal is not None:
                return self._org_reply(refusal)
            return self._json(200, {"tools": (c or ctl(
                self._auth_user())).capabilities()})
        if path in ("/v1/rebar/canvas", "/v1/rebar/canvas/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, canvas_integration.state(ctl(self._auth_user()).data))
        if path in ("/v1/rebar/canvas/feed", "/v1/rebar/canvas/feed/"):
            if not self._authorized():
                return self._unauthorized()
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            refresh = any(str(v).lower() in ("1", "true", "yes")
                          for v in qs.get("refresh") or [])
            return self._json(200, canvas_integration.feed(ctl(self._auth_user()).data, refresh=refresh))
        if path in ("/v1/rebar/connections", "/v1/rebar/connections/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, dashboard_connections.state(ctl(self._auth_user()).data))
        if path in ("/v1/rebar/mcp/profile", "/v1/rebar/mcp/profile/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, mcp_client.profiles(ctl(self._auth_user())))
        if path in ("/v1/rebar/pipelines", "/v1/rebar/pipelines/"):
            if not self._authorized():
                return self._unauthorized()
            c, refusal = self._org_read_ctl()
            if refusal is not None:
                return self._org_reply(refusal)
            org = str(self.headers.get("X-Rebar-Org") or "").strip()
            scope = ({"kind": "org", "org": org} if org
                     else {"kind": "personal", "user": self._auth_user()})
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            name = (qs.get("name") or [None])[0]
            try:
                return self._json(200, _pipeline_payload(
                    self._auth_user(), name=name, controller=c, scope=scope))
            except FileNotFoundError:
                return self._json(404, {"error": "pipeline not found"})
            except Exception as exc:
                return self._json(400, {"error": str(exc)})
        if path in ("/v1/rebar/proactive", "/v1/rebar/proactive/"):
            if not self._authorized():
                return self._unauthorized()
            try:
                can_manage, _note = self._admin_gate(
                    "admin", "proactive_tasks")
            except Exception:
                can_manage = True
            return self._json(200, _proactive_payload(
                self._auth_user(), can_manage=can_manage))
        return _UNHANDLED

    def _get_proactive_reads(self, path):
        """Proactive state, tasks, notifications, settings, caps and cost."""
        if path in ("/v1/rebar/proactive/tasks", "/v1/rebar/proactive/tasks/"):
            if not self._authorized():
                return self._unauthorized()
            c = ctl(self._auth_user())
            return self._json(200, {
                "tasks": proactive_mod.task_views(c),
                "timezone": proactive_pipeline.local_zone_name()})
        if path in ("/v1/rebar/proactive/notifications",
                    "/v1/rebar/proactive/notifications/"):
            if not self._authorized():
                return self._unauthorized()
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            include_read = any(str(v).lower() in ("1", "true", "yes")
                               for v in qs.get("all") or [])
            c = ctl(self._auth_user())
            return self._json(200, {
                "notifications": proactive_mod.notifications(
                    c, include_read=include_read),
                "quietHours": proactive_mod.quiet_hours(c),
                "quietNow": proactive_mod.in_quiet_hours(c)})
        if path in ("/v1/rebar/settings/autoweb", "/v1/rebar/settings/autoweb/"):
            if not self._authorized():
                return self._unauthorized()
            c = ctl(self._auth_user())
            return self._json(200, {"auto_web": bool(getattr(c, "_auto_web", False))})
        if path in ("/v1/rebar/harness/caps", "/v1/rebar/harness/caps/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, harness_status.memory_usage(
                user=self._auth_user(),
                data_root=ctl(self._auth_user()).data))
        if path in ("/v1/rebar/connections/feed",
                    "/v1/rebar/connections/feed/"):
            if not self._authorized():
                return self._unauthorized()
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            refresh = any(str(v).lower() in ("1", "true", "yes")
                          for v in qs.get("refresh") or [])
            return self._json(200, dashboard_connections.feed(
                ctl(self._auth_user()).data, refresh=refresh))
        if path in ("/v1/rebar/cost", "/v1/rebar/cost/"):
            if not self._authorized():
                return self._unauthorized()
            # a rate, not a ledger: keyless on loopback like the records and
            # memory reads, because it says what this process has spent and
            # nothing about who asked
            return self._json(200, _cost_payload())
        return _UNHANDLED

    def _get_identity_reads(self, path):
        """The caller's own profile, sessions, keys and the user directory."""
        if path in ("/v1/rebar/me", "/v1/rebar/me/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, self._me_payload())
        if path in ("/v1/rebar/server/config", "/v1/rebar/server/config/"):
            if not self._authorized():
                return self._unauthorized()
            return self._server_admin_get()
        if path in ("/v1/rebar/enroll", "/v1/rebar/enroll/"):
            if not self._authorized():
                return self._unauthorized()
            return self._enroll_get()
        if path in ("/v1/rebar/auth/me", "/v1/rebar/auth/me/"):
            if not self._authorized():
                return self._unauthorized()
            return self._auth_me_get()
        if path in ("/v1/rebar/auth/sessions", "/v1/rebar/auth/sessions/"):
            if not self._authorized():
                return self._unauthorized()
            return self._auth_sessions_get()
        if path in ("/v1/rebar/service-keys", "/v1/rebar/service-keys/"):
            if not self._authorized():
                return self._unauthorized()
            return self._service_keys_get()
        if path in ("/v1/rebar/me/profile", "/v1/rebar/me/profile/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, ctl(self._auth_user()).profile())
        if path in ("/v1/rebar/me/onboarding", "/v1/rebar/me/onboarding/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, ctl(self._auth_user()).onboarding())
        if path in ("/v1/rebar/users", "/v1/rebar/users/"):
            # The operator directory is installation-wide, so it is the one
            # read here that needs the platform-admin role rather than
            # membership of some organisation.
            if not self._authorized():
                return self._unauthorized()
            if not self._require_admin():
                return
            return self._org_reply(ctl(self._auth_user()).user_directory())
        return _UNHANDLED

    def _oidc_login_get(self):
        limited = self._login_limited()
        if limited is not None:
            return limited
        try:
            url, state = identity.oidc_start(
                self._safe_next((self._query().get("next") or [None])[0]))
        except identity.IdentityError as exc:
            return self._json(exc.status, exc.payload())
        return self._redirect(url, {"Set-Cookie": identity.state_cookie(state)})

    def _oidc_callback_get(self):
        limited = self._login_limited()
        if limited is not None:
            return limited
        query = {key: values[-1] for key, values in self._query().items()}
        state = identity.cookies(self.headers.get("Cookie")).get(
            identity.OIDC_STATE_COOKIE)
        try:
            user, _claims, next_path = identity.oidc_finish(
                query, state, ip=self._client_ip())
            token, payload = identity.session_store().issue(
                user, method="oidc", ip=self._client_ip(),
                user_agent=self.headers.get("User-Agent"),
                locale=locale_scope.from_request(self.headers))
        except identity.IdentityError as exc:
            return self._json(exc.status, exc.payload(), {
                "Set-Cookie": identity.clear_state_cookie()})
        next_path = self._safe_next(next_path)
        return self._redirect(
            next_path,
            {"Set-Cookie": identity.session_cookie(token),
             "X-Rebar-Session-Expires": str(payload["exp"])})

    def _auth_me_get(self):
        principal = getattr(self, "_principal", None) or {}
        return self._json(200, {
            "user": self._auth_user(), "admin": self._is_admin(),
            "auth": {"method": principal.get("method"),
                     "session_method": principal.get("session_method"),
                     "session": bool(principal.get("session_id")),
                     "locale": principal.get("locale")
                     or locale_scope.effective()}})

    def _auth_sessions_get(self):
        qs = self._query()
        user = (qs.get("user") or [self._auth_user()])[-1]
        if user != self._auth_user() and not self._is_admin():
            return self._json(403, {"error": {
                "message": "admin user required"}})
        current = (getattr(self, "_principal", None) or {}).get("session_id")
        rows = identity.session_store().list(user)
        for row in rows:
            row["current"] = row.get("id") == current
        return self._json(200, {"user": user, "sessions": rows})

    def _service_keys_get(self):
        if not self._require_admin():
            return
        qs = self._query()
        user = (qs.get("user") or [None])[-1]
        return self._json(200, {"keys": identity.service_key_store().list(
            user)})

    def _aliases_payload(self):
        """Persisted name relationships the resolver can use: plain
        fact titles (alias edges) and learned aliases, each with its
        source kind so the panel can delete the right store."""
        c = ctl(self._auth_user())
        facts = []
        try:
            for r in c._read("facts") or []:
                title = str(r.get("title") or "").strip()
                if not title or re.match(r"^(.+?)'s\s+.+$", title, re.I):
                    continue
                facts.append({"from": title,
                              "to": str(r.get("value") or ""),
                              "kind": "fact"})
        except Exception:
            pass
        learned = []
        try:
            for r in c._learn_get() or []:
                learned.append({"from": r.get("from"),
                                "to": r.get("to"), "kind": "learned",
                                "created": r.get("created")})
        except Exception:
            pass
        return {"facts": facts, "learned": learned}
