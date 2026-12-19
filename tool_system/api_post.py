"""Part of rebar_api: PostRoutes."""
from api_text import (COMPACTION_MARK, DSH_NOTICE_RE, SYS_REM_RE,  # noqa: E402,F401
                      _diagram_envelope, _kv_md, _normalize, _say,
                      _since, compaction_checkpoint, extract_user_text,
                      json_body_problem, reject_json_constant,
                      session_id_of, strip_answer_scaffolding, ui_metadata)
import api_errors  # noqa: E402
import canvas_integration  # noqa: E402
import dashboard_connections  # noqa: E402
from trace_render import (LAST_TRACE, TRACE_FOOTER,  # noqa: E402,F401
                          build_trace_document, compose_trace,
                          format_event_line, format_trace)
import harness_status  # noqa: E402  (caps, store usage, cache split)
import locale_scope  # noqa: E402  (per-turn language, never a process global)
import json
from api_mcp_turn import (MCP_TOOLS, _mcp_turn, _record_route_words,  # noqa: E402,F401
                          mcp_can_own_turn, mcp_client)
import proactive as proactive_mod  # noqa: E402
import pipeline as proactive_pipeline  # noqa: E402
import random
import rebar_ops  # noqa: E402  (own module, after the path is set)
import time
import urllib.parse
from api_core import (
    ADMIN_ROUTES,
    FILE_HANDLE_RE,
    IDEM,
    MAX_INFLIGHT,
    METRICS,
    MODEL_ID,
    _TURN_SLOTS,
    _chat_shape_error,
    _proactive_payload)  # noqa: E402

"""Part of rebar_api: PostRoutes.

Split out of the HTTP surface; every method
here is mixed into the one Handler class in rebar_api.
"""

from api_core import *  # noqa: F401,F403  (shared names)
class PostRoutes:
    def do_POST(self):
        """Take a turn slot first, so a flood is refused instead of queued.

        The socket timeout bounds one stalled connection; this bounds how many
        can be in flight at all. A refusal with a sentence and a 503 is the
        honest answer when the alternative is unbounded threads.
        """
        # Login, logout and provisioning are not turns: they run before the
        # workspace gate and the turn-slot budget, because a caller who is not
        # yet anyone still has to be able to become someone.
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/scim/v2/"):
            return self._scim_route("POST", path)
        if path in ("/v1/rebar/auth/local", "/v1/rebar/auth/local/"):
            return self._auth_local_login()
        if path in ("/v1/rebar/auth/logout", "/v1/rebar/auth/logout/"):
            return self._auth_logout()
        # Refuse an unauthenticated request before it can hold a turn slot:
        # a client that never sends a body would otherwise park one of the
        # bounded slots for the whole socket timeout, with no key at all.
        if not self._authorized():
            # Do not read a body for an unauthenticated caller: closing is
            # both safe (nothing is left to parse) and cheaper than waiting
            # for bytes it was never entitled to have processed.
            self.close_connection = True
            return self._unauthorized()
        if not _TURN_SLOTS.acquire(blocking=False):
            METRICS.inc("rebar_rejected_total", {"why": "busy"})
            self.close_connection = True      # the body was never read
            return self._json(503, {"error": {
                "message": "busy: %d turns already running, retry shortly"
                           % MAX_INFLIGHT,
                "type": "service_unavailable", "code": "overloaded"}},
                {"Retry-After": "1"})
        try:
            return self._post()
        except (BrokenPipeError, ConnectionResetError) as exc:
            # The client left before the answer was delivered. Nothing was
            # received and no state is wrong, so this is not a 500: the old
            # path logged one and then could not even send it.
            rebar_ops.log(rid=getattr(self, "_rid", ""), event="client_gone",
                          path=self._route(), error=type(exc).__name__)
            self.close_connection = True
            return None
        except Exception as exc:
            status, payload = api_errors.http_error(
                exc, getattr(self, "_rid", ""))
            rebar_ops.log(rid=getattr(self, "_rid", ""), event="post_error",
                          path=self._route(), status=status,
                          error=type(exc).__name__, detail=str(exc)[:300])
            if getattr(self, "_code", 0):
                # a response already started (a stream): a second one would
                # corrupt it, so the honest move left is to close
                if getattr(self, "_sse", False):
                    # terminate the chunked SSE body: without this the
                    # client sees a truncated stream, not a finished one
                    try:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except Exception:
                        pass
                self.close_connection = True
                return None
            try:
                return self._json(status, payload)
            except Exception:
                self.close_connection = True
                return None
        finally:
            _TURN_SLOTS.release()


    def _auth_local_login(self):
        """Dev fallback: passwordless login on a machine that asked for it.

        REBAR_LOCAL_AUTH=1 is the switch, loopback is the boundary, and
        REBAR_LOCAL_USERS names who may be entered as. Nothing here exists
        unless the operator turned it on; a deployment with OIDC never needs
        it.
        """
        if not identity.local_auth_enabled():
            return self._json(404, {"error": {"message": "not found"}})
        limited = self._login_limited()
        if limited is not None:
            return limited
        source = self._client_ip()
        secret = identity.local_auth_token()
        given = identity.bearer(self.headers)
        ok_source = identity.trusted_proxy_source(source)
        if not ok_source and secret:
            try:
                ok_source = hmac.compare_digest(given, secret)
            except TypeError:
                ok_source = False
        if not ok_source:
            identity.audit("local_login_refused", outcome="denied",
                           ip=source, detail={"reason": "source"})
            return self._json(403, {"error": {
                "message": "local login is only allowed from the loopback "
                           "hop"}})
        body = self._read_body()
        if body is None:
            return
        user = str(body.get("user") or CHAT_USER)
        allowed = identity.local_auth_users()
        if allowed and user not in allowed:
            identity.audit("local_login_refused", outcome="denied", user=user,
                           ip=source, detail={"reason": "not_allowed"})
            return self._json(403, {"error": {
                "message": "that user is not in REBAR_LOCAL_USERS"}})
        if not allowed and user != CHAT_USER:
            return self._json(403, {"error": {
                "message": "name the users in REBAR_LOCAL_USERS to enter as "
                           "anyone but the chat user"}})
        if not _valid_user(user):
            return self._json(400, {"error": {"message":
                                              "invalid user name"}})
        provisioned = identity.scim_directory().by_name(user)
        if provisioned is not None and not provisioned.get("active", True):
            identity.audit("local_login_refused", outcome="denied", user=user,
                           ip=source, detail={"reason": "deprovisioned"})
            return self._json(403, {"error": {
                "message": "that user has been deprovisioned"}})
        token, payload = identity.session_store().issue(
            user, method="local", ip=source,
            user_agent=self.headers.get("User-Agent"),
            locale=locale_scope.from_request(self.headers, body))
        return self._json(200, {"ok": True, "user": user,
                                "method": "local",
                                "expires": payload["exp"]},
                          {"Set-Cookie": identity.session_cookie(token),
                           "Cache-Control": "no-store"})
    def _auth_logout(self):
        """Revoke the presented session if it is one; idempotent on purpose."""
        token = identity.request_session_token(self.headers)
        if token:
            record = identity.verify_session(token, ip=self._client_ip(),
                                             touch=False)
            if record:
                identity.session_store().revoke(record["sid"],
                                                reason="logout")
        return self._json(200, {"ok": True},
                          {"Set-Cookie": identity.clear_session_cookie()})
    def _auth_sessions_revoke(self):
        body = self._read_body()
        if body is None:
            return
        user = str(body.get("user") or self._auth_user())
        if user != self._auth_user() and not self._is_admin():
            return self._json(403, {"error": {
                "message": "admin user required"}})
        store = identity.session_store()
        if body.get("all"):
            gone = store.revoke_user(user, reason="revoked_by_request",
                                     actor=self._auth_user())
            return self._json(200, {"ok": True, "user": user,
                                    "revoked": len(gone)})
        sid = str(body.get("session_id") or body.get("id") or "")
        if not sid:
            return self._json(400, {"error": {
                "message": "session_id or all is required"}})
        owner = [row for row in store.list(user) if row.get("id") == sid]
        if not owner:
            return self._json(404, {"error": {
                "message": "no such session for that user"}})
        store.revoke(sid, reason="revoked_by_request",
                     actor=self._auth_user())
        return self._json(200, {"ok": True, "session": sid})
    def _service_keys_post(self):
        if not self._require_admin():
            self._discard_body()
            return
        body = self._read_body()
        if body is None:
            return
        store = identity.service_key_store()
        if body.get("revoke") or body.get("action") == "revoke":
            out = store.revoke(str(body.get("id") or ""),
                               actor=self._auth_user())
            if not out:
                return self._json(404, {"error": {
                    "message": "no such service key"}})
            return self._json(200, {"ok": True, "key": out})
        try:
            token, record = store.create(
                str(body.get("user") or self._auth_user()),
                label=body.get("label"),
                expires_days=body.get("expires_days"),
                actor=self._auth_user())
        except identity.IdentityError as exc:
            return self._json(exc.status, exc.payload())
        # The clear token is returned exactly once; it is never stored.
        return self._json(201, {"ok": True, "token": token, "key": record},
                          {"Cache-Control": "no-store"})
    def _service_keys_revoke(self):
        if not self._require_admin():
            self._discard_body()
            return
        body = self._read_body()
        if body is None:
            return
        out = identity.service_key_store().revoke(
            str(body.get("id") or body.get("key") or ""),
            actor=self._auth_user())
        if not out:
            return self._json(404, {"error": {
                "message": "no such service key"}})
        return self._json(200, {"ok": True, "key": out})

    def _verify_route(self):
        """Check one receipt: pure arithmetic over the evidence it carries.

        No key and no turn slot, because this reads no store and reaches no
        model: the body is the evidence, the loopback bind is the boundary. The
        body is still bounded before it is read, for the same reason the chat
        path bounds it, and an unreadable body is refused rather than guessed at.
        """
        req = self._read_body()
        if req is None:
            return
        receipt = req.get("receipt") if isinstance(req, dict) else None
        if receipt is None and isinstance(req, dict):
            receipt = req
        return self._json(200, verify.verify(receipt))

    def _aliases_route(self, create):
        """Persist (`create`) or drop (`delete`) one alias.

        Create goes through the ordinary teaching turn so every
        gate (hostile/secret scan, confirm flow) applies exactly as
        if the user had said the sentence. Delete of a learned alias
        uses the learning store; delete of a fact alias rewrites the
        facts archive through the unfiltered load, so hidden records
        are never dropped by a filtered read-modify-write.
        """
        req = self._read_body()
        if req is None:
            return
        body = req if isinstance(req, dict) else {}
        frm = str(body.get("from") or "").strip()
        if not frm:
            return self._json(400, {"error": {"message":
                                              "say which 'from' name"}})
        c = ctl(self._auth_user())
        if create:
            to = str(body.get("to") or "").strip()
            if not to:
                return self._json(400, {"error": {"message":
                                                  "say which 'to' name"}})
            r = c.handle("remember that %s is %s" % (frm, to))
            if isinstance(r, dict) and r.get("status") == "pending_confirm":
                r = c.handle("confirm")
            return self._json(200, {"result": r,
                                    "aliases": self._aliases_payload()})
        if str(body.get("kind") or "fact") == "learned":
            gone = c.forget_learning(frm)
            return self._json(200, {"forgotten": gone,
                                    "aliases": self._aliases_payload()})
        # No turn scope here: over HTTP/MCP the controller is a proxy, and a
        # context manager cannot cross the wire (it comes back as its repr).
        # _save keeps its own write guard; the read-modify-write window is a
        # concurrent-writer risk this single-operator dashboard accepts.
        rows = c._load("facts") or []
        keep = [r for r in rows
                if not (str(r.get("title") or "").strip()
                        and str(r["title"]).strip().lower() == frm.lower()
                        and not re.match(r"^(.+?)'s\s+.+$",
                                         str(r["title"]), re.I))]
        deleted = len(rows) - len(keep)
        if deleted:
            c._save("facts", keep)
        return self._json(200, {"deleted": deleted,
                                "aliases": self._aliases_payload()})

    def _forget_learning_route(self):
        """Drop a lesson, or every lesson, on the owner's word.

        Destructive, so it sits behind the key with the other writes, and it
        insists on being told what to forget: a body naming neither a phrase nor
        `all` is refused rather than read as "everything", because the wrong
        default here throws away the only copy.
        """
        req = self._read_body()
        if req is None:
            return
        body = req if isinstance(req, dict) else {}
        phrase = body.get("phrase")
        if isinstance(phrase, str) and phrase.strip():
            gone = ctl(self._auth_user()).forget_learning(phrase)
        elif body.get("all") is True:
            gone = ctl(self._auth_user()).forget_learning(None)
        else:
            return self._json(400, {"error": {"message":
                "say which phrase to forget, or \"all\": true"}})
        out = {"forgotten": gone}
        out.update(_learning_payload(user=self._auth_user()))
        return self._json(200, out)

    def _import_route(self):
        """Merge a portable copy back into this machine's memory.

        A write, so it asks for the key the chat path asks for, unlike the two
        reads: anyone who can reach this port on this machine may ask what is
        remembered, and only someone holding the key may add to it. The key is
        checked before the body is read, so a flood of imports cannot make the
        process read and parse a large body it will then refuse anyway.
        """
        req = self._read_body()
        if req is None:
            return
        body = req if isinstance(req, dict) else {}
        bundle = body.get("bundle")
        doc = bundle if isinstance(bundle, dict) else body
        # A dry run is asked for either way, because both were tried by hand
        # within a minute of the route existing: in the body for a client, and
        # in the query string for a person with curl. Ignoring the second would
        # have been a silent write where someone expected a rehearsal.
        asked = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        dry = (bool(body.get("dryRun"))
               or any(str(v).lower() in ("1", "true", "yes")
                      for v in asked.get("dryRun") or []))
        # The reader is the one the command line uses, so the two ways in cannot
        # drift into accepting different documents or skipping different items.
        # Imported here rather than at the top for the same reason totem_client
        # is: a machine that has the mirror switched off still serves the rest.
        import memory_import
        # the import is a write by this workspace: claim the rows for the
        # authenticated user so a bundle can never plant a memory another
        # user would read as their own
        got = memory_import.import_document(doc, write=not dry,
                                           owner=self._auth_user())
        return self._json(400 if got.get("reason") else 200, got)
