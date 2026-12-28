"""Part of rebar_api: OrgRoutes."""
from core_py.loud import fell_back as _fell_back
import urllib.parse
from api_core import (
    METRICS,
    _ORG_SUBS)  # noqa: E402

"""Part of rebar_api: OrgRoutes.

Split out of the HTTP surface; every method
here is mixed into the one Handler class in rebar_api.
"""

from api_core import *  # noqa: F401,F403  (shared names)
class OrgRoutes:
    def _me_payload(self):
        c = ctl(self._auth_user())
        orgs = c.org_list()
        principal = getattr(self, "_principal", None) or {}
        return {"user": self._auth_user(), "admin": self._is_admin(),
                "profile": c.profile(), "onboarding": c.onboarding(),
                "orgs": orgs.get("orgs") if isinstance(orgs, dict) else [],
                # Additive: the dashboard contract keeps every old key, while
                # a client can tell a session from a service key or a legacy
                # bearer without guessing from REBAR_* configuration, and a
                # client that reached this server by URL can show which one.
                "server": server_mode.metadata(),
                "auth": {"method": principal.get("method"),
                         "session_method": principal.get("session_method"),
                         "session": bool(principal.get("session_id"))}}

    # -- server profile, discovery and enrollment ----------------------
    # A remote client has three questions before it has a user: is this a
    # Rebar, what may I do here, and where do I join? Discovery answers the
    # first two without a credential; enrollment answers the third for a
    # person who has just logged in but has no organisation yet.
    def _discovery_limited(self):
        ok, retry = _DISCOVERY_RATE.take("discovery:" + self._client_ip())
        if ok:
            return None
        return self._json(429, {"error": {
            "message": "too many discovery requests, retry in %ds" % retry}},
            {"Retry-After": str(retry)})

    def _server_metadata_get(self):
        limited = self._discovery_limited()
        if limited is not None:
            return limited
        return self._json(200, server_mode.metadata())

    def _server_admin_get(self):
        """Operator view: identity source, data root and warnings, no keys."""
        if not self._require_admin():
            return
        root = server_mode.data_root()
        meta = server_mode.metadata(root)
        meta["admin"] = {
            "data_root": root,
            "tenant_root": server_mode.orgs_root(root),
            "identity_file": server_mode.identity_path(root),
            "identity_exists": os.path.isfile(
                server_mode.identity_path(root)),
            "organisation_count": server_mode.count_orgs(root),
            "bind_host": server_mode.bind_host(),
            "warnings": server_mode.warnings(root),
            "migration": server_mode.migrate(root, apply=False),
        }
        return self._json(200, meta)

    def _join_policy_refusal(self, code=None):
        """The server-wide join policy, as a refusal dict or None.

        It applies to the enrollment surface in server mode. Local mode keeps
        the organisation model's own join modes, so an existing install does
        not change behaviour because a new deployment knob exists.
        """
        if not server_mode.is_server():
            return None
        policy = server_mode.join_policy()
        if policy == "open":
            return None
        if policy == "invite" and code:
            return None
        if policy == "closed":
            return {"ok": False, "code": "forbidden",
                    "error": "joining is closed on this server; an "
                             "administrator must add you"}
        return {"ok": False, "code": "invite_required",
                "error": "this server requires an invite code to join"}

    def _join_limited(self):
        ok, retry = _ENROLL_RATE.take("join:" + self._client_ip())
        if ok:
            return None
        return self._json(429, {"error": {
            "message": "too many join attempts, retry in %ds" % retry,
            "type": "rate_limit_error", "code": "rate_limit_exceeded"}},
            {"Retry-After": str(retry)})

    def _enroll_state(self, c):
        orgs = c.org_list()
        return {"user": self._auth_user(),
                "profile": c.profile(),
                "onboarding": c.onboarding(),
                "orgs": orgs.get("orgs") if isinstance(orgs, dict) else []}

    def _enroll_get(self):
        c = ctl(self._auth_user())
        meta = server_mode.metadata()
        return self._json(200, dict(self._enroll_state(c),
                                    ok=True, server=meta,
                                    join=meta["join"]))

    def _enroll_post(self, body):
        """One onboarding action: join, create_org, profile or complete."""
        action = str(body.get("action") or "")
        c = ctl(self._auth_user())
        if action in ("join", "create_org"):
            limited = self._join_limited()
            if limited is not None:
                return limited
        if action == "join":
            code = body.get("code")
            org = body.get("org")
            if not code and not org:
                return self._json(400, {"error": {
                    "message": "join needs a code or an org"}})
            refusal = self._join_policy_refusal(code)
            if refusal is not None:
                return self._org_reply(refusal)
            if org:
                refusal = server_mode.member_quota_refusal(org)
                if refusal is not None:
                    return self._org_reply(refusal)
            out = (c.org_join(org, code=code) if org
                   else c.org_invite_accept(code))
            out = self._after_join(c, out)
        elif action == "create_org":
            refusal = server_mode.org_quota_refusal()
            if refusal is not None:
                return self._org_reply(refusal)
            out = c.org_create(body.get("name"), slug=body.get("slug"))
        elif action == "profile":
            fields = {k: body.get(k) for k in
                      ("display_name", "email", "locale", "timezone",
                       "onboarded") if k in body}
            out = c.profile_set(**fields)
        elif action == "complete":
            out = c.onboarding_step(body.get("step"), body.get("value"))
        else:
            return self._json(400, {"error": {
                "message": "action must be join, create_org, profile or "
                           "complete"}})
        if isinstance(out, dict) and out.get("ok") is False:
            self._audit("enrollment_refused", outcome="denied",
                        detail={"action": action,
                                "code": out.get("code")})
            return self._org_reply(out)
        self._audit("enrollment", detail={"action": action})
        return self._json(200, dict(self._enroll_state(c), ok=True,
                                    action=action, result=out))

    def _after_join(self, c, out):
        """Undo a join that would exceed the deployment's member ceiling.

        An invite code finds its own organisation, so the ceiling cannot be
        checked before the engine accepts it. The new membership is the only
        state the accept wrote, and a fresh member can always leave, so the
        refusal is honest rather than a report of a state that stayed over
        quota. The invite use is already consumed: a deployment at its
        ceiling should hand out no more invites.
        """
        if not (isinstance(out, dict) and out.get("ok")):
            return out
        org = out.get("org")
        refusal = server_mode.member_quota_refusal(org, after_join=True)
        if refusal is None:
            return out
        undone = c.org_leave(org)
        refusal["detail"] = {
            "org": org,
            "left": bool(isinstance(undone, dict) and undone.get("ok")),
        }
        return refusal

    def _org_get(self, org, sub):
        c = ctl(self._auth_user())
        if org is None:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            all_orgs = any(str(v).lower() in ("1", "true", "yes")
                           for v in qs.get("all") or [])
            if all_orgs and not self._is_admin():
                return self._json(403, {"error": {
                    "message": "admin user required"}})
            return self._org_reply(c.org_list(all_orgs=all_orgs))
        if sub is None:
            return self._org_reply(c.org_get(org))
        if sub not in _ORG_SUBS:
            return self._json(404, {"error": {"message": "not found"}})
        if sub == "members":
            return self._org_reply(c.org_members(org))
        if sub == "invites":
            return self._org_reply(c.org_invites(org))
        if sub == "settings":
            return self._org_reply(c.org_settings(org))
        if sub == "audit":
            return self._org_reply(c.org_audit(org))
        if sub == "audit_verify":
            return self._org_reply(c.org_audit_verify(org))
        if sub == "activity":
            return self._org_reply(c.org_activity(org))
        if sub == "quota":
            return self._org_reply(c.org_quota(org))
        if sub == "learning":
            return self._org_reply(c.org_learning(org))
        if sub == "secrets":
            return self._org_reply(c.org_secrets(org))
        if sub == "budget":
            return self._org_reply(c.org_budget(org))
        if sub == "sync":
            return self._org_reply(c.org_sync(org))
        if sub == "spaces":
            return self._org_reply(c.space_list(org=org))
        # audit_prune is a POST-only action: a GET must not fall through to
        # another resource (it used to answer the secrets list).
        return self._json(404, {"error": {"message": "not found"}})

    def _org_post(self, org, sub, body):
        c = ctl(self._auth_user())
        if org is None:
            refusal = server_mode.org_quota_refusal()
            if refusal is not None:
                return self._org_reply(refusal)
            return self._org_reply(c.org_create(
                body.get("name"), slug=body.get("slug")))
        if sub is None:
            if self._flag(body.get("delete")):
                return self._org_reply(c.org_delete(org))
            return self._org_reply(c.org_update(
                org, name=body.get("name"), join_mode=body.get("join_mode")))
        if sub == "members":
            action = str(body.get("action") or "add")
            if action == "add":
                refusal = server_mode.member_quota_refusal(org)
                if refusal is not None:
                    return self._org_reply(refusal)
                return self._org_reply(c.org_member_add(
                    org, body.get("user"), role=body.get("role") or "member"))
            if action == "remove":
                return self._org_reply(c.org_member_remove(
                    org, body.get("user")))
            if action == "role":
                return self._org_reply(c.org_member_set_role(
                    org, body.get("user"), body.get("role")))
            return self._json(400, {"error": {"message":
                                              "action must be add, remove or role"}})
        if sub == "invites":
            action = str(body.get("action") or "create")
            if action == "create":
                return self._org_reply(c.org_invite_create(
                    org, role=body.get("role") or "member",
                    email=body.get("email"),
                    expires_days=body.get("expires_days", 7),
                    max_uses=body.get("max_uses", 1)))
            if action == "revoke":
                return self._org_reply(c.org_invite_revoke(
                    org, body.get("id") or body.get("invite")))
            return self._json(400, {"error": {"message":
                                              "action must be create or revoke"}})
        if sub == "audit_prune":
            return self._org_reply(c.org_audit_prune(
                org, days=body.get("days")))
        if sub == "settings":
            patch = body.get("settings") if isinstance(
                body.get("settings"), dict) else body
            patch = {k: v for k, v in patch.items() if k != "org"}
            return self._org_reply(c.org_settings_set(org, patch))
        if sub == "spaces":
            return self._org_reply(self._space_action(c, org, body))
        if sub == "secrets":
            action = str(body.get("action") or "set")
            if action == "set":
                return self._org_reply(c.org_secret_set(
                    org, body.get("name"), body.get("value")))
            if action == "delete":
                return self._org_reply(c.org_secret_delete(
                    org, body.get("name")))
            return self._json(400, {"error": {"message":
                                              "action must be set or delete"}})
        if sub == "join":
            refusal = self._join_policy_refusal(body.get("code"))
            if refusal is not None:
                return self._org_reply(refusal)
            refusal = server_mode.member_quota_refusal(org)
            if refusal is not None:
                return self._org_reply(refusal)
            return self._org_reply(c.org_join(org, code=body.get("code")))
        if sub == "leave":
            return self._org_reply(c.org_leave(org))
        if sub == "delete":
            return self._org_reply(c.org_delete(org))
        if sub == "learning":
            if str(body.get("action") or "") != "migrate":
                return self._json(400, {"error": {
                    "message": "action must be migrate"}})
            return self._org_reply(c.org_learning_migrate(org))
        if sub == "budget":
            action = str(body.get("action") or "set")
            if action == "set":
                return self._org_reply(c.org_budget_set(
                    org, body.get("limits") or body.get("budget") or {},
                    member=body.get("member")))
            if action == "reserve":
                return self._org_reply(c.org_budget_reserve(
                    org, body.get("unit"), amount=body.get("amount", 1),
                    lease_seconds=body.get("lease_seconds", 60),
                    request_id=body.get("request_id")))
            if action == "commit":
                return self._org_reply(c.org_budget_commit(
                    org, body.get("lease"), amount=body.get("amount")))
            if action == "release":
                return self._org_reply(c.org_budget_release(
                    org, body.get("lease"), reason=body.get("reason")))
            return self._json(400, {"error": {"message":
                                              "action must be set, reserve, "
                                              "commit or release"}})
        if sub == "sync":
            action = str(body.get("action") or "merge")
            if action == "merge":
                return self._org_reply(c.org_sync_merge(
                    org, body.get("ops") or []))
            if action == "ack":
                return self._org_reply(c.org_sync_ack(
                    org, body.get("op_ids") or body.get("ops") or []))
            if action == "configure":
                return self._org_reply(c.org_sync_configure(
                    org, origin=body.get("origin"), epoch=body.get("epoch")))
            if action == "resolve":
                return self._org_reply(c.org_sync_resolve(
                    org, body.get("conflict")))
            if action == "reconcile":
                return self._org_reply(c.org_sync_reconcile(org))
            return self._json(400, {"error": {"message":
                                              "action must be merge, ack, "
                                              "configure, resolve or "
                                              "reconcile"}})
        return self._json(404, {"error": {"message": "not found"}})

    def _space_action(self, c, org, body):
        """Map one /orgs/<org>/spaces request onto the controller methods."""
        action = str(body.get("action") or "list")
        if action == "list":
            return c.space_list(org=org)
        if action == "get":
            return c.space_get(body.get("space"))
        if action == "create":
            return c.space_create(body.get("kind"), body.get("name"),
                                  parent=body.get("parent"), org=org)
        if action == "member_add":
            return c.space_member_add(body.get("space"), body.get("user"),
                                      role=body.get("role") or "reader")
        if action == "member_remove":
            return c.space_member_remove(body.get("space"), body.get("user"))
        if action == "delete":
            return c.space_delete(body.get("space"))
        if action == "set_space":
            return c.set_space(body.get("space"))
        if action == "relations":
            return c.relation_list(body.get("object") or body.get("space"))
        if action == "relation_add":
            return c.relation_add(body.get("object"), body.get("relation"),
                                  body.get("subject"))
        if action == "relation_remove":
            return c.relation_remove(body.get("object"), body.get("relation"),
                                     body.get("subject"))
        if action == "check":
            return c.access_check(body.get("principal"), body.get("object"),
                                  body.get("relation"))
        if action == "record":
            return c.record_acl(body.get("tool"), body.get("record"))
        if action == "share":
            return c.share_record(body.get("tool"), body.get("record"),
                                  body.get("principal"),
                                  role=body.get("role") or "reader")
        if action == "unshare":
            return c.unshare_record(body.get("tool"), body.get("record"),
                                    body.get("principal"))
        if action == "report":
            return c.acl_report()
        if action == "migrate":
            return c.acl_migrate(write=bool(body.get("write")))
        return {"ok": False, "code": "invalid_action",
                "error": "unknown spaces action %r" % action}

    def _org_turn_begin(self, org):
        """Authorise, meter and remember one org-scoped turn.

        Returns an already-sent refusal, or None when the turn may run. The
        controller that runs it is the organisation's shared workspace, which
        is why records, memory, retrieval and learning are all in the same
        scope without any tool needing a flag of its own.
        """
        c = ctl(self._auth_user())
        scope = c.org_scope(org)
        if not scope.get("ok"):
            return self._org_reply(scope)
        quota = c.org_consume_turn(org)
        if not quota.get("ok"):
            return self._org_reply(quota)
        self._org = scope.get("org")
        self._org_role = scope.get("role")
        try:
            c.org_note_turn(self._org)
        except Exception:  # noqa: BLE001 - audit must not break the turn
            _fell_back()
            pass
        return None

    def _turn_ctl(self):
        """The controller one turn runs on: the org workspace or the person."""
        org = getattr(self, "_org", None)
        if org:
            return ctl("org-" + org)
        return ctl(self._auth_user())

    def _engine_session_id(self, sid):
        """The session key the engine's own turn state uses.

        An organisation's workspace is one controller shared by every
        member, so a bare session id would put two people's pending
        confirmations, plan and last action in one slot: a member who
        reused the id could confirm a write another member armed. The
        acting person is part of the key, while the workspace (records,
        memory, retrieval) stays shared. The session-context store is
        already scoped by user, so it keeps the caller's plain id.
        """
        if not sid or not getattr(self, "_org", None):
            return sid
        return "%s\x1f%s" % (self._auth_user(), sid)

    def _org_read_ctl(self):
        """(controller, refusal) for a read that names X-Rebar-Org.

        A viewer may read the shared workspace, so this check is looser than
        the turn check; it never meters anything. No header means the person's
        own workspace, exactly as before organisations existed.
        """
        org = str(self.headers.get("X-Rebar-Org") or "").strip()
        if not org:
            return None, None
        scope = ctl(self._auth_user()).org_scope(org, for_turn=False)
        if not scope.get("ok"):
            return None, scope
        return ctl("org-" + org), None

    def _org_write_ctl(self):
        """(controller, refusal) for a write that names X-Rebar-Org.

        Unlike a read, a write needs a role that may act for the organisation:
        a viewer can see the shared workspace but not change it. The check
        does not spend an organisation turn, because managing a pipeline is
        not a model turn.
        """
        org = str(self.headers.get("X-Rebar-Org") or "").strip()
        if not org:
            return None, None
        scope = ctl(self._auth_user()).org_scope(org)
        if not scope.get("ok"):
            return None, scope
        return ctl("org-" + org), None

    def _admin_gate(self, tool, action):
        """(ok, note) for one management capability, from the harness policy.

        The policy is loaded here, in the API process, because it is the same
        environment the tool server is given; no policy configured means the
        documented default-open single-user behaviour. A policy that cannot
        load denies: a configured guard must never silently disappear.
        """
        try:
            import rebartools.rebar_access as _ra
            pol = _ra.load_policy()
        except Exception as exc:
            _fell_back()
            return False, "the access policy could not be loaded (%s)" % (
                type(exc).__name__,)
        if pol is None:
            return True, None
        ok, note = _ra.SafePolicy(pol).allowed(self._auth_user(), {
            "kind": "admin", "tool": tool, "action": action,
            "mutation": True,
            # This route *is* the administrative surface, so it declares
            # that capability. Without it CapabilityPolicy would deny every
            # management route even when RulePolicy explicitly allowed it.
            "spec": {"capability": {"privileges": ["administrative"]}}})
        return bool(ok), note

    def _admin_refusal(self, tool, action):
        """A 403 response when the policy denies, else None."""
        ok, note = self._admin_gate(tool, action)
        if ok:
            return None
        METRICS.inc("rebar_rejected_total", {"why": "policy"})
        return self._json(403, {"error": {
            "message": "the access policy denies %s:%s" % (tool, action),
            "note": note}})

    _ORG_STATUS = {"forbidden": 403, "not_found": 404, "rate_limited": 429,
                   "quota_exceeded": 409, "already_member": 409,
                   "invite_required": 403,
                   "invite_invalid": 404, "invite_expired": 410,
                   "invite_revoked": 410, "invite_used": 410,
                   "owner_must_transfer": 409, "org_exists": 409,
                   "store_corrupt": 500, "budget_exceeded": 429,
                   "invalid_budget": 400, "sync_error": 400}
