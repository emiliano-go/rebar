"""Part of rebar_api: OrgRoutes."""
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
                # bearer without guessing from REBAR_* configuration.
                "auth": {"method": principal.get("method"),
                         "session_method": principal.get("session_method"),
                         "session": bool(principal.get("session_id"))}}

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
                   "invite_invalid": 404, "invite_expired": 410,
                   "invite_revoked": 410, "invite_used": 410,
                   "owner_must_transfer": 409, "org_exists": 409,
                   "store_corrupt": 500, "budget_exceeded": 429,
                   "invalid_budget": 400, "sync_error": 400}
