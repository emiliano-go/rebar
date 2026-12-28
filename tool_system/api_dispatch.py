"""Part of rebar_api: DispatchRoutes, the POST dispatcher itself.

Split out of api_post so every module stays below the line budget; the route
branches live in PostRoutes and this class only decides which one runs.
"""
from api_core import *  # noqa: F401,F403  (shared names)


_UNHANDLED = object()


class DispatchRoutes:
    def _post(self):
        path = urllib.parse.urlparse(self.path).path
        org_route = self._org_route(path)
        out = self._dispatch_gate(path, org_route)
        if out is not _UNHANDLED:
            return out
        out = self._dispatch_cq(path)
        if out is not _UNHANDLED:
            return out
        out = self._dispatch_identity(path, org_route)
        if out is not _UNHANDLED:
            return out
        out = self._dispatch_connections(path)
        if out is not _UNHANDLED:
            return out
        out = self._dispatch_pipelines(path)
        if out is not _UNHANDLED:
            return out
        out = self._dispatch_proactive(path)
        if out is not _UNHANDLED:
            return out
        out = self._dispatch_tasks(path)
        if out is not _UNHANDLED:
            return out
        out = self._dispatch_memory(path)
        if out is not _UNHANDLED:
            return out
        return self._dispatch_turn(path)

    def _dispatch_gate(self, path, org_route):
        """Refuse a request before any route runs: 404, key, rate, policy."""
        me_route = path in ("/v1/rebar/me/profile", "/v1/rebar/me/profile/",
                            "/v1/rebar/me/onboarding",
                            "/v1/rebar/me/onboarding/")
        if not me_route and path in ("/v1/rebar/invites/accept",
                                     "/v1/rebar/invites/accept/"):
            me_route = True
        if org_route is None and not me_route and path not in (
                        "/v1/chat/completions", "/chat/completions",
                        "/v1/rebar/memory/import",
                        "/v1/rebar/memory/import/",
                        "/v1/rebar/learning/forget",
                        "/v1/rebar/learning/forget/",
                        "/v1/rebar/aliases", "/v1/rebar/aliases/",
                        "/v1/rebar/aliases/delete",
                        "/v1/rebar/aliases/delete/",
                        "/v1/rebar/verify", "/v1/rebar/verify/",
                        "/v1/rebar/ask", "/v1/rebar/ask/",
                        "/v1/rebar/rerank", "/v1/rebar/rerank/",
                        "/v1/rebar/route-tool", "/v1/rebar/route-tool/",
                        "/v1/rebar/vision", "/v1/rebar/vision/",
                        "/v1/rebar/ocr/train", "/v1/rebar/ocr/train/",
                        "/v1/rebar/reconcile", "/v1/rebar/reconcile/",
                        "/v1/rebar/enroll", "/v1/rebar/enroll/",
                        "/v1/rebar/auth/sessions/revoke",
                        "/v1/rebar/auth/sessions/revoke/",
                        "/v1/rebar/service-keys",
                        "/v1/rebar/service-keys/",
                        "/v1/rebar/service-keys/revoke",
                        "/v1/rebar/service-keys/revoke/",
                        "/v1/rebar/canvas/connect",
                        "/v1/rebar/canvas/connect/",
                        "/v1/rebar/canvas/disconnect",
                        "/v1/rebar/canvas/disconnect/",
                        "/v1/rebar/connections/discover",
                        "/v1/rebar/connections/discover/",
                        "/v1/rebar/connections/test",
                        "/v1/rebar/connections/test/",
                        "/v1/rebar/connections/save",
                        "/v1/rebar/connections/save/",
                        "/v1/rebar/connections/delete",
                        "/v1/rebar/connections/delete/",
                        "/v1/rebar/mcp/profile",
                        "/v1/rebar/mcp/profile/",
                        "/v1/rebar/settings/autoweb",
                        "/v1/rebar/settings/autoweb/",
                        "/v1/rebar/harness/caps",
                        "/v1/rebar/harness/caps/",
                        "/v1/rebar/harness/caps/reset",
                        "/v1/rebar/harness/caps/reset/",
                        "/v1/rebar/pipelines",
                        "/v1/rebar/pipelines/",
                        "/v1/rebar/pipelines/preview",
                        "/v1/rebar/pipelines/preview/",
                        "/v1/rebar/pipelines/update",
                        "/v1/rebar/pipelines/update/",
                        "/v1/rebar/pipelines/delete",
                        "/v1/rebar/pipelines/delete/",
                        "/v1/rebar/pipelines/duplicate",
                        "/v1/rebar/pipelines/duplicate/",
                        "/v1/rebar/pipelines/schedule",
                        "/v1/rebar/pipelines/schedule/",
                        "/v1/rebar/pipelines/run",
                        "/v1/rebar/pipelines/run/",
                        "/v1/rebar/pipelines/pause",
                        "/v1/rebar/pipelines/pause/",
                        "/v1/rebar/proactive/settings",
                        "/v1/rebar/proactive/settings/",
                        "/v1/rebar/proactive/approve",
                        "/v1/rebar/proactive/approve/",
                        "/v1/rebar/proactive/schedule",
                        "/v1/rebar/proactive/schedule/",
                        "/v1/rebar/proactive/tick",
                        "/v1/rebar/proactive/tick/",
                        "/v1/rebar/proactive/tasks",
                        "/v1/rebar/proactive/tasks/",
                        "/v1/rebar/proactive/tasks/delete",
                        "/v1/rebar/proactive/tasks/delete/",
                        "/v1/rebar/proactive/tasks/approve",
                        "/v1/rebar/proactive/tasks/approve/",
                         "/v1/rebar/proactive/tasks/run",
                         "/v1/rebar/proactive/tasks/run/",
                         "/v1/rebar/proactive/tasks/cancel",
                         "/v1/rebar/proactive/tasks/cancel/",
                         "/v1/rebar/proactive/feedback",
                         "/v1/rebar/proactive/feedback/",
                         "/v1/rebar/proactive/notifications/read",
                         "/v1/rebar/proactive/notifications/read/",
                         "/v1/rebar/proactive/notifications/ack",
                         "/v1/rebar/proactive/notifications/ack/"):
            if not self._discard_body():
                self.close_connection = True
            return self._json(404, {"error": {"message": "not found"}})
        if not self._authorized():
            METRICS.inc("rebar_rejected_total", {"why": "auth"})
            return self._unauthorized()
        if self._rate_limited():
            return
        need = ADMIN_ROUTES.get(path.rstrip("/"))
        if need:
            refused = self._admin_refusal(*need)
            if refused is not None:
                if not self._discard_body():
                    self.close_connection = True
                return refused
        # Configuring MCP servers (and so choosing the commands this install
        # runs) is an operator action, not something every dashboard visitor
        # may do. The proxy's identity assertion decides who the visitor is.
        if (path.startswith("/v1/rebar/connections/")
                or path in ("/v1/rebar/mcp/profile",
                            "/v1/rebar/mcp/profile/")) \
                and not self._require_admin():
            METRICS.inc("rebar_rejected_total", {"why": "admin"})
            if not self._discard_body():
                self.close_connection = True
            return
        return _UNHANDLED

    def _dispatch_cq(self, path):
        """Non-generative Rust Cactus CQ core routes."""
        if path in ("/v1/rebar/ask", "/v1/rebar/ask/"):
            return self._cq_ask_post()
        if path in ("/v1/rebar/rerank", "/v1/rebar/rerank/"):
            return self._cq_rerank_post()
        if path in ("/v1/rebar/route-tool", "/v1/rebar/route-tool/"):
            return self._cq_route_tool_post()
        if path in ("/v1/rebar/vision", "/v1/rebar/vision/"):
            return self._cq_vision_post()
        if path in ("/v1/rebar/ocr/train", "/v1/rebar/ocr/train/"):
            return self._cq_ocr_train_post()
        return _UNHANDLED

    def _dispatch_identity(self, path, org_route):
        """Organisation routes and the signed-in person's own routes."""
        # One join endpoint for a wizard that has a code but not an org id:
        # /orgs/join would otherwise be read as an organisation named "join".
        if path in ("/v1/rebar/orgs/join", "/v1/rebar/orgs/join/"):
            body = self._read_body()
            if body is None:
                return
            return self._enroll_post(dict(body, action="join"))
        if path in ("/v1/rebar/enroll", "/v1/rebar/enroll/"):
            body = self._read_body()
            if body is None:
                return
            if not isinstance(body, dict):
                return self._json(400, {"error": {
                    "message": "body must be an object"}})
            return self._enroll_post(body)
        if org_route is not None:
            body = self._read_body()
            if body is None:
                return
            return self._org_post(org_route[0], org_route[1], body)
        if path in ("/v1/rebar/auth/sessions/revoke",
                    "/v1/rebar/auth/sessions/revoke/"):
            return self._auth_sessions_revoke()
        if path in ("/v1/rebar/service-keys/revoke",
                    "/v1/rebar/service-keys/revoke/"):
            return self._service_keys_revoke()
        if path in ("/v1/rebar/service-keys", "/v1/rebar/service-keys/"):
            return self._service_keys_post()
        if path in ("/v1/rebar/invites/accept",
                    "/v1/rebar/invites/accept/"):
            body = self._read_body()
            if body is None:
                return
            refusal = self._join_policy_refusal(body.get("code"))
            if refusal is not None:
                return self._org_reply(refusal)
            c = ctl(self._auth_user())
            return self._org_reply(self._after_join(
                c, c.org_invite_accept(body.get("code"))))
        if path in ("/v1/rebar/me/profile", "/v1/rebar/me/profile/"):
            body = self._read_body()
            if body is None:
                return
            fields = {k: body.get(k) for k in
                      ("display_name", "email", "locale", "timezone",
                       "onboarded") if k in body}
            return self._org_reply(
                ctl(self._auth_user()).profile_set(**fields))
        if path in ("/v1/rebar/me/onboarding", "/v1/rebar/me/onboarding/"):
            body = self._read_body()
            if body is None:
                return
            return self._org_reply(ctl(self._auth_user()).onboarding_step(
                body.get("step"), body.get("value")))
        if path in ("/v1/rebar/verify", "/v1/rebar/verify/"):
            return self._verify_route()
        if path in ("/v1/rebar/reconcile", "/v1/rebar/reconcile/"):
            body = self._read_body()
            if body is None:
                return
            if not isinstance(body, dict):
                return self._json(400, {"error": {"message":
                    "body must be an object"}})
            tool = body.get("tool")
            goal = body.get("goal")
            if not isinstance(tool, str) or not isinstance(goal, list):
                return self._json(400, {"error": {"message":
                    "tool and goal are required"}})
            try:
                result = ctl(self._auth_user()).reconcile_goal(
                    tool, goal, confirm=bool(body.get("confirm")))
            except Exception as exc:
                return self._json(400, {"error": {"message": str(exc)}})
            return self._json(200, result)
        return _UNHANDLED

    def _dispatch_connections(self, path):
        """Canvas, dashboard connections and the MCP profile."""
        if path in ("/v1/rebar/canvas/connect",
                    "/v1/rebar/canvas/connect/"):
            body = self._read_body()
            if body is None:
                return
            try:
                result = canvas_integration.connect(
                    ctl(self._auth_user()).data, body.get("baseUrl"), body.get("token"))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, result)
        if path in ("/v1/rebar/canvas/disconnect",
                    "/v1/rebar/canvas/disconnect/"):
            return self._json(200, canvas_integration.disconnect(ctl(self._auth_user()).data))
        if path in ("/v1/rebar/connections/discover",
                    "/v1/rebar/connections/discover/"):
            body = self._read_body()
            if body is None:
                return
            try:
                result = dashboard_connections.discover(
                    ctl(self._auth_user()).data, body.get("serverConfig") or body.get("server"))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, result)
        if path in ("/v1/rebar/connections/test",
                    "/v1/rebar/connections/test/"):
            body = self._read_body()
            if body is None:
                return
            try:
                result = dashboard_connections.test(ctl(self._auth_user()).data, body)
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, result)
        if path in ("/v1/rebar/connections/save",
                    "/v1/rebar/connections/save/"):
            body = self._read_body()
            if body is None:
                return
            try:
                result = dashboard_connections.save(ctl(self._auth_user()).data, body)
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, result)
        if path in ("/v1/rebar/connections/delete",
                    "/v1/rebar/connections/delete/"):
            body = self._read_body()
            if body is None:
                return
            return self._json(200, dashboard_connections.delete(
                ctl(self._auth_user()).data, str(body.get("id") or "")))
        if path in ("/v1/rebar/mcp/profile", "/v1/rebar/mcp/profile/"):
            body = self._read_body()
            if body is None:
                return
            try:
                result = mcp_client.set_profile(
                    ctl(self._auth_user()), str(body.get("profile") or ""))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, result)
        return _UNHANDLED

    def _dispatch_pipelines(self, path):
        """Pipeline create/preview, update, delete, duplicate, schedule, run."""
        if path in ("/v1/rebar/pipelines", "/v1/rebar/pipelines/",
                    "/v1/rebar/pipelines/preview",
                    "/v1/rebar/pipelines/preview/"):
            pipeline_c, refusal = self._org_write_ctl()
            if refusal is not None:
                if not self._discard_body():
                    self.close_connection = True
                return self._org_reply(refusal)
            pipeline_c = pipeline_c or ctl(self._auth_user())
            body = self._read_body()
            if body is None:
                return
            preview = path.rstrip("/").endswith("preview")
            schedule = body.get("schedule")
            if isinstance(schedule, str):
                schedule = proactive_pipeline.parse_schedule(schedule)
                if schedule is None:
                    return self._json(400, {
                        "error": "cannot read schedule %r"
                                 % body.get("schedule")})
            try:
                out = proactive_pipeline.create_pipeline(
                    pipeline_c,
                    request=body.get("request"),
                    steps=body.get("steps"),
                    template=body.get("template"),
                    params=body.get("params"),
                    name=body.get("name"),
                    schedule=schedule,
                    save=not preview and body.get("save", True) is not False,
                    dry_run=preview or bool(body.get("dry_run")))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            if out.get("ok") and out.get("path"):
                out["proactive"] = _sync_pipeline_schedule(
                    pipeline_c, out.get("pipeline"))
            return self._json(200 if out.get("ok") else 400, out)
        if path in ("/v1/rebar/pipelines/update",
                    "/v1/rebar/pipelines/update/"):
            pipeline_c, refusal = self._org_write_ctl()
            if refusal is not None:
                if not self._discard_body():
                    self.close_connection = True
                return self._org_reply(refusal)
            pipeline_c = pipeline_c or ctl(self._auth_user())
            body = self._read_body()
            if body is None:
                return
            name = str(body.get("name") or "").strip()
            changes = body.get("changes") or body.get("pipeline")
            if not name or not isinstance(changes, dict):
                return self._json(400, {
                    "error": "name and changes (or pipeline) are required"})
            try:
                out = proactive_pipeline.update_pipeline(
                    pipeline_c, name, changes,
                    bump=body.get("bump", True) is not False)
            except FileNotFoundError:
                return self._json(404, {"error": "pipeline not found"})
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            out["proactive"] = _sync_pipeline_schedule(
                pipeline_c, out.get("pipeline"))
            return self._json(200, out)
        if path in ("/v1/rebar/pipelines/delete",
                    "/v1/rebar/pipelines/delete/"):
            pipeline_c, refusal = self._org_write_ctl()
            if refusal is not None:
                if not self._discard_body():
                    self.close_connection = True
                return self._org_reply(refusal)
            pipeline_c = pipeline_c or ctl(self._auth_user())
            body = self._read_body()
            if body is None:
                return
            name = str(body.get("name") or "").strip()
            if not name:
                return self._json(400, {"error": "name is required"})
            try:
                gone = proactive_pipeline.delete_pipeline(
                    pipeline_c, name,
                    hard=bool(body.get("hard")))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            if not gone:
                return self._json(404, {"error": "pipeline not found"})
            _sync_pipeline_schedule(pipeline_c, {"name": name})
            return self._json(200, {"deleted": name})
        if path in ("/v1/rebar/pipelines/duplicate",
                    "/v1/rebar/pipelines/duplicate/"):
            pipeline_c, refusal = self._org_write_ctl()
            if refusal is not None:
                if not self._discard_body():
                    self.close_connection = True
                return self._org_reply(refusal)
            pipeline_c = pipeline_c or ctl(self._auth_user())
            body = self._read_body()
            if body is None:
                return
            name = str(body.get("name") or "").strip()
            if not name:
                return self._json(400, {"error": "name is required"})
            try:
                out = proactive_pipeline.duplicate_pipeline(
                    pipeline_c, name, body.get("new_name"))
            except FileNotFoundError:
                return self._json(404, {"error": "pipeline not found"})
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            out["proactive"] = _sync_pipeline_schedule(
                pipeline_c, out.get("pipeline"))
            return self._json(200, out)
        if path in ("/v1/rebar/pipelines/schedule",
                    "/v1/rebar/pipelines/schedule/"):
            pipeline_c, refusal = self._org_write_ctl()
            if refusal is not None:
                if not self._discard_body():
                    self.close_connection = True
                return self._org_reply(refusal)
            pipeline_c = pipeline_c or ctl(self._auth_user())
            body = self._read_body()
            if body is None:
                return
            name = str(body.get("name") or "").strip()
            schedule = body.get("schedule")
            if isinstance(schedule, str):
                schedule = proactive_pipeline.parse_schedule(schedule)
            if not name:
                return self._json(400, {"error": "name is required"})
            try:
                out = proactive_pipeline.set_pipeline_schedule(
                    pipeline_c, name, schedule)
            except FileNotFoundError:
                return self._json(404, {"error": "pipeline not found"})
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            out["proactive"] = _sync_pipeline_schedule(
                pipeline_c, out.get("pipeline"))
            return self._json(200, out)
        if path in ("/v1/rebar/pipelines/run",
                    "/v1/rebar/pipelines/run/"):
            pipeline_c, refusal = self._org_write_ctl()
            if refusal is not None:
                if not self._discard_body():
                    self.close_connection = True
                return self._org_reply(refusal)
            pipeline_c = pipeline_c or ctl(self._auth_user())
            body = self._read_body()
            if body is None:
                return
            name = str(body.get("name") or "").strip()
            if not name:
                return self._json(400, {"error": "name is required"})
            try:
                pipe = proactive_pipeline.load_pipeline(pipeline_c, name)
            except FileNotFoundError:
                return self._json(404, {"error": "pipeline not found"})
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            results = body.get("results")
            if results is not None and not isinstance(results, dict):
                return self._json(400, {
                    "error": "results must be an object of step id to text"})
            approved = body.get("approved")
            if approved is not None and not isinstance(approved, (bool, list)):
                return self._json(400, {
                    "error": "approved must be a boolean or a list of step ids"})
            out = proactive_pipeline.run_pipeline(
                pipeline_c, pipe, results=results, approved=approved)
            return self._json(200, out)
        if path in ("/v1/rebar/pipelines/pause",
                    "/v1/rebar/pipelines/pause/"):
            pipeline_c, refusal = self._org_write_ctl()
            if refusal is not None:
                if not self._discard_body():
                    self.close_connection = True
                return self._org_reply(refusal)
            pipeline_c = pipeline_c or ctl(self._auth_user())
            body = self._read_body()
            if body is None:
                return
            name = str(body.get("name") or "").strip()
            if not name:
                return self._json(400, {"error": "name is required"})
            paused = body.get("paused", True) is not False
            try:
                out = proactive_pipeline.update_pipeline(
                    pipeline_c, name, {"paused": paused}, bump=False)
            except FileNotFoundError:
                return self._json(404, {"error": "pipeline not found"})
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            out["proactive"] = _sync_pipeline_schedule(
                pipeline_c, out.get("pipeline"), paused=paused)
            return self._json(200, {
                "paused": bool(out["pipeline"].get("paused")),
                "pipeline": out["pipeline"],
                "proactive": out["proactive"]})
        return _UNHANDLED

    def _dispatch_proactive(self, path):
        """Proactive settings, auto-web, harness caps, approval, schedule, tick."""
        if path in ("/v1/rebar/proactive/settings",
                    "/v1/rebar/proactive/settings/"):
            body = self._read_body()
            if body is None:
                return
            c = ctl(self._auth_user())
            settings = c._settings_load() or {}
            if "mode" in body:
                mode = str(body.get("mode") or "").strip().lower()
                if mode not in ("observe", "prepare", "act"):
                    return self._json(400, {"error": "mode must be observe, prepare or act"})
                settings["rebar_proactive_mode"] = mode
            if "record" in body:
                settings["rebar_record"] = bool(body.get("record"))
                if settings["rebar_record"]:
                    c.ensure_record_hook()
            if "quiet_hours" in body:
                try:
                    settings[proactive_mod.QUIET_HOURS_KEY] = \
                        proactive_mod.validate_quiet_hours(body.get("quiet_hours"))
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
            if "daily_budget" in body:
                try:
                    budget = proactive_mod.validate_daily_budget(
                        body.get("daily_budget"))
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                settings["rebar_proactive_daily_budget"] = budget
            c._settings_save(settings)
            return self._json(200, _proactive_payload(self._auth_user()))
        if path in ("/v1/rebar/settings/autoweb",
                    "/v1/rebar/settings/autoweb/"):
            body = self._read_body()
            if body is None:
                return
            if "on" in body:
                on = bool(body.get("on"))
            elif "auto_web" in body:
                on = bool(body.get("auto_web"))
            else:
                value = str(body.get("value") or "").strip().lower()
                if value in ("on", "true", "1", "yes"):
                    on = True
                elif value in ("off", "false", "0", "no"):
                    on = False
                else:
                    return self._json(400, {"error": "on must be true or false"})
            c = ctl(self._auth_user())
            c._auto_web = on
            settings = c._settings_load() or {}
            settings["auto_web"] = on
            c._settings_save(settings)
            return self._json(200, {"auto_web": on})
        if path in ("/v1/rebar/harness/caps", "/v1/rebar/harness/caps/"):
            body = self._read_body()
            if body is None:
                return
            values = body.get("caps") if isinstance(body.get("caps"), dict) else body
            ok, out = harness_status.apply(values, ctl(self._auth_user()).data)
            return self._json(200 if ok else 400, out)
        if path in ("/v1/rebar/harness/caps/reset",
                    "/v1/rebar/harness/caps/reset/"):
            body = self._read_body()
            if body is None:
                return
            names = body.get("names")
            if names is not None and not isinstance(names, list):
                return self._json(400, {"error": "names must be a list"})
            ok, out = harness_status.reset(names, ctl(self._auth_user()).data)
            return self._json(200 if ok else 400, out)
        if path in ("/v1/rebar/proactive/approve",
                    "/v1/rebar/proactive/approve/"):
            body = self._read_body()
            if body is None:
                return
            pattern_id = str(body.get("id") or "").strip()
            if not pattern_id:
                return self._json(400, {"error": "id is required"})
            card = proactive_mod.approve(ctl(self._auth_user()), pattern_id)
            out = _proactive_payload(self._auth_user())
            out["card"] = card
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/schedule",
                    "/v1/rebar/proactive/schedule/"):
            body = self._read_body()
            if body is None:
                return
            pattern_id = str(body.get("id") or "").strip()
            schedule = body.get("schedule")
            if not pattern_id or not isinstance(schedule, dict):
                return self._json(400, {"error": "id and schedule object are required"})
            pipe = proactive_mod.schedule_pipeline(ctl(self._auth_user()), pattern_id, schedule)
            if pipe is None:
                return self._json(400, {"error": "unknown pattern or invalid schedule"})
            out = _proactive_payload(self._auth_user())
            out["pipeline"] = pipe
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/tick",
                    "/v1/rebar/proactive/tick/"):
            api_errors.take_ledger_failure()   # drop a stale mark
            result = proactive_mod.tick(ctl(self._auth_user()))
            ledger_exc = api_errors.take_ledger_failure()
            if ledger_exc is not None:
                status, payload = api_errors.http_error(ledger_exc, self._rid)
                payload["tick"] = result
                return self._json(status, payload)
            out = _proactive_payload(self._auth_user())
            out["tick"] = result
            return self._json(200, out)
        return _UNHANDLED

    def _dispatch_tasks(self, path):
        """Proactive tasks, feedback and notification read/ack."""
        if path in ("/v1/rebar/proactive/tasks",
                    "/v1/rebar/proactive/tasks/"):
            body = self._read_body()
            if body is None:
                return
            try:
                task = proactive_mod.save_task(ctl(self._auth_user()), body)
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            out = _proactive_payload(self._auth_user())
            out["task"] = proactive_mod.task_view(
                ctl(self._auth_user()), task)
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/tasks/delete",
                    "/v1/rebar/proactive/tasks/delete/"):
            body = self._read_body()
            if body is None:
                return
            task_id = str(body.get("id") or "").strip()
            if not task_id:
                return self._json(400, {"error": "id is required"})
            proactive_mod.delete_task(ctl(self._auth_user()), task_id)
            return self._json(200, _proactive_payload(self._auth_user()))
        if path in ("/v1/rebar/proactive/tasks/approve",
                    "/v1/rebar/proactive/tasks/approve/"):
            body = self._read_body()
            if body is None:
                return
            task_id = str(body.get("id") or "").strip()
            if not task_id:
                return self._json(400, {"error": "id is required"})
            task = proactive_mod.approve_task(
                ctl(self._auth_user()), task_id, bool(body.get("approved", True)))
            if task is None:
                return self._json(404, {"error": "task not found"})
            out = _proactive_payload(self._auth_user())
            out["task"] = proactive_mod.task_view(
                ctl(self._auth_user()), task)
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/tasks/run",
                    "/v1/rebar/proactive/tasks/run/"):
            body = self._read_body()
            if body is None:
                return
            task_id = str(body.get("id") or "").strip()
            if not task_id:
                return self._json(400, {"error": "id is required"})
            result = proactive_mod.run_task_now(ctl(self._auth_user()), task_id)
            if result is None:
                return self._json(404, {"error": "task not found"})
            out = _proactive_payload(self._auth_user())
            out["run"] = result
            out["task"] = next(
                (t for t in out.get("tasks") or []
                 if t.get("id") == task_id), None)
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/tasks/cancel",
                    "/v1/rebar/proactive/tasks/cancel/"):
            body = self._read_body()
            if body is None:
                return
            task_id = str(body.get("id") or "").strip()
            if not task_id:
                return self._json(400, {"error": "id is required"})
            if body.get("enabled") is not None:
                task = proactive_mod.set_task_enabled(
                    ctl(self._auth_user()), task_id,
                    bool(body.get("enabled")))
            else:
                task = proactive_mod.cancel_task(
                    ctl(self._auth_user()), task_id)
            if task is None:
                return self._json(404, {"error": "task not found"})
            out = _proactive_payload(self._auth_user())
            out["task"] = task
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/feedback",
                    "/v1/rebar/proactive/feedback/"):
            body = self._read_body()
            if body is None:
                return
            try:
                entry = proactive_mod.record_feedback(
                    ctl(self._auth_user()), body.get("item_id"), body.get("signal"),
                    category=body.get("category"), until=body.get("until"))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            out = _proactive_payload(self._auth_user())
            out["feedbackEntry"] = entry
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/notifications/read",
                    "/v1/rebar/proactive/notifications/read/"):
            body = self._read_body()
            if body is None:
                return
            ids = body.get("ids") if isinstance(body.get("ids"), list) else None
            proactive_mod.mark_notifications_read(ctl(self._auth_user()), ids)
            return self._json(200, _proactive_payload(self._auth_user()))
        if path in ("/v1/rebar/proactive/notifications/ack",
                    "/v1/rebar/proactive/notifications/ack/"):
            body = self._read_body()
            if body is None:
                return
            ids = body.get("ids") if isinstance(body.get("ids"), list) else None
            if body.get("id"):
                ids = [str(body.get("id"))]
            proactive_mod.acknowledge_notifications(
                ctl(self._auth_user()), ids,
                dismiss=bool(body.get("dismiss")))
            return self._json(200, _proactive_payload(self._auth_user()))
        return _UNHANDLED

    def _dispatch_memory(self, path):
        """Memory import, learning forget and alias routes."""
        if path in ("/v1/rebar/memory/import", "/v1/rebar/memory/import/"):
            return self._import_route()
        if path in ("/v1/rebar/learning/forget",
                    "/v1/rebar/learning/forget/"):
            return self._forget_learning_route()
        if path in ("/v1/rebar/aliases", "/v1/rebar/aliases/"):
            return self._aliases_route(create=True)
        if path in ("/v1/rebar/aliases/delete",
                    "/v1/rebar/aliases/delete/"):
            return self._aliases_route(create=False)
        return _UNHANDLED

    def _dispatch_turn(self, path):
        """Read the chat body, scope it, and run the repository or web turn."""
        req = self._read_body()
        if req is None:
            return
        if path in ("/v1/chat/completions", "/chat/completions"):
            # The organisation scope of this turn is explicit (body `org` or
            # X-Rebar-Org) and is a request, not a grant. It is remembered
            # here and checked after the idempotency replay below, so a
            # retried turn is neither charged twice nor able to replay
            # another organisation's answer.
            body_org = str(req.pop("org", "") or "").strip()
            header_org = str(self.headers.get("X-Rebar-Org") or "").strip()
            if body_org and header_org and body_org != header_org:
                # Two scopes in one request: choosing one silently would run
                # the turn somewhere the caller did not mean.
                return self._json(400, {"error": {"message":
                    "org in the body and X-Rebar-Org name different "
                    "organisations"}})
            org = body_org or header_org
            if org:
                self._requested_org = org
            body_space = str(req.pop("space", "") or "").strip()
            header_space = str(self.headers.get("X-Rebar-Space") or "").strip()
            if body_space and header_space and body_space != header_space:
                return self._json(400, {"error": {"message":
                    "space in the body and X-Rebar-Space name different "
                    "spaces"}})
            self._requested_space = body_space or header_space or None
            shape = _chat_shape_error(req)
            if shape:
                return self._json(400, {"error": {"message": shape}})
        # A JSON string "false" is not false: stream is a boolean field, and
        # treating any truthy value as a stream answered SSE to a client that
        # asked for one JSON body.
        stream = req.get("stream") is True
        # A retried mutating call must not write twice: with a key the caller
        # gets the first answer back verbatim, and no second turn runs.
        self._idem = (self.headers.get("Idempotency-Key") or "").strip()[:120]
        if self._idem:
            # the key names one client's retry, so it is scoped to who sent
            # it: two users reusing "retry-1" must not replay each other
            self._idem = "%s\x00%s\x00%s" % (
                self._auth_user(), self._requested_org or "", self._idem)
        if self._idem and not stream:
            hit = IDEM.get(self._idem)
            if hit is not None:
                status, ctype, body = hit
                METRICS.inc("rebar_idempotent_total")
                return self._raw(status, body, ctype)
        # shape check above guarantees None or a string; a null means the
        # client did not choose, so the served model is named, not echoed null
        model = req.get("model") or MODEL_ID
        if self._requested_org:
            refused = self._org_turn_begin(self._requested_org)
            if refused is not None:
                return refused
        # live trace streaming: the SSE channel opens before the pipeline
        # runs, and every decision event leaves as a reasoning delta the
        # moment it happens - the harness shows the running decision
        # instead of a bare "thinking" placeholder. The accumulated
        # deltas are byte-identical to the non-stream reasoning payload.
        sse = None
        live_n = [0]
        live_parts = []

        def emit_reasoning(part):
            live_parts.append(part)
            if sse is not None:
                sse({"id": cid_holder[0], "object": "chat.completion.chunk",
                     "created": created_holder[0], "model": model,
                     "choices": [{"index": 0,
                                  "delta": {"reasoning_content": part},
                                  "finish_reason": None}]})

        def emit_event(ev):
            live_n[0] += 1
            emit_reasoning(format_event_line(live_n[0], ev) + "\n")

        def emit_token(part):
            # The Rust loop's draft, as it is produced. It is a separate
            # delta field on purpose: the canonical answer is still the
            # rendered result, and a client that only reads `content`
            # sees exactly what it saw before.
            if sse is not None and part:
                sse({"id": cid_holder[0], "object": "chat.completion.chunk",
                     "created": created_holder[0], "model": model,
                     "choices": [{"index": 0,
                                  "delta": {"rebar_decoder": part},
                                  "finish_reason": None}]})

        # Millisecond time alone collides when two turns start together, and
        # a client that keys its state by id would then merge two answers.
        cid_holder = ["chatcmpl-rebar-%d-%04x" % (
            int(time.time() * 1000), random.getrandbits(16))]
        created_holder = [int(time.time())]
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Request-Id", getattr(self, "_rid", ""))
            for name, value in self._cors_headers().items():
                self.send_header(name, value)
            self.end_headers()
            self._sse = True

            def _chunk(obj):
                # `[DONE]` is the one frame that is not JSON: it is the
                # sentinel, written literally as OpenAI clients expect.
                if obj == "[DONE]":
                    data = b"data: [DONE]\n\n"
                else:
                    data = b"data: " + json.dumps(obj).encode() + b"\n\n"
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                self.wfile.flush()

            sse = _chunk
            sse({"id": cid_holder[0], "object": "chat.completion.chunk",
                 "created": created_holder[0], "model": model,
                 "choices": [{"index": 0,
                              "delta": {"role": "assistant"},
                              "finish_reason": None}]})
        # the served class handle has no `files` or `hooks` keyword, so a turn
        # that needs the repo pipeline (file intake, MCP shortlist, compaction
        # checkpoints, respawns) keeps the repo path; everything else takes the
        # class path, which is the only one that carries `session_id`.
        # Memory over the graph (REBAR_GRAPH_MEMORY=1, off by default). It owns
        # only a plain user message without images; everything else is unchanged.
        import api_graph_memory
        from api_text import extract_user_images
        from organ.graph.trace import TraceLog
        # Route trace (REBAR_GRAPH_TRACE_DIR, off by default): one turn per chat request.
        gtrace = TraceLog.from_env().turn(cid_holder[0], path=path, model=model, stream=stream)
        messages = req.get("messages") or [{}]
        plain_user = messages[-1].get("role") == "user" and not extract_user_images(messages)
        import api_pending
        chat_session = self._engine_session_id(
            session_id_of(messages) or _sc.session_id_for(self.headers, messages))
        if messages[-1].get("role") == "user":  # any new message, pictures included
            api_pending.new_turn(self._auth_user(), extract_user_text(messages) if plain_user else "")
        import api_input_shadow
        if api_input_shadow.enabled() and plain_user:
            api_input_shadow.later(extract_user_text(messages), lambda: TraceLog.from_env().turn(
                cid_holder[0] + ":shadow", path=path, model=model, stream=False))
        import api_big_loop
        if api_big_loop.enabled():  # every turn: the organs and this pipeline as moves of one loop
            def engine(part_messages, ctl):
                return self._engine_move({**req, "messages": part_messages}, ctl, model, emit_reasoning,
                                         emit_event, cid_holder, created_holder, live_parts)
            chat = self._loop_session(req)
            reply = api_big_loop.handle(req, self._turn_ctl(), self._auth_user(), gtrace, engine, chat=chat)
            asked = extract_user_text(messages)
            pipeline = (reply["send"] or {}).get("finish")
            self._record_loop_turn(req, chat, reply["content"], pipeline[1] if pipeline else None)
            gtrace.close(reply["move"], reply["content"])
            sent = reply["send"]
            if sent is not None and "finish" in sent:  # the pipeline's own reply, with its events
                return self._finish_turn(req, stream, model, sse, live_parts, emit_reasoning,
                                         cid_holder[0], created_holder[0], *sent["finish"],
                                         events=sent["events"])
            api_pending.answered_elsewhere(self._turn_ctl(), asked, chat_session)
            _say("in", asked)
            return self._mcp_reply(
                cid_holder[0], created_holder[0], model,
                sent["reply"] if sent is not None else
                {"content": reply["content"], "tool_calls": reply["tool_calls"], "trace": reply["trace"]},
                sse, stream, len(asked.encode("utf-8", "replace")))
        import api_input_act
        if api_input_act.enabled() and plain_user:  # a yes to what the input head asked
            reply = api_input_act.handle(messages, self._turn_ctl(), self._auth_user(),
                                         str(extract_user_text(messages[:2]))[:80], gtrace, answer_only=True)
            if reply is not None:
                asked = extract_user_text(messages)
                gtrace.close("input_head", reply["text"])
                api_pending.answered_elsewhere(self._turn_ctl(), asked, chat_session)
                _say("in", asked)
                return self._mcp_reply(
                    cid_holder[0], created_holder[0], model,
                    {"content": reply["text"], "tool_calls": None,
                     "trace": "Input head: %s" % reply["status"]},
                    sse, stream, len(asked.encode("utf-8", "replace")))
        import api_graph_reason
        if api_graph_reason.enabled() and plain_user:  # steps that build on each other come first
            asked = extract_user_text(messages)
            chain = api_graph_reason.handle(asked, self._turn_ctl(), self._auth_user(), gtrace,
                                            linked_only=True)
            if chain is not None:
                gtrace.close("plan", chain["text"])
                api_pending.answered_elsewhere(self._turn_ctl(), asked, chat_session)
                _say("in", asked)
                return self._mcp_reply(
                    cid_holder[0], created_holder[0], model,
                    {"content": chain["text"], "tool_calls": None,
                     "trace": "Plan: %s" % chain["status"]},
                    sse, stream, len(asked.encode("utf-8", "replace")))
        import api_graph_business
        if api_graph_business.enabled() and plain_user:
            asked = extract_user_text(messages)
            reply = api_graph_business.handle(
                asked, self._auth_user(), self._turn_ctl(),
                next((str(m.get("content")) for m in reversed(messages[:-1])
                      if m.get("role") == "assistant"), None))
            if reply is not None:
                gtrace.decision("business", "records", reply["status"],
                                candidates=["done", "pending_confirm"], reason="business request")
                gtrace.close("business", reply["text"])
                api_pending.answered_elsewhere(self._turn_ctl(), asked, chat_session)
                _say("in", asked)
                return self._mcp_reply(
                    cid_holder[0], created_holder[0], model,
                    {"content": reply["text"], "tool_calls": None,
                     "trace": "Business: %s" % reply["status"]},
                    sse, stream, len(asked.encode("utf-8", "replace")))
        # A request that brings tools goes to the planner first: the math, memory, schedule
        # and input-head organs take a plain message only when the planner has no call for it.
        import api_graph_planner
        planned_first = api_graph_planner.enabled() and bool(req.get("tools")) and plain_user
        if planned_first:
            planned = api_graph_planner.handle(req, gtrace)
            if planned is not None:
                gtrace.close("planner", planned["content"])
                return self._mcp_reply(
                    cid_holder[0], created_holder[0], model,
                    {"content": planned["content"], "tool_calls": planned["tool_calls"],
                     "trace": "Planner: %s" % planned["status"]},
                    sse, stream, len(str(messages[-1].get("content")).encode("utf-8", "replace")))
            gtrace.decision("api_dispatch", "planner_first", "pass", candidates=["call", "pass"],
                            reason="planner had no call for a request with tools")
        import api_graph_math
        if plain_user:
            asked = extract_user_text(messages)
            reply = api_graph_math.handle(asked, self._auth_user()) \
                if api_graph_math.enabled() else None
            if reply is not None:
                gtrace.decision("math_organ", "solve", reply["status"],
                                candidates=["done", "missing"],
                                reason=f"{len(reply['steps'])} calculator calls")
            if reply is None or reply["status"] != "done":
                # the math organ could not finish: the input head may read it another way
                other = api_graph_reason.handle(asked, self._turn_ctl(), self._auth_user(), gtrace)
                reply = other or reply
            if reply is not None:
                gtrace.close("math", reply["text"])
                api_pending.answered_elsewhere(self._turn_ctl(), asked, chat_session)
                _say("in", asked)
                return self._mcp_reply(
                    cid_holder[0], created_holder[0], model,
                    {"content": reply["text"], "tool_calls": None,
                     "trace": "Math: %s" % reply["status"]},
                    sse, stream, len(asked.encode("utf-8", "replace")))
        import api_graph_assistant
        if api_graph_assistant.enabled() and plain_user:
            reply = api_graph_assistant.handle(messages, trace=gtrace)
            if reply is not None:
                gtrace.close("assistant", reply["text"])
                asked = extract_user_text(messages)
                api_pending.answered_elsewhere(self._turn_ctl(), asked, chat_session)
                _say("in", asked)
                return self._mcp_reply(
                    cid_holder[0], created_holder[0], model,
                    {"content": reply["text"], "tool_calls": None,
                     "trace": "Assistant: %s" % reply["status"]},
                    sse, stream, len(asked.encode("utf-8", "replace")))
        if not api_graph_memory.enabled():
            gtrace.decision("api_dispatch", "memory_gate", "pass", candidates=["answer", "pass"],
                            reason="REBAR_GRAPH_MEMORY is off")
        elif not plain_user:
            gtrace.decision("api_dispatch", "memory_gate", "pass", candidates=["answer", "pass"],
                            reason="not a plain user message (images or last role is not user)")
        if api_graph_memory.enabled() and plain_user:
            asked = extract_user_text(messages)
            try:
                reply = api_graph_memory.handle(asked, self._turn_ctl().data,
                                                self._auth_user(), trace=gtrace)
            except Exception:
                gtrace.close("error")
                raise
            if reply is not None:
                gtrace.decision("api_dispatch", "memory_gate", "answer",
                                candidates=["answer", "pass"], reason="memory turn answered")
                gtrace.close("memory", reply["text"])
                api_pending.answered_elsewhere(self._turn_ctl(), asked, chat_session)
                _say("in", asked)
                return self._mcp_reply(
                    cid_holder[0], created_holder[0], model,
                    {"content": reply["text"], "tool_calls": None,
                     "trace": "Memory (graph): %s" % reply["status"]},
                    sse, stream, len(asked.encode("utf-8", "replace")))
            gtrace.decision("api_dispatch", "memory_gate", "pass",
                            candidates=["answer", "pass"], reason="memory turn declined")
        # Meetings, reminders and schedule questions over the graph (REBAR_GRAPH_SCHEDULE=1,
        # off by default). Like memory, it owns only a plain user message without images.
        import api_graph_schedule
        if not api_graph_schedule.enabled():
            gtrace.decision("api_dispatch", "schedule_gate", "pass",
                            candidates=["answer", "pass"],
                            reason="REBAR_GRAPH_SCHEDULE is off")
        elif not plain_user:
            gtrace.decision("api_dispatch", "schedule_gate", "pass",
                            candidates=["answer", "pass"],
                            reason="not a plain user message (images or last role is not user)")
        if api_graph_schedule.enabled() and plain_user:
            asked = extract_user_text(messages)
            try:
                reply = api_graph_schedule.handle(asked, self._turn_ctl(), self._auth_user(),
                                                  api_graph_schedule.offers_question(req),
                                                  trace=gtrace)
            except Exception:
                gtrace.close("error")
                raise
            if reply is not None:
                gtrace.decision("api_dispatch", "schedule_gate", "answer",
                                candidates=["answer", "pass"], reason="schedule turn answered")
                gtrace.close("schedule", reply["content"])
                api_pending.answered_elsewhere(self._turn_ctl(), asked, chat_session)
                _say("in", asked)
                return self._mcp_reply(
                    cid_holder[0], created_holder[0], model,
                    {"content": reply["content"], "tool_calls": reply["tool_calls"],
                     "trace": "Schedule (graph): %s" % reply["status"]},
                    sse, stream, len(asked.encode("utf-8", "replace")))
            gtrace.decision("api_dispatch", "schedule_gate", "pass",
                            candidates=["answer", "pass"], reason="schedule turn declined")
        from organ.graph.memory_turn import record_like as _record_like
        if plain_user and (api_input_act.enabled() or _record_like(extract_user_text(messages))):
            # record requests the parts above left; memory yields expenses and bookings to here
            reply = api_input_act.handle(messages, self._turn_ctl(), self._auth_user(),
                                         str(extract_user_text(messages[:2]))[:80], gtrace)
            if reply is not None:
                asked = extract_user_text(messages)
                gtrace.close("input_head", reply["text"])
                api_pending.answered_elsewhere(self._turn_ctl(), asked, chat_session)
                _say("in", asked)
                return self._mcp_reply(
                    cid_holder[0], created_holder[0], model,
                    {"content": reply["text"], "tool_calls": None,
                     "trace": "Input head: %s" % reply["status"]},
                    sse, stream, len(asked.encode("utf-8", "replace")))
        planned_first = api_graph_planner.enabled() and bool(req.get("tools")) and plain_user
        if api_graph_planner.enabled() and not planned_first:
            planned = api_graph_planner.handle(req, gtrace)
            if planned is not None:
                gtrace.close("planner", planned["content"])
                return self._mcp_reply(
                    cid_holder[0], created_holder[0], model,
                    {"content": planned["content"], "tool_calls": planned["tool_calls"],
                     "trace": "Planner: %s" % planned["status"]},
                    sse, stream, len(str(messages[-1].get("content")).encode("utf-8", "replace")))
        _repo_path = bool(req.get("tools")) or bool(FILE_HANDLE_RE.search(
            extract_user_text(req.get("messages")) or "")) or bool(
            COMPACTION_MARK in (extract_user_text(req.get("messages")) or ""))
        _request_needs_repo = _repo_path
        if not _repo_path:
            # A configured MCP host is server-side state: the harness may send
            # no tools at all and the shortlist still has work to do, so the
            # dispatch cannot decide from the request alone.
            try:
                _repo_path = mcp_can_own_turn(self._turn_ctl())
            except Exception:
                _repo_path = False
        if _repo_path:
            gtrace.decision("api_dispatch", "engine", "repo_pipeline",
                            candidates=["graph", "repo_pipeline", "class_path"],
                            reason=("request has tools, a file handle or a compaction mark"
                                    if _request_needs_repo else
                                    "configured MCP host owns the turn"))
            gtrace.close("fallthrough_repo")
            res = self._run_turn(req, stream, model, sse, emit_reasoning,
                                 emit_event, cid_holder, created_holder,
                                 on_token=emit_token if stream else None)
            if res["early"] is not None:
                return res["early"]
            return self._finish_turn(req, stream, model, sse, live_parts,
                                     emit_reasoning, cid_holder[0],
                                     created_holder[0], res["out"],
                                     res["r"], res["text"], res["ptok"],
                                     res["t0"], events=res.get("events"))
        gtrace.decision("api_dispatch", "engine", "class_path",
                        candidates=["graph", "repo_pipeline", "class_path"],
                        reason="plain chat: no graph gate took the turn")
        gtrace.close("fallthrough_class")
        return self._web_run_turn(req, stream, model, sse, emit_reasoning,
                                  emit_event, cid_holder, created_holder,
                                  self._finish_turn, live_parts,
                                  on_token=emit_token if stream else None)
