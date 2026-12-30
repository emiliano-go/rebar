"""Rebar as an embeddable model API, in process, versioned.

This is the stable facade for code that wants Rebar's behaviour without the
MCP server or the HTTP API: a harness, a notebook, another product. It is
deliberately thin - every method names an engine operation that already
exists - and deliberately versioned, because an embedding surface that
changes shape with the engine is not an API, it is an import.

    from model_api import ModelAPI
    with ModelAPI(user="default") as model:
        print(model.health()["windows"]["document"]["window"])
        model.ingest("docs/")
        answer = model.ask("what does the contract say about renewal?")
        print(answer.get("answer") or answer.get("detail"))

The interface, grouped as the owner asked (``API_VERSION`` is the version):

    turns        ask, turn, ingest
    records      records
    memory       memory
    retrieval    retrieve
    context      document_context
    windows      window, set_window, set_document_window
    profile      profile, set_profile
    caps         caps, set_caps, reset_caps
    health       health, metrics

Compatibility contract for 1.x: method names and the keys documented in
their docstrings stay; new keys and methods may be added; a method is only
removed in a new major version, after one minor version that returns it with
a deprecation note. The engine's raw result dict is returned untouched under
"raw" where a wrapper would otherwise have to guess, so a caller can always
reach a field this facade has not learned yet.

In-process means in this interpreter: :mod:`tool_system.engine_inproc` opens
the engine directly (the same class rebar-mcp's own tests use) instead of the
MCP proxy. It finds the rebar-mcp checkout through REBAR_MCP_HOME, the
installed package, or the sibling directory. ``in_process=False`` is the
escape hatch for a deployment that only has the proxy installed.
"""
from core_py.loud import fell_back as _fell_back
import os
import time

from core_py import harness_caps

API_VERSION = "1.0"
API_STABILITY = "stable"


def _engine_class(in_process):
    if in_process:
        from engine_inproc import ToolCtl
        return ToolCtl
    from rebartools.tool_ctl import ToolCtl
    return ToolCtl


class ModelAPI:
    """One Rebar model instance, in process, with a stable method set."""

    api_version = API_VERSION

    def __init__(self, user="default", data=None, registry=None, policy=None,
                 hooks=(), settings_file=None, in_process=True,
                 hooks_raise=True):
        ToolCtl = _engine_class(in_process)
        try:
            import harness_status
            harness_status.apply_process_defaults()
        except Exception:
            _fell_back()
            pass  # a missing deployment surface must not break embedding
        self.in_process = bool(in_process)
        self._started = time.time()
        self.user = user
        self.settings_file = settings_file
        self._init_args = {"data": data, "registry": registry,
                           "policy": policy, "hooks": hooks,
                           "hooks_raise": hooks_raise}
        self._org_models = {}
        self._ctl = ToolCtl(user=user, data=data, registry=registry,
                            policy=policy, hooks=hooks,
                            hooks_raise=hooks_raise)

    # -- lifecycle -------------------------------------------------------
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        """Release the engine's archive and cache handles, if it holds any."""
        closer = getattr(self._ctl, "close", None)
        if callable(closer):
            closer()
        for model in list(getattr(self, "_org_models", {}).values()):
            if model is self:
                continue
            org_closer = getattr(model._ctl, "close", None)
            if callable(org_closer):
                org_closer()
        self._org_models = {}

    @property
    def controller(self):
        """The underlying engine. Not part of the stable API."""
        return self._ctl

    @property
    def data(self):
        return getattr(self._ctl, "data", None)

    def _root(self):
        """What the caps module reads settings from (workspace or file)."""
        return self.settings_file or self.data

    # -- turns -----------------------------------------------------------
    def ask(self, text, session_id=None, files=None, org=None):
        """One turn from text. Returns the engine's result dict.

        Stable keys a caller may rely on: ``status`` ("done" or "abstain"),
        ``answer``/``detail`` (the text), ``tool`` and ``action`` when a tool
        ran, ``trace`` when the decision trace is attached. ``org`` runs the
        turn in that organisation's shared workspace after a membership
        check; without it the turn is in this model's own workspace.
        """
        if org:
            return self.for_org(org).ask(text, session_id=session_id,
                                         files=files)
        if files:
            raise ValueError("ask() takes no files: ingest(path) reads them first")
        import uuid

        import api_big_loop
        from organ.graph.trace import TraceLog
        reply = api_big_loop.turn(
            {"messages": [{"role": "user", "content": str(text)}]}, self._ctl, self.user,
            TraceLog.from_env().turn("api-" + uuid.uuid4().hex, path="model_api", model="rebar", stream=False),
            chat=session_id or "")
        raw = reply.get("result") if isinstance(reply.get("result"), dict) else {}
        return {**raw, "status": raw.get("status") or reply.get("status"),
                "answer": reply["content"], "trace": reply.get("trace")}

    def turn(self, messages, session_id=None, org=None):
        """One turn from an OpenAI-style message list (or a plain string).

        Only the last human message is Rebar's input, exactly as the HTTP
        surface reads it: the engine is stateless per turn and session memory
        is what carries a referent forward. A trailing ``[rebar-session:id]``
        mark on the message selects the session when ``session_id`` is unset.
        """
        if org:
            return self.for_org(org).turn(messages, session_id=session_id)
        if isinstance(messages, str):
            return self.ask(messages, session_id=session_id)
        from api_text import extract_user_text, _strip_session_mark
        text = extract_user_text(messages or [])
        if session_id is None:
            for message in reversed(messages or []):
                if isinstance(message, dict) and message.get("role") == "user":
                    content = message.get("content")
                    if isinstance(content, list):
                        content = " ".join(
                            part.get("text", "") for part in content
                            if isinstance(part, dict))
                    _, found = _strip_session_mark(str(content or ""))
                    session_id = found
                    break
        return self.ask(text, session_id=session_id)

    def ingest(self, path, everything=False):
        """Read a file or folder into the document archive for this instance."""
        return self._ctl._docs_ingest(path, everything)

    # -- records / memory / retrieval / context --------------------------
    def records(self, limit=60):
        """Every record tool's fields and recent rows, read-only."""
        tools, total = {}, 0
        for name, tool in sorted((getattr(self._ctl, "tools", None) or {}).items()):
            try:
                rows = self._ctl._read(name) or []
            except Exception:
                _fell_back()
                rows = []
            tools[name] = {"fields": list((tool.get("fields") or {}).keys()),
                           "actions": tool.get("actions") or [],
                           "count": len(rows),
                           "records": rows[-int(limit):]}
            total += len(rows)
        return {"user": getattr(self._ctl, "user", "default"),
                "total": total, "tools": tools}

    def memory(self, limit=60, history=False, full=False):
        """What this instance remembers, across the four memory systems."""
        from api_views import _memory_payload
        return _memory_payload(limit=limit, history=history, full=full,
                               user=getattr(self._ctl, "user", None),
                               controller=self._ctl)

    def retrieve(self, query, k=None):
        """Ranked document spans for a query, inside the document window.

        Returns the admitted spans plus the ``document_context`` report the
        consumer wrote: budget, used, found, dropped. Retrieval runs only over
        an archive ingested in this instance; with none loaded the reason is
        named rather than an empty list pretending there was nothing to find.
        """
        docs = getattr(self._ctl, "docs", None)
        if not isinstance(docs, dict) or not docs.get("ctx"):
            return {"query": query, "spans": [],
                    "reason": "no_document_archive_loaded",
                    "hint": "call ingest(path) first"}
        consumer_text = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.consumer', 'consumer_text')
        k = int(k) if k is not None else harness_caps.get(
            "retrieval_k", self._root())
        spans = consumer_text.ranked_spans(query, docs.get("L"), docs["ctx"],
                                           k=k)
        return {"query": query,
                "spans": [{"file": fname, "text": text}
                          for text, fname in spans],
                "document_context": docs["ctx"].get("document_context")}

    def document_context(self, query=None, budget=None):
        """The document context window, its budgets, and a live retrieval.

        This is the harness budget, not the attention window: it says how much
        evidence a turn may carry and how it relates to the retrieval package.
        """
        root = self._root()
        out = {
            "windows": harness_caps.windows(root),
            "budget": (int(budget) if budget is not None
                       else harness_caps.document_window(root)),
            "retrieval_k": harness_caps.get("retrieval_k", root),
            "cache": harness_caps.cache_budgets(root),
        }
        if query:
            out["retrieval"] = self.retrieve(query)
        return out

    # -- windows / profile ----------------------------------------------
    def window(self):
        """Both windows, attention and document, with their sources."""
        return harness_caps.windows(self._root())

    def set_window(self, value):
        """Persist the attention window (applies when the model is next built)."""
        from core_py import rebar_window
        ok, out = harness_caps.set_caps(
            {"attention_window": value}, self._root())
        if not ok:
            raise ValueError(out.get("error"))
        row = out["caps"]["attention_window"]
        return {"window": row["value"], "profile": row["profile"],
                "trained": row["trained"],
                "extrapolated": row["extrapolated"],
                "saved": True, "applies": "next start",
                "note": rebar_window.describe(self.data)}

    def set_document_window(self, value):
        """Persist the document context window (applies to the next turn)."""
        ok, out = harness_caps.set_caps(
            {"doc_context_window": value}, self._root())
        if not ok:
            raise ValueError(out.get("error"))
        return out

    def profile(self, name=None):
        """The active MCP tool profile, or the whole list when name is None."""
        from mcp_client import profiles, set_profile
        if name is None:
            return profiles(self._ctl)
        return set_profile(self._ctl, name)

    def set_profile(self, name):
        return self.profile(name)

    # -- organisations ---------------------------------------------------
    def for_org(self, org, for_turn=True):
        """This model bound to one organisation's shared workspace.

        The returned object answers records(), memory(), retrieve(), ask()
        and the rest from the org workspace, so every subsystem is in the
        same scope. Membership is checked on the caller's own workspace, and
        the workspace id is derived from the organisation, never supplied.
        Raises PermissionError when the caller may not use that scope.
        """
        key = (str(org), bool(for_turn))
        hit = self._org_models.get(key)
        if hit is not None:
            return hit
        scope = self._ctl.org_scope(org, for_turn=bool(for_turn))
        if not scope.get("ok"):
            raise PermissionError(scope.get("error") or "org scope refused")
        ToolCtl = _engine_class(self.in_process)
        args = dict(self._init_args)
        ctl = ToolCtl(user=scope["workspace_user"], settings_root=(
            scope.get("settings_root")), actor=self.user, **args)
        clone = object.__new__(type(self))
        clone.in_process = self.in_process
        clone._started = self._started
        clone.user = scope["workspace_user"]
        clone.settings_file = os.path.join(scope["settings_root"],
                                          "settings.json")
        clone._init_args = self._init_args
        clone._org_models = self._org_models
        clone._ctl = ctl
        self._org_models[key] = clone
        return clone

    def org_scope(self, org, for_turn=True):
        """What an org scope resolves to for this person, or a refusal dict."""
        return self._ctl.org_scope(org, for_turn=for_turn)

    def account(self):
        """This person's account profile (the MCP tool profile is profile())."""
        return self._ctl.profile()

    def set_account(self, **fields):
        """Update display_name/email/locale/timezone/onboarded."""
        return self._ctl.profile_set(**fields)

    def onboarding(self):
        return self._ctl.onboarding()

    def onboarding_step(self, step, value=None):
        return self._ctl.onboarding_step(step, value)

    def orgs(self, all_orgs=False):
        return self._ctl.org_list(all_orgs=all_orgs)

    def org(self, org):
        return self._ctl.org_get(org)

    def create_org(self, name, slug=None):
        return self._ctl.org_create(name, slug=slug)

    def update_org(self, org, name=None, join_mode=None):
        return self._ctl.org_update(org, name=name, join_mode=join_mode)

    def delete_org(self, org):
        return self._ctl.org_delete(org)

    def join_org(self, org, code=None):
        return self._ctl.org_join(org, code=code)

    def accept_org_invite(self, code):
        return self._ctl.org_invite_accept(code)

    def leave_org(self, org):
        return self._ctl.org_leave(org)

    def org_members(self, org):
        return self._ctl.org_members(org)

    def add_org_member(self, org, user, role="member"):
        return self._ctl.org_member_add(org, user, role=role)

    def set_org_role(self, org, user, role):
        return self._ctl.org_member_set_role(org, user, role)

    def remove_org_member(self, org, user):
        return self._ctl.org_member_remove(org, user)

    def org_invites(self, org):
        return self._ctl.org_invites(org)

    def invite_to_org(self, org, role="member", email=None, expires_days=7,
                      max_uses=1):
        return self._ctl.org_invite_create(
            org, role=role, email=email, expires_days=expires_days,
            max_uses=max_uses)

    def revoke_org_invite(self, org, invite):
        return self._ctl.org_invite_revoke(org, invite)

    def org_settings(self, org):
        return self._ctl.org_settings(org)

    def set_org_settings(self, org, patch):
        return self._ctl.org_settings_set(org, patch)

    def org_audit(self, org, limit=50):
        return self._ctl.org_audit(org, limit=limit)

    def org_activity(self, org, limit=50):
        return self._ctl.org_activity(org, limit=limit)

    def org_quota(self, org):
        return self._ctl.org_quota(org)

    def org_secrets(self, org):
        return self._ctl.org_secrets(org)

    def set_org_secret(self, org, name, value):
        return self._ctl.org_secret_set(org, name, value)

    def delete_org_secret(self, org, name):
        return self._ctl.org_secret_delete(org, name)

    # -- spaces and record ACLs -------------------------------------------
    # The same controller methods the MCP tool and the HTTP org route call.
    def spaces(self, org=None):
        return self._ctl.space_list(org=org)

    def space(self, space):
        return self._ctl.space_get(space)

    def create_space(self, kind, name, parent=None, org=None):
        return self._ctl.space_create(kind, name, parent=parent, org=org)

    def add_space_member(self, space, user, role="reader"):
        return self._ctl.space_member_add(space, user, role=role)

    def remove_space_member(self, space, user):
        return self._ctl.space_member_remove(space, user)

    def delete_space(self, space):
        return self._ctl.space_delete(space)

    def set_space(self, space):
        return self._ctl.set_space(space)

    def relations(self, obj=None):
        return self._ctl.relation_list(obj)

    def add_relation(self, obj, relation, subject):
        return self._ctl.relation_add(obj, relation, subject)

    def remove_relation(self, obj, relation=None, subject=None):
        return self._ctl.relation_remove(obj, relation, subject)

    def access_check(self, principal, obj, relation):
        return self._ctl.access_check(principal, obj, relation)

    def record_acl(self, tool, record):
        return self._ctl.record_acl(tool, record)

    def share_record(self, tool, record, principal, role="reader"):
        return self._ctl.share_record(tool, record, principal, role=role)

    def unshare_record(self, tool, record, principal=None):
        return self._ctl.unshare_record(tool, record, principal)

    def acl_report(self):
        return self._ctl.acl_report()

    def migrate_acl(self, write=False):
        return self._ctl.acl_migrate(write=write)

    # -- caps / settings -------------------------------------------------
    def caps(self):
        """Every cap with its value, source, range and meaning."""
        return harness_caps.report(self._root())

    def set_caps(self, values):
        """Validate and save a batch of caps; raises ValueError on refusal."""
        ok, out = harness_caps.set_caps(values, self._root())
        if not ok:
            raise ValueError(out.get("error"))
        return out

    def reset_caps(self, names=None):
        ok, out = harness_caps.reset_caps(names, self._root())
        if not ok:
            raise ValueError(out.get("error"))
        return out

    # -- health / metrics ------------------------------------------------
    def health(self):
        """A cheap, local readiness view: no network, no model build."""
        rss = None
        try:
            with open("/proc/self/statm") as fh:
                rss = int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError, AttributeError):
            pass
        return {
            "ok": True,
            "api_version": API_VERSION,
            "in_process": self.in_process,
            "user": getattr(self._ctl, "user", self.user),
            "uptime_s": round(time.time() - self._started, 3),
            "rss_bytes": rss,
            "windows": harness_caps.windows(self._root()),
            "caps": {name: row["value"]
                     for name, row in harness_caps.report(
                         self._root())["caps"].items()},
        }

    def metrics(self):
        """The engine's own counters plus the harness budget figures."""
        engine = {}
        try:
            engine = self._ctl.metrics()
        except Exception as exc:
            engine = {"error": "%s: %s" % (type(exc).__name__, exc)}
        cache = harness_caps.cache_budgets(self._root())
        return {"api_version": API_VERSION, "engine": engine,
                "document_context_bytes": harness_caps.document_window(
                    self._root()),
                "cache": cache}


def api_info():
    """The versioned description an embedding host can print or check."""
    return {
        "name": "rebar-model-api",
        "version": API_VERSION,
        "stability": API_STABILITY,
        "in_process": True,
        "methods": sorted(name for name, value in vars(ModelAPI).items()
                          if callable(value) and not name.startswith("_")),
    }
