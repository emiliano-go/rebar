"""The REBAR engine's view of its tools: an MCP client, not an implementation.

The tool implementations, their registry and the archives they write live in
the rebar-mcp repository and are served over MCP by
`rebar_mcp_server.server`. This module keeps the name and the shape every
caller already imports (`rebartools.tool_ctl.ToolCtl`) but every engine call
crosses the MCP wire: `turn()` is the server's `rebar_turn` tool, and any
other method or attribute is reached through `rebar_engine_call` /
`rebar_engine_attr`.

What stays here is the rules layer: core_py owns the shared vocabulary and
the turn rules, and it is re-exported below exactly as before. There is no
`tools` import in this repository; a turn can only run by talking to the
server.

The wire carries JSON, so a policy crosses as its own spec
(AccessPolicy.to_spec, or an explicit {"rules"}/{"file"}/{"module",
"factory"} document) and hook callables cross through REBAR_HOOKS; the
server rebuilds both. A policy or hook that cannot cross is refused here
rather than silently dropped, because an unguarded turn that looks guarded
is worse than a failed one. `on_event`/`on_token` remain local observers.
"""
# ruff: noqa: F401  # legacy re-exports of shared symbols
import json
import os
import sys
from collections import OrderedDict

from . import mcp_client

from core_py import shared as _shared
from core_py.shared_words import _kw_rx, _name_forms, asks_on_hand, corrected_statement, declares_stock  # noqa: F401
from core_py.shared import (WEB_RE, _lesson_subject_phrase,
                     BUILTIN_SPECS, CREATE_VERBS, DELETE_VERBS, EDIT_VERBS,
                     QUERY_VERBS, QUESTION_SHAPE, RE_ISO, RE_TIME, _MODEL_DIR,
                     _cond_writes, _verb_hit, _verb_tokens,
                     ASK_STOP, DAY_PARTS, LEARN_STOP, NONAME_GEN, NUM_WORDS,
                     QUANTITY_RX, RE_MONEY, RE_MONEY_BARE, RE_NUM,
                     RE_PERSON, RE_PERSON_ANY, RE_PLACE,
                     STATED_MONTHS, STATED_SINCE_RE, _NOT_A_PERSON,
                     _RX_CACHE, _noun_rx, _one_slip, possessive_tail,
                     BASE_DATE, WEEK, _one_edit,
                     _now_iso, HOSTILE_RE, LEARN_DECLINE, NO_STOCK_ADVICE,
                     REQ_FIELDS, _slip, store_forms, validate_tool,
                     SECRET_RE, _vocabulary, aggregate_plan, names_the_store,
                     qualifier_word, subject_word)


def __getattr__(name):
    # REG is resolved at access time so REBAR_REGISTRY_FILE redirection after
    # import still lands, exactly as before.
    if name == "REG":
        return _shared.REG
    if name in ("BUNDLED", "DATA"):
        value = os.path.join(mcp_client.mcp_home(),
                            "tools_registry.json" if name == "BUNDLED"
                            else "tool_data")
        globals()[name] = value
        return value
    if name in _TOOL_CONSTANTS:
        value = mcp_client.client().call("rebar_engine_attr",
                                         {"name": name}).get("value")
        globals()[name] = value
        return value
    raise AttributeError(name)


# Constants that belong to the tool implementations: read from the server on
# first use so this repository never keeps a copy of them.
_TOOL_CONSTANTS = {"JOIN_STOP", "DOCS_MAX_FILES", "JOBS_MAX_PER_USER"}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _wireable(value):
    if isinstance(value, dict):
        return all(isinstance(k, str) and _wireable(v)
                   for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return all(_wireable(v) for v in value)
    return isinstance(value, (str, int, float, bool)) or value is None


def _policy_wire(policy):
    """(spec, from_env) for a policy that must reach the server process.

    A policy object cannot cross the wire, but one that describes itself
    (AccessPolicy.to_spec) crosses as data and is rebuilt server-side. A
    policy with no spec form is only honest when the server can load the
    same policy from the environment; otherwise refusing is the only
    alternative to silently running open.
    """
    if policy is None:
        return None, False
    to_spec = getattr(policy, "to_spec", None)
    spec = to_spec() if callable(to_spec) else policy
    if isinstance(spec, dict) and _wireable(spec):
        return _jsonable(spec), False
    if os.environ.get("REBAR_POLICY") or os.environ.get("REBAR_POLICY_FILE"):
        return None, True
    raise ValueError(
        "a %s policy cannot cross the MCP wire: give it a to_spec() JSON "
        "form, pass a JSON policy spec, or set REBAR_POLICY/"
        "REBAR_POLICY_FILE so the tool server loads it itself"
        % type(policy).__name__)


class ToolCtl:
    """The engine's MCP handle: same constructor and calls, remote execution.

    A proxy owns one server-side session (opened on first use) so pendings,
    plans and loaded archives behave exactly as they did in-process. Calls
    that the server's MCP surface does not cover raise McpError instead of
    silently running somewhere else.
    """

    def __init__(self, user="default", data=None, registry=None,
                 policy=None, hooks=(), on_turn_start=None,
                 on_turn_end=None, hooks_raise=True, settings_root=None,
                 actor=None):
        policy_spec, policy_env = _policy_wire(policy)
        hooks_env = bool(os.environ.get("REBAR_HOOKS"))
        if (hooks or on_turn_start or on_turn_end) and not hooks_env:
            raise ValueError(
                "hook callables cannot cross the MCP wire: set REBAR_HOOKS "
                "so the tool server loads them, or run the engine in-process "
                "(rebar_mcp_server.testing)")
        object.__setattr__(self, "_cfg", {
            "user": user, "data": data, "registry": _jsonable(registry),
            "policy": policy_spec,
            "policy_env": policy_env,
            "hooks_raise": bool(hooks_raise),
            # where this workspace's settings live: None means beside its
            # records, a path is an organisation's directory (orgs/<id>)
            "settings_root": settings_root,
            # the person behind the workspace when it is an organisation's
            # shared one; the ACL asks about this uid, not the org id
            "actor": actor,
        })
        object.__setattr__(self, "_sid", None)
        object.__setattr__(self, "_stoken", None)
        object.__setattr__(self, "_values", {})
        object.__setattr__(self, "_local", {})
        # callbacks and hook functions cannot cross the wire; a caller that
        # injects them either configured REBAR_HOOKS (checked above) or got
        # the refusal, so nothing here is silently dropped
        object.__setattr__(self, "_local", {"hooks": hooks,
                                           "on_turn_start": on_turn_start,
                                           "on_turn_end": on_turn_end,
                                           "hooks_raise": hooks_raise})

    # -- session -----------------------------------------------------------
    def _session(self):
        sid = object.__getattribute__(self, "_sid")
        if sid is None:
            cfg = dict(object.__getattribute__(self, "_cfg"))
            # the caller's registry view wins: tests redirect it after import
            cfg["registry_file"] = _shared.REG
            cfg["caller_token"] = mcp_client.client().caller_token
            opened = mcp_client.client().call("rebar_open_session", cfg)
            sid = opened["session"]
            object.__setattr__(self, "_sid", sid)
            object.__setattr__(self, "_stoken", opened.get("session_token"))
        return sid

    def _session_args(self):
        """The session pair every server-side call must present."""
        args = {"session": self._session()}
        token = object.__getattribute__(self, "_stoken")
        if token is not None:
            args["session_token"] = token
        return args

    # -- the turn surface --------------------------------------------------
    def _invalidate(self):
        """Drop cached attribute values after anything could have changed."""
        values = object.__getattribute__(self, "_values")
        values.clear()

    def turn(self, text, **kw):
        """Run one turn through the big-loop entry."""
        args = {"text": text, **self._session_args()}
        # only what the wire can carry: a callback (on_event, on_token) is a
        # local observer by nature and stays in this process
        args.update({k: _jsonable(v) for k, v in kw.items()
                     if _wireable(v)})
        try:
            return mcp_client.client().call("rebar_turn", args)
        finally:
            self._invalidate()

    #: what the loop leaves on this side of the wire for the next turn of the same conversation
    _TALK = ("_last_ask", "_prev_turn", "_prev_turn_base")

    def converse(self, who, chat=""):
        """The person and chat the following calls belong to, on both sides of the wire."""
        import conversation_state
        own = self.__dict__
        conversation_state.swap(own["_local"], self._TALK, own.setdefault("_talks", OrderedDict()), own.get("_talking"), (who, chat))
        own["_talking"] = (who, chat)
        self._call("converse", [who, chat], {})
        self._invalidate()

    # -- everything else, over MCP ----------------------------------------
    def _call(self, method, args, kwargs):
        return mcp_client.client().call("rebar_engine_call", {
            **self._session_args(), "method": method,
            "args": _jsonable(list(args)), "kwargs": _jsonable(kwargs)})

    def __getattr__(self, name):
        local = self.__dict__.get("_local") or {}
        if name in local:
            return local[name]
        if name.startswith("__"):
            raise AttributeError(name)
        values = object.__getattribute__(self, "_values")
        if name in values:
            return values[name]
        try:
            got = mcp_client.client().call("rebar_engine_attr",
                                           {**self._session_args(),
                                            "name": name})
        except mcp_client.McpError:
            raise AttributeError(name) from None
        if got.get("kind") == "method":
            def method(*args, **kwargs):
                return self._call(name, args, kwargs)
            values[name] = method
            return method
        # Values are NOT cached: pending, plan and the last record are state
        # that changes as turns run, and a cached copy answered the state of
        # the session as it was the first time anyone asked. The goal suite
        # read `pending` once, confirmed it, and then still saw it armed,
        # which is exactly the lost-pending confusion the cache created.
        return got.get("value")

    def __setattr__(self, name, value):
        # instance monkeypatches (spies, flags) are local: a function cannot
        # cross the MCP wire, and the server runs the shipped engine
        local = object.__getattribute__(self, "_local")
        local[name] = value

    def __delattr__(self, name):
        # The mirror of __setattr__: an attribute injected on this handle lives
        # in _local (or in the read cache), not in the instance __dict__, so the
        # default delattr misses it and "del ctl.x" silently leaves x set. A
        # caller that clears state that way - mcp_plan does - then sees it
        # still there on the next read.
        local = object.__getattribute__(self, "_local")
        if name in local:
            del local[name]
            return
        values = object.__getattribute__(self, "_values")
        if name in values:
            del values[name]
            return
        object.__delattr__(self, name)

    def decision_key(self, *args, **kwargs):
        # An instance call, because the server resolves a session before it
        # touches the class: a classmethod here had no session to present and
        # `rebar check` failed with "a session is required" even though the
        # rule itself is pure.
        return mcp_client.client().call("rebar_engine_class", {
            **self._session_args(),
            "name": "decision_key", "args": _jsonable(list(args)),
            "kwargs": _jsonable(kwargs)})
