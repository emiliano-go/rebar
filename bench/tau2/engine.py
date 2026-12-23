"""The Rebar engine as a tau2 tool planner.

One :class:`RebarEngine` owns an in-process ``ToolCtl`` registry containing
exactly one tau2 domain's tools.  A turn is planned in two Rebar-native steps
that are both part of the ordinary ``ToolCtl.handle`` surface:

  * route + bind - ``handle(request)`` picks a registered tool and fills its
    declared fields from the request;
  * repair - when the call is missing a required argument, the value is read
    from the conversation ledger (values an earlier tool result printed) by
    the field's own anchor, never from a task answer.

The engine never executes a tau2 tool: tau2's environment owns the database,
so a bound call is returned to the agent, which hands it to tau2's tool call
machinery and feeds the result back into the ledger.
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field as dc_field

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def _mcp_home() -> str:
    env = os.environ.get("REBAR_MCP_HOME")
    if env and os.path.isdir(env):
        return env
    for cand in (
        "/home/eclipse/Documents/GitHub/rebar-mcp",
        os.path.join(os.path.dirname(ROOT), "rebar-mcp"),
    ):
        if os.path.isdir(cand):
            return cand
    return ""


def configure_env(workdir: str) -> None:
    """Seed the process environment the engine reads at import time."""
    os.environ.setdefault("REBAR_MCP_HOME", _mcp_home())
    os.environ.setdefault("REBAR_TOTEM", "0")
    os.environ.setdefault("REBAR_DECODER", "0")
    lib = os.path.join(ROOT, "core-rs", "target", "release",
                       "librebar_core.so")
    if os.path.exists(lib):
        os.environ.setdefault("REBAR_FASTPATH_LIB", lib)
    os.makedirs(os.path.join(workdir, "data"), exist_ok=True)
    os.environ.setdefault("REBAR_REGISTRY_FILE",
                          os.path.join(workdir, "registry.json"))
    if not os.path.exists(os.environ["REBAR_REGISTRY_FILE"]):
        with open(os.environ["REBAR_REGISTRY_FILE"], "w") as fh:
            json.dump({"tools": []}, fh)
    os.environ.setdefault("REBAR_MCP_ALLOWED_ROOTS", workdir)
    os.environ.setdefault("REBAR_MCP_ALLOW_BROAD", "1")


@dataclass
class Call:
    """A bound tool call the agent can execute in tau2."""

    tool: str
    args: dict
    missing: list[str] = dc_field(default_factory=list)
    raw: dict = dc_field(default_factory=dict)

    def as_tau2(self):
        return self.tool, dict(self.args)


@dataclass
class Plan:
    """What one Rebar turn decided: a call, a correction, or no call."""

    call: Call | None = None
    reply: str | None = None
    routed: str | None = None
    note: str = ""


def _schema_type(meta: dict):
    ty = (meta or {}).get("type")
    if isinstance(ty, list):
        ty = next((x for x in ty if str(x).lower() != "null"), None)
    return str(ty or "").lower()


def _coerce(value, meta):
    """Coerce a bound field to the parameter's declared JSON type."""
    ty = _schema_type(meta)
    if value is None:
        return None
    if ty in ("integer", "number"):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value) if ty == "integer" else value
        text = str(value).strip().replace(",", "")
        try:
            num = float(text)
        except ValueError:
            return value
        return int(num) if ty == "integer" and num.is_integer() else num
    if ty == "boolean":
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("1", "true", "yes", "on")
    if ty == "array":
        if isinstance(value, list):
            return value
        try:
            got = json.loads(value) if isinstance(value, str) else value
        except ValueError:
            got = [x.strip() for x in str(value).split(",") if x.strip()]
        return got if isinstance(got, list) else [got]
    if ty == "object":
        if isinstance(value, dict):
            return value
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    if ty == "string" and not isinstance(value, str):
        return str(value)
    return value


#: One engine per (domain, workdir): the registry is process state, so a
#: second agent for the same domain must reuse it instead of registering the
#: same tools twice.
_ENGINES: dict = {}


def get_engine(domain: str, tools: list, workdir: str) -> "RebarEngine":
    key = (domain, os.path.abspath(workdir))
    if key not in _ENGINES:
        _ENGINES[key] = RebarEngine(domain, tools, workdir)
    return _ENGINES[key]


class RebarEngine:
    """One domain's tau2 tools registered in one Rebar engine."""

    def __init__(self, domain: str, tools: list, workdir: str):
        self.domain = domain
        self.tools = {t.name: t for t in tools}
        self.workdir = workdir
        configure_env(workdir)
        if os.path.join(ROOT, "tool_system") not in sys.path:
            sys.path.insert(0, os.path.join(ROOT, "tool_system"))
        import engine_inproc  # noqa: F401  (imports ToolCtl in-process)
        from rebar_mcp_server.engine import ToolCtl

        self.data_dir = os.path.join(workdir, "data")
        self.ctl = ToolCtl(user="tau2", data=self.data_dir)
        self.specs: dict[str, dict] = {}
        self.arg_maps: dict[str, dict] = {}
        self.schemas: dict[str, dict] = {}
        self._register_tools()

    # -- registration ------------------------------------------------------
    def _register_tools(self) -> None:
        from specs import allocate_keywords, build_spec, sanitize

        schemas = []
        for name, tool in self.tools.items():
            sch = tool.openai_schema
            sch = sch() if callable(sch) else sch
            fn = sch["function"]
            schemas.append(fn)
        names = [sanitize(fn["name"]) for fn in schemas]
        alloc = allocate_keywords(names)
        for i, fn in enumerate(schemas):
            spec, arg_map, _dropped = build_spec(
                fn, i, alloc[sanitize(fn["name"])])
            archive = os.path.join(self.data_dir, spec["archive"])
            if not os.path.exists(archive):
                with open(archive, "w") as fh:
                    json.dump([], fh)
            resp = self.ctl.register_tool(spec)
            if resp.get("status") != "done":
                raise RuntimeError("could not register tau2 tool %s: %s"
                                   % (spec["name"], json.dumps(resp)[:400]))
            self.specs[spec["name"]] = spec
            self.arg_maps[spec["name"]] = arg_map
            self.schemas[spec["name"]] = fn

    # -- planning ----------------------------------------------------------
    def _bind(self, tool: str, values: dict) -> tuple[dict, list[str]]:
        fn = self.schemas[tool]
        props = (fn.get("parameters") or {}).get("properties") or {}
        required = (fn.get("parameters") or {}).get("required") or []
        arg_map = self.arg_maps[tool]
        args, missing = {}, []
        for arg, field in arg_map.items():
            meta = props.get(arg) or {}
            if not isinstance(values, dict):
                continue
            value = values.get(field, values.get(arg))
            if value not in (None, "", [], {}):
                args[arg] = _coerce(value, meta)
        for arg in required:
            if arg not in args or args[arg] in (None, ""):
                missing.append(arg)
        return args, missing

    def plan(self, request: str, context: str = "") -> Plan:
        """One ``handle`` turn: route, bind, and report what is missing.

        The route comes from ``handle``; the arguments come from
        ``extract`` on the same request, because binding is a reading of
        the sentence and does not depend on a record having been written.
        A record the store did write is merged on top: it carries the
        engine's own parsed values, already typed.
        """
        r = self.ctl.handle(request)
        tool = r.get("tool")
        if tool not in self.specs:
            return Plan(reply=None, routed=tool,
                        note=str(r.get("reason") or r.get("note") or ""))
        values = {}
        try:
            # Routing reads the user's own words; binding may also read the
            # observations this conversation already produced, because an id
            # printed by an earlier call is a value the user does not have to
            # repeat.  The two texts are kept separate for exactly that
            # reason: a tool name in a result must not re-route the turn.
            bind_text = request if not context else request + "\n" + context
            got = self.ctl.extract(bind_text, tool) or {}
            values.update({k: v for k, v in got.items()
                           if not str(k).startswith("_")})
        except Exception:
            pass
        record = r.get("record")
        if isinstance(record, dict):
            values.update(record)
        args, missing = self._bind(tool, values)
        call = Call(tool=tool, args=args, missing=missing, raw=r)
        return Plan(call=call, routed=tool,
                    note=str(r.get("reason") or r.get("status") or ""))
