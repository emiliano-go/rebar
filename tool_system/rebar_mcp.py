"""REBAR MCP server - exposes the tool layer to the DSH harness.

Speaks JSON-RPC 2.0 over stdio (line-delimited), the same as the
dsh-mcp-client transport. One controller per user, cached across calls
so pending confirmation gates survive within a conversation.

Tools:
  rebar_turn(text, user="default")
      Full conversation turn: small talk, tool routing, fact teaching
      (Totem-mirrored), queries, abstentions. Returns the engine
      response as JSON.
  rebar_status()
      Engine + wiring state.
  rebar_register_tool(spec, user="default")
      Install a tool spec (JSON object, see TOOL_API.md) into the shared
      registry at runtime. Validated against the executable contract;
      refusals return the error list.
  rebar_unregister_tool(name, user="default")
      Remove a tool definition. Records and journals stay on disk.
  rebar_list_tools()
      The registered tools with their keywords and nouns.
  rebar_subagents(operation, ...)
      Bounded subagent orchestration: decompose a request into crates,
      run Rebar workers in isolated worktrees, verify and integrate.
      Never pushes and never allows overlapping path leases.

Environment:
  REBAR_TOTEM=1            mirror facts into dsh-totem (default: on here)
  REBAR_TOTEM_PROJECT      totem project root (default: ~)
  REBAR_DATA_ROOT          tool workspaces root (default: rebar-mcp tool_data/)
"""
from core_py.loud import fell_back as _fell_back
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

os.environ.setdefault("REBAR_TOTEM", "1")

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebartools.rebar_access as rebar_access  # noqa: E402
from api_text import json_body_problem  # noqa: E402

import collections  # noqa: E402

# One controller holds a whole per-user engine (archives, caches, a database
# layer). The stdio peer picks the user id, so the cache is bounded: a client
# that cycles ids must not turn the server into a memory leak. Old entries are
# evicted like the HTTP surface's controller cache; a pending confirm in an
# evicted workspace is reloaded from its file on the next turn.
_MAX_USERS = int(os.environ.get("REBAR_MCP_MAX_USERS", "64"))
_CONTROLLERS = collections.OrderedDict()

# The wire is one JSON object per line. Bounded like the other MCP surfaces so
# a line with no end cannot grow this process until it swaps.
_MAX_LINE = int(os.environ.get("REBAR_MCP_MAX_LINE", str(8 * 1024 * 1024)))

TOOLS = [
    {
        "name": "rebar_turn",
        "description": (
            "Send one conversational turn to the REBAR local recall "
            "engine. Handles greetings (with steering), tool actions "
            "on records (meetings, expenses, shopping, contacts, "
            "facts...), fact teaching ('remember that my sister is "
            "Maria' - stored locally and mirrored to the Totem "
            "memory), queries, and returns honest abstentions when "
            "a request is unsupported, ambiguous or not attested. "
            "Destructive actions come back as pending_confirm - a "
            "second rebar_turn with the bare text 'confirm' executes."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string",
                         "description": "The user's message"},
                "user": {"type": "string", "default": "default",
                         "description": "Workspace user id"},
            },
            "required": ["text"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": False, "openWorldHint": False},
    },
    {
        "name": "rebar_status",
        "description": ("Report REBAR engine state: tool count, "
                        "Totem wiring, registry path."),
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True, "destructiveHint": False,
                        "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "rebar_reconcile",
        "description": (
            "Make one record tool's visible state exactly match a structured "
            "goal. Reads explicit state, previews create/edit/delete changes, "
            "and verifies the final archive independently. A preview returns "
            "pending_confirm and can be applied with rebar_turn 'confirm'; "
            "pass confirm=true to apply immediately. The goal is a list of "
            "record objects keyed by the tool's item/title field."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool": {"type": "string",
                         "description": "Registered record tool name"},
                "goal": {"type": "array", "items": {"type": "object"},
                         "description": "Complete visible record set"},
                "confirm": {"type": "boolean", "default": False,
                            "description": "Apply instead of previewing"},
                "user": {"type": "string", "default": "default",
                         "description": "Workspace user id"},
            },
            "required": ["tool", "goal"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True,
                        "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "rebar_register_tool",
        "description": (
            "Install a new tool into the REBAR model at runtime. The spec "
            "is a JSON object following the tool contract (see "
            "TOOL_API.md next to the server). Required keys: name, "
            "keywords (unique across tools - collisions are refused), "
            "archive, actions, fields, id_prefix. Optional: "
            "strong_keywords, nouns {specific, generic}, hard_fields, "
            "confirm_create. Returns the engine response; refusals carry "
            "an 'errors' list naming every violated rule."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec": {"type": "object",
                         "description": "The tool spec (JSON object)"},
                "user": {"type": "string", "default": "default"},
            },
            "required": ["spec"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True,
                        "idempotentHint": False, "openWorldHint": False},
    },
    {
        "name": "rebar_unregister_tool",
        "description": ("Remove a tool definition from the shared "
                        "registry. The user's records and journal stay "
                        "on disk. Locked tools (facts) are refused."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "user": {"type": "string", "default": "default"},
            },
            "required": ["name"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True,
                        "idempotentHint": False, "openWorldHint": False},
    },
    {
        "name": "rebar_list_tools",
        "description": ("List the registered tools: name, keywords, "
                        "nouns, actions, archive file."),
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True, "destructiveHint": False,
                        "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "rebar_pipeline",
        "description": (
            "Create and manage REBAR pipelines in one call. A pipeline is "
            "an ordered list of tool steps that can run now or on a "
            "schedule. operation=create accepts a plain-language request, a "
            "template name with params, or explicit steps; operation=preview "
            "validates and summarises without running or saving; list, show, "
            "validate, duplicate, delete, schedule, run, history and "
            "templates cover the rest. Invalid input returns the violations "
            "and a suggested fix per violation."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["list", "templates", "show", "validate",
                             "preview", "create", "duplicate", "delete",
                             "schedule", "run", "history"],
                    "default": "list"},
                "name": {"type": "string",
                         "description": "pipeline to act on"},
                "new_name": {"type": "string",
                             "description": "target name for duplicate"},
                "request": {"type": "string",
                            "description": "plain-language pipeline request"},
                "template": {"type": "string"},
                "params": {"type": "object"},
                "steps": {"type": "array", "items": {"type": "object"}},
                "schedule": {"type": ["object", "string", "null"],
                             "description": "schedule object or phrase"},
                "dry_run": {"type": "boolean", "default": False},
                "approved": {"type": ["boolean", "array"],
                             "description": "approve confirm-gated steps"},
                "results": {"type": "object"},
                "user": {"type": "string", "default": "default"},
            },
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True,
                        "idempotentHint": False, "openWorldHint": False},
    },
    {
        "name": "rebar_test_code",
        "description": (
            "Generate and run tests for code, and judge an edit with them. "
            "operation=generate synthesizes a pytest file from the module's "
            "signatures, docstrings and observed behaviour; run executes a "
            "test tree; verify generates, runs, and optionally measures "
            "line coverage and mutation adequacy; check_patch judges an edit "
            "(files -> patched) with hidden-style tests; regress keeps only "
            "the generated tests that fail on the old code and pass on the "
            "new one. Execution happens in a scratch subprocess under a "
            "timeout; paths that escape it are refused."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["generate", "run", "verify", "check_patch",
                             "regress"],
                    "default": "verify"},
                "files": {"type": "object",
                          "additionalProperties": {"type": "string"},
                          "description": "relative path -> source text of "
                                         "the code under test"},
                "code": {"type": "string",
                         "description": "single-file shortcut for files"},
                "filename": {"type": "string", "default": "target.py"},
                "patched": {"type": "object",
                            "additionalProperties": {"type": "string"},
                            "description": "the edited tree for check_patch "
                                           "and regress"},
                "patched_code": {"type": "string"},
                "tests": {"type": "object",
                          "additionalProperties": {"type": "string"},
                          "description": "existing tests for operation=run"},
                "tests_code": {"type": "string"},
                "hidden_tests": {"type": "object",
                                 "additionalProperties": {"type": "string"},
                                 "description": "held-out tests for "
                                                "check_patch"},
                "hidden_tests_code": {"type": "string"},
                "spec": {"type": "object",
                         "description": "explicit cases: {function: "
                                        "[{args, kwargs, expect, raises}]}"},
                "coverage": {"type": "boolean", "default": True},
                "mutation": {"type": "integer", "minimum": 0,
                             "maximum": 8, "default": 0},
                "seed": {"type": "integer", "default": 0},
                "timeout_s": {"type": "integer", "default": 60,
                              "minimum": 1, "maximum": 120},
            },
            "required": ["operation"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False,
                        "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "rebar_subagents",
        "description": (
            "Orchestrate bounded Rebar subagents. Turns a request (plus "
            "target paths or explicit subtasks) into a plan of crates with "
            "disjoint path leases, runs at most max_concurrency Rebar "
            "workers in isolated git worktrees, verifies every candidate, "
            "and integrates passing commits into a separate worktree with "
            "provenance. operation=plan only writes the run directory; run "
            "executes (merge=true integrates when every crate passed); "
            "research runs diversified research lanes and aggregates their "
            "claims into one cited evidence pack; assess routes a request to "
            "no_subagents, single_worker, parallel_subagents or "
            "research_lanes with confidence, reasons and a bounded cost "
            "estimate; status, merge and cleanup act on an existing run. It "
            "never allows overlapping leases and never pushes or touches "
            "the source checkout."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["assess", "plan", "run", "research",
                             "status", "merge", "cleanup"],
                    "default": "run"},
                "request": {
                    "type": "string",
                    "description": "What the subagents should accomplish"},
                "question": {
                    "type": "string",
                    "description": "Research question (operation=research); "
                                   "request is used when absent"},
                "lanes": {
                    "type": "array", "items": {"type": ["string", "object"]},
                    "description": "Explicit research lanes (query strings "
                                   "or {query, label, facet, sources}); "
                                   "the router chooses when absent"},
                "output_dir": {
                    "type": "string",
                    "description": "Relative directory the research lanes "
                                   "write evidence under (default "
                                   "rebar-subagents/research)"},
                "max_claims": {"type": "integer", "minimum": 1,
                               "maximum": 40},
                "context_chars": {"type": "integer", "minimum": 0,
                                  "description": "assess: attached context "
                                                 "size"},
                "sources": {"type": "integer", "minimum": 0,
                            "description": "assess: sources expected"},
                "repo": {
                    "type": "string",
                    "description": "Absolute path to a git checkout"},
                "targets": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Paths the work may touch; grouped by "
                                   "top-level tree into lease-disjoint "
                                   "tasks"},
                "subtasks": {
                    "type": "array", "items": {"type": "object"},
                    "description": "Explicit tasks: goal, allowed_paths (or "
                                   "paths), optional kind, verify, budget, "
                                   "forbidden_paths, id_hint"},
                "verify": {
                    "type": "array", "items": {"type": "object"},
                    "description": "Default checks {name, argv, timeout_s} "
                                   "for tasks without their own; the "
                                   "baseline check is used when none"},
                "integration_verify": {
                    "type": "array", "items": {"type": "object"},
                    "description": "Checks re-run after each cherry-pick; a "
                                   "failure rolls that pick back"},
                "limits": {
                    "type": "object",
                    "description": "Crate limits (max_crates, "
                                   "max_concurrency, max_seconds, "
                                   "max_files, max_diff_lines, "
                                   "max_output_bytes, max_failures)"},
                "worker": {
                    "type": "object",
                    "properties": {
                        "backend": {"type": "string",
                                    "enum": ["rebar-http"],
                                    "default": "rebar-http"},
                        "endpoint": {"type": "string"},
                        "model": {"type": "string"},
                        "api_key_env": {"type": "string",
                                        "default": "REBAR_API_KEY"},
                        "timeout_s": {"type": "integer"},
                    },
                    "description": "How to run a worker; defaults to the "
                                   "Rebar HTTP worker at the configured "
                                   "endpoint"},
                "base": {"type": "string",
                         "description": "Git ref to branch from (default "
                                        "HEAD)"},
                "root": {"type": "string",
                         "description": "Crate root outside any checkout"},
                "merge": {"type": "boolean", "default": True,
                          "description": "Integrate passing crates after a "
                                         "successful run"},
                "max_concurrency": {"type": "integer", "minimum": 1,
                                    "maximum": 8},
                "run": {"type": "string",
                        "description": "Run directory for status/merge/"
                                       "cleanup"},
                "partial": {"type": "boolean", "default": False},
                "remove_failed": {"type": "boolean", "default": False},
                "integration": {"type": "boolean", "default": False},
                "force": {"type": "boolean", "default": False},
                "delete_refs": {"type": "boolean", "default": False},
            },
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True,
                        "idempotentHint": False, "openWorldHint": False},
    },
]


def controller(user):
    user = (user or "default").strip().lower().replace(" ", "_") or "default"
    if not re.fullmatch(r"[a-z0-9_-]{1,64}", user):
        # the harness supplies this string; a traversal here would escape
        # the per-user workspace join in ToolCtl.__init__
        raise ValueError("invalid user id %r" % user)
    if user in _CONTROLLERS:
        _CONTROLLERS.move_to_end(user)
        return _CONTROLLERS[user]
    data = os.environ.get("REBAR_DATA_ROOT") or None
    # REBAR_POLICY='module:factory' - the harness's access policy,
    # same injection point as the HTTP model
    pol = rebar_access.load_policy()
    from core_py.hooks import load_hooks
    _CONTROLLERS[user] = tool_ctl.ToolCtl(user=user, data=data,
                                         policy=pol, hooks=load_hooks())
    while len(_CONTROLLERS) > max(1, _MAX_USERS):
        _gone = _CONTROLLERS.popitem(last=False)[1]
        try:
            _gone.close()
        except Exception:
            _fell_back()
            pass
    return _CONTROLLERS[user]


def call_rebar_turn(args):
    text = (args or {}).get("text", "")
    user = (args or {}).get("user", "default")
    if not text.strip():
        return {"isError": True,
                "content": [{"type": "text",
                             "text": "rebar_turn needs non-empty text"}]}
    resp = controller(user).turn(text)
    out = {"isError": False,
           "content": [{"type": "text", "text": json.dumps(resp)}]}
    if isinstance(resp, dict):
        out["structuredContent"] = resp
    return out


def call_rebar_status(args):
    ctl = controller("default")
    state = {"tools": len(ctl.tools),
             "totem": os.environ.get("REBAR_TOTEM") == "1",
             "totem_project": os.environ.get(
                 "REBAR_TOTEM_PROJECT") or os.path.expanduser("~"),
             "registry": tool_ctl.REG,
             # a count, not the names: this surface may be shared, and one
             # workspace's id is not another's business
             "users_cached": len(_CONTROLLERS)}
    return {"isError": False,
            "content": [{"type": "text", "text": json.dumps(state)}],
            "structuredContent": state}


def call_rebar_reconcile(args):
    args = args or {}
    tool = args.get("tool")
    goal = args.get("goal")
    user = args.get("user", "default")
    if not isinstance(tool, str) or not tool.strip() or not isinstance(goal, list):
        return {"isError": True,
                "content": [{"type": "text",
                             "text": "rebar_reconcile needs a tool and a goal list"}]}
    resp = controller(user).reconcile_goal(
        tool.strip(), goal, confirm=bool(args.get("confirm")))
    return {"isError": resp.get("status") not in ("done", "pending_confirm"),
            "content": [{"type": "text", "text": json.dumps(resp)}],
            "structuredContent": resp}


def call_rebar_register_tool(args):
    spec = (args or {}).get("spec")
    user = (args or {}).get("user", "default")
    resp = controller(user).register_tool(spec)
    return {"isError": resp.get("status") != "done",
            "content": [{"type": "text", "text": json.dumps(resp)}]}


def call_rebar_unregister_tool(args):
    name = (args or {}).get("name", "")
    user = (args or {}).get("user", "default")
    resp = controller(user).unregister_tool(name)
    return {"isError": resp.get("status") != "done",
            "content": [{"type": "text", "text": json.dumps(resp)}]}


def call_rebar_list_tools(args):
    ctl = controller("default")
    out = [{"name": t["name"], "keywords": t["keywords"],
            "actions": t["actions"], "archive": t["archive"],
            "nouns": t.get("nouns", {})}
           for t in ctl.registry["tools"]]
    return {"isError": False,
            "content": [{"type": "text", "text": json.dumps(out)}],
            "structuredContent": {"tools": out}}


def call_rebar_pipeline(args):
    import pipeline as pl
    args = args or {}
    op = str(args.get("operation") or "list")
    ctl = controller(args.get("user", "default"))
    schedule = args.get("schedule")
    if isinstance(schedule, str):
        schedule = pl.parse_schedule(schedule)
        if schedule is None:
            return {"isError": True,
                    "content": [{"type": "text",
                                 "text": "cannot read schedule %r" % (
                                     args.get("schedule"),)}]}
    try:
        if op == "list":
            out = {"pipelines": pl.list_pipelines(ctl)}
        elif op == "templates":
            out = {"templates": pl.templates()}
        elif op == "show":
            name = args.get("name")
            out = {"pipeline": pl.load_pipeline(ctl, name),
                   "history": pl.pipeline_history(ctl, name)}
        elif op == "validate":
            out = pl.preview_pipeline(pl.load_pipeline(ctl, args.get("name")),
                                      ctl=ctl)
        elif op == "preview":
            if args.get("name") and not any(
                    args.get(k) for k in ("request", "template", "steps")):
                out = pl.preview_pipeline(
                    pl.load_pipeline(ctl, args["name"]), ctl=ctl)
            else:
                out = pl.create_pipeline(
                    ctl, request=args.get("request"),
                    steps=args.get("steps"), template=args.get("template"),
                    params=args.get("params"), name=args.get("name"),
                    schedule=schedule, dry_run=True)
        elif op == "create":
            out = pl.create_pipeline(
                ctl, request=args.get("request"), steps=args.get("steps"),
                template=args.get("template"), params=args.get("params"),
                name=args.get("name"), schedule=schedule,
                dry_run=bool(args.get("dry_run")))
        elif op == "duplicate":
            out = pl.duplicate_pipeline(ctl, args.get("name"),
                                        args.get("new_name"))
        elif op == "delete":
            out = {"deleted": pl.delete_pipeline(
                ctl, args.get("name"), hard=bool(args.get("hard")))}
        elif op == "schedule":
            out = pl.set_pipeline_schedule(ctl, args.get("name"), schedule)
        elif op == "run":
            results = args.get("results")
            if results is not None and not isinstance(results, dict):
                raise ValueError("results must be an object of step id to text")
            approved = args.get("approved")
            if approved is not None and not isinstance(approved, (bool, list)):
                raise ValueError(
                    "approved must be a boolean or a list of step ids")
            out = pl.run_pipeline(
                ctl, pl.load_pipeline(ctl, args.get("name")),
                results=results, approved=approved)
        elif op == "history":
            out = {"files": pl.pipeline_history(ctl, args.get("name")),
                   "runs": [e for e in pl.load_journal(ctl)
                            if e.get("pipeline") == args.get("name")][-50:]}
        else:
            raise ValueError("unknown pipeline operation %r" % op)
    except (FileNotFoundError, ValueError) as exc:
        return {"isError": True,
                "content": [{"type": "text", "text": str(exc)}],
                "structuredContent": {"ok": False, "error": str(exc)}}
    failed = isinstance(out, dict) and out.get("ok") is False
    payload = {"isError": bool(failed),
               "content": [{"type": "text", "text": json.dumps(out,
                                                              default=str)}]}
    if isinstance(out, dict):
        payload["structuredContent"] = out
    return payload


def _code_tree(args, tree_key, code_key, default_name="target.py"):
    tree = (args or {}).get(tree_key)
    if tree is None:
        code = (args or {}).get(code_key)
        if code:
            tree = {(args or {}).get("filename") or default_name: code}
    if isinstance(tree, str):
        tree = {default_name: tree}
    return tree or {}


def call_rebar_test_code(args):
    import codeverify as cv
    args = args or {}
    op = str(args.get("operation") or "verify")
    files = _code_tree(args, "files", "code")
    try:
        timeout = max(1, min(int(args.get("timeout_s") or 60), 120))
        seed = int(args.get("seed") or 0)
        if op == "generate":
            gen = cv.generate_tests(files, spec=args.get("spec"), seed=seed,
                                    timeout=timeout)
            out = {k: gen.get(k) for k in
                   ("module", "tests", "counts", "skipped", "flaky",
                    "probe")}
        elif op == "run":
            out = cv.run_tests(
                files, _code_tree(args, "tests", "tests_code",
                                  "test_generated.py"), timeout=timeout)
        elif op == "verify":
            out = cv.verify_code(
                files, spec=args.get("spec"),
                tests=_code_tree(args, "tests", "tests_code",
                                 "test_generated.py") or None,
                seed=seed, coverage=bool(args.get("coverage", True)),
                mutation=int(args.get("mutation") or 0), timeout=timeout)
        elif op == "check_patch":
            out = cv.verify_patch(
                files, _code_tree(args, "patched", "patched_code"),
                hidden_tests=_code_tree(args, "hidden_tests",
                                        "hidden_tests_code") or None,
                seed=seed, timeout=timeout)
        elif op == "regress":
            out = cv.regression_tests(
                files, _code_tree(args, "patched", "patched_code"),
                seed=seed, timeout=timeout)
        else:
            raise cv.VerifyError("unknown operation %r" % op)
    except (cv.VerifyError, ValueError) as exc:
        return {"isError": True,
                "content": [{"type": "text", "text": str(exc)}],
                "structuredContent": {"ok": False, "error": str(exc)}}
    payload = {"isError": False,
               "content": [{"type": "text",
                            "text": json.dumps(out, default=str)}]}
    if isinstance(out, dict):
        payload["structuredContent"] = out
    return payload


def _subagent_worker(raw, mode="edit"):
    """A bounded worker spec from the MCP surface.

    The surface exposes the Rebar HTTP worker, not an arbitrary argv: a tool
    that a model can call must not become a general command executor. An
    operator who wants another backend sets REBAR_SUBAGENT_ALLOW_COMMAND=1
    and passes an explicit argv.
    """
    import rebar_subagents as rs
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("worker must be an object")
    unknown = sorted(set(raw) - {"backend", "endpoint", "model",
                                 "api_key_env", "timeout_s", "argv"})
    if unknown:
        raise ValueError("unknown worker key(s): %s" % ", ".join(unknown))
    if raw.get("argv") is not None:
        if not rs.allow_command():
            raise ValueError(
                "worker argv is refused on this surface; set %s=1 to allow "
                "an explicit command" % rs.ALLOW_COMMAND_ENV)
        return rs.command_worker(raw["argv"], timeout_s=raw.get("timeout_s"))
    backend = raw.get("backend") or "rebar-http"
    if backend != "rebar-http":
        raise ValueError("only the rebar-http worker backend is exposed, "
                         "got %r" % backend)
    return rs.rebar_worker(raw.get("endpoint"), raw.get("model"),
                           raw.get("api_key_env") or "REBAR_API_KEY",
                           raw.get("timeout_s"), mode=mode)


def _subagent_error(exc):
    return {"isError": True,
            "content": [{"type": "text", "text": str(exc)}],
            "structuredContent": {"ok": False, "error": str(exc)}}


def call_rebar_subagents(args):
    import rebar_subagents as rs
    args = args or {}
    op = str(args.get("operation") or "run")
    try:
        if op == "assess":
            out = rs.assess(args.get("request") or args.get("question") or "",
                            targets=args.get("targets"),
                            context_chars=args.get("context_chars"),
                            sources=args.get("sources"),
                            verify=args.get("verify"))
        elif op == "research":
            out = rs.research(
                args.get("question") or args.get("request") or "",
                args.get("repo") or "",
                lanes=args.get("lanes"),
                limits=args.get("limits"),
                worker=(_subagent_worker(args.get("worker"), mode="research")
                        if args.get("worker") is not None else None),
                output_dir=args.get("output_dir") or rs.DEFAULT_RESEARCH_DIR,
                root=args.get("root"),
                merge=args.get("merge") is not False,
                max_concurrency=args.get("max_concurrency"),
                max_claims=args.get("max_claims"))
        elif op in ("plan", "run"):
            common = dict(
                request=args.get("request") or "",
                repo=args.get("repo") or "",
                targets=args.get("targets"),
                subtasks=args.get("subtasks"),
                limits=args.get("limits"),
                verify=args.get("verify"),
                integration_verify=args.get("integration_verify"),
                worker=_subagent_worker(args.get("worker")),
                base=args.get("base"),
                root=args.get("root"),
            )
            if op == "plan":
                out = rs.plan_run(**common)
            else:
                out = rs.execute(merge=args.get("merge") is not False,
                                 max_concurrency=args.get("max_concurrency"),
                                 **common)
        elif op == "status":
            out = rs.status(str(args.get("run") or ""))
        elif op == "merge":
            out = rs.merge(str(args.get("run") or ""),
                           partial=bool(args.get("partial")))
        elif op == "cleanup":
            out = rs.cleanup(
                str(args.get("run") or ""),
                remove_failed=bool(args.get("remove_failed")),
                integration=bool(args.get("integration")),
                force=bool(args.get("force")),
                delete_refs=bool(args.get("delete_refs")))
        else:
            raise ValueError("unknown subagent operation %r" % op)
    except rs.ERRORS as exc:
        return _subagent_error(exc)
    except ValueError as exc:
        return _subagent_error(exc)
    payload = {"isError": False,
               "content": [{"type": "text",
                            "text": json.dumps(out, default=str)}]}
    if isinstance(out, dict):
        payload["structuredContent"] = out
    return payload


DISPATCH = {"rebar_turn": call_rebar_turn,
            "rebar_status": call_rebar_status,
            "rebar_reconcile": call_rebar_reconcile,
            "rebar_register_tool": call_rebar_register_tool,
            "rebar_unregister_tool": call_rebar_unregister_tool,
            "rebar_list_tools": call_rebar_list_tools,
            "rebar_pipeline": call_rebar_pipeline,
            "rebar_test_code": call_rebar_test_code,
            "rebar_subagents": call_rebar_subagents}


def _write(payload):
    """One JSON-RPC line, always valid JSON.

    A tool result is engine data: it can carry a non-finite float (imported
    JSON, a division) or an object json cannot serialise. Plain json.dumps
    would then emit NaN/Infinity - tokens no strict client can parse - or
    raise and kill the loop. Both become a parseable internal error instead.
    """
    try:
        line = json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError):
        line = json.dumps({
            "jsonrpc": "2.0", "id": None,
            "error": {"code": -32603,
                      "message": "the result could not be encoded as JSON"}})
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def result(req_id, payload):
    _write({"jsonrpc": "2.0", "id": req_id, "result": payload})


def error(req_id, code, message):
    _write({"jsonrpc": "2.0", "id": req_id,
            "error": {"code": code, "message": message}})


def _reject_constant(name):
    """Refuse NaN/Infinity, which Python's json accepts but JSON does not."""
    raise ValueError("invalid JSON constant %s" % name)


def _read_line(stream):
    """One bounded input line as bytes, or b"" at EOF.

    Bytes, not text: a client that sends a stray non-UTF-8 byte used to raise
    UnicodeDecodeError out of readline and end the whole server. A bad line
    is now just a bad request.
    """
    raw = stream.readline(_MAX_LINE + 1)
    if isinstance(raw, str):      # a stdin replaced by a text stream in tests
        return raw.encode("utf-8", "replace")
    return raw


def main():
    stream = getattr(sys.stdin, "buffer", sys.stdin)
    while True:
        raw = _read_line(stream)
        if not raw:
            break
        if len(raw) > _MAX_LINE:
            while raw and not raw.endswith(b"\n"):
                raw = _read_line(stream)
            error(None, -32600, "request too large")
            continue
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError:
            error(None, -32700, "request is not UTF-8")
            continue
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line, parse_constant=_reject_constant)
        except RecursionError:
            error(None, -32600, "request nested too deeply")
            continue
        except ValueError:
            # A non-empty line that is not JSON (NaN is not JSON, nor is a
            # truncated object). Answering the parse error is what a JSON-RPC
            # peer waits for; staying silent made a client hang on its id.
            error(None, -32700, "parse error")
            continue
        if not isinstance(req, dict):
            error(None, -32600, "request must be an object")
            continue
        problem = json_body_problem(req)
        if problem:
            # legal JSON syntax, but not text a JSON-RPC peer can safely
            # echo: an unpaired surrogate, a non-finite number, 10k depth
            error(None, -32600, problem)
            continue
        method = req.get("method", "")
        rid = req.get("id")
        if rid is not None and (isinstance(rid, bool)
                               or not isinstance(rid, (str, int, float))):
            # JSON-RPC ids are strings, numbers or null. Echoing an object
            # or a list is out of spec, and a 10k-deep id would overflow the
            # serialiser that writes the answer.
            error(None, -32600, "id must be a string, number or null")
            continue
        params = req.get("params")
        if params is None:
            params = {}
        if method == "initialize":
            if not isinstance(params, dict):
                params = {}
            client_version = params.get("protocolVersion")
            if not isinstance(client_version, str):
                client_version = "2024-11-05"
            result(rid, {
                "protocolVersion": client_version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "rebar", "version": "1.0.0",
                               "title": "Rebar"}})
        elif method == "notifications/initialized":
            pass
        elif method == "tools/list":
            result(rid, {"tools": TOOLS})
        elif method == "tools/call":
            if not isinstance(params, dict):
                result(rid, {"isError": True,
                             "content": [{"type": "text",
                                          "text": "params must be an object"}]})
                continue
            name = params.get("name", "")
            args = params.get("arguments", {}) or {}
            if not isinstance(args, dict):
                result(rid, {"isError": True,
                             "content": [{"type": "text",
                                          "text": "arguments must be an object"}]})
                continue
            fn = DISPATCH.get(name)
            if fn is None:
                result(rid, {"isError": True,
                             "content": [{"type": "text",
                                          "text": "unknown tool %s" % name}]})
            else:
                try:
                    result(rid, fn(args))
                except Exception as e:
                    result(rid, {"isError": True,
                                 "content": [{"type": "text",
                                              "text": "rebar error: %s" % e}]})
        elif rid is not None:
            error(rid, -32601, "method not found")


if __name__ == "__main__":
    main()
