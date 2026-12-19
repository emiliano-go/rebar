"""Binder parity, whole-span extraction and pre-execution validators.

Run with the repo venv::

    TMPDIR=/var/tmp/binder-stage .venv/bin/python \
        tool_system/mcp_binder_test.py

The Rust parity checks skip (not fail) when librebar_core is unavailable;
every other gate still runs on the Python path.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mcp_client as mc  # noqa: E402
import mcp_plan as mp  # noqa: E402
from mcp_validate import validate_call  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

FAILS = []
SKIPS = []


def check(name, ok, detail=None):
    print("  %-64s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:400])


def skip(name, why):
    SKIPS.append(name)
    print("  %-64s SKIP (%s)" % (name, why))


def fn(name, desc, props, required=()):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "required": list(required),
                       "properties": props}}}


def call(name, args, cid="call_1"):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


TOOLS = [
    fn("read_file", "Read a text file from the workspace by path.",
       {"path": {"type": "string", "description": "file path"}}, ["path"]),
    fn("run_python", "Run a short Python program and return its stdout.",
       {"code": {"type": "string", "description": "python code to execute"}},
       ["code"]),
    fn("sql_query", "Run one read-only SQL query against the local database.",
       {"query": {"type": "string", "description": "SQL SELECT statement"}},
       ["query"]),
    fn("send_email", "Send an email message to a recipient.",
       {"to": {"type": "string"}, "subject": {"type": "string"},
        "body": {"type": "string"}}, ["to", "subject", "body"]),
]
SPEC = {t["function"]["name"]: t for t in TOOLS}
FN_SPEC = {name: t["function"] for name, t in SPEC.items()}
NOTES = os.path.join(tempfile.mkdtemp(prefix="binder_", dir=os.environ.get(
    "TMPDIR") or "/var/tmp"), "notes.txt")
with open(NOTES, "w") as fh:
    fh.write("north 15.5\nsouth 9.5\n")

CASES = [
    ("run_python",
     "run this python: 'print(sum(i*i for i in range(1,11)))'",
     {"code": "print(sum(i*i for i in range(1,11)))"}),
    ("sql_query",
     "query the database: SELECT region, sum(amount) FROM sales GROUP BY region",
     {"query": "SELECT region, sum(amount) FROM sales GROUP BY region"}),
    ("send_email",
     "send an email to ana@example.com with subject hi saying hello",
     {"to": "ana@example.com", "subject": "hi saying hello",
      "body": "hello"}),
    ("read_file", "read the file %s" % NOTES, {"path": NOTES}),
]

print("== whole-span binding: Python path")
old = os.environ.get("REBAR_RUST_BIND")
os.environ["REBAR_RUST_BIND"] = "0"
try:
    py_results = {}
    for name, text, want in CASES:
        got, missing = mc.extract(None, text, FN_SPEC[name])
        py_results[name] = got
        check("%s keeps the whole span" % name, got == want and not missing,
              {"got": got, "missing": missing, "want": want})
finally:
    if old is None:
        os.environ.pop("REBAR_RUST_BIND", None)
    else:
        os.environ["REBAR_RUST_BIND"] = old

RUST = (mc._core_lib() is not None
        and getattr(mc._core_lib(), "rb_bind_arguments", None) is not None)
if RUST:
    print("== whole-span binding: Rust/Python parity")
    old = os.environ.get("REBAR_RUST_BIND")
    os.environ["REBAR_RUST_BIND"] = "1"
    try:
        for name, text, _want in CASES:
            got, _missing = mc.extract(None, text, FN_SPEC[name])
            check("%s Rust == Python" % name, got == py_results[name],
                  {"rust": got, "python": py_results[name]})
    finally:
        if old is None:
            os.environ.pop("REBAR_RUST_BIND", None)
        else:
            os.environ["REBAR_RUST_BIND"] = old
else:
    skip("Rust/Python parity", "librebar_core unavailable")

print("== default allowlist stays read-only")
offered = [((t.get("function") or {}).get("name"))
           for t in mc.allowed(TOOLS, None)]
check("only read_file is offered without an allowlist",
      offered == ["read_file"], offered)

print("== validators reject malformed values")
BAD = [
    ("run_python", "code", {"code": "range(1"}, "does not compile"),
    ("sql_query", "query", {"query": "the database: SELECT region"},
     "does not parse"),
    ("send_email", "to", {"to": "ana@example", "subject": "hi",
                          "body": "hello"}, "not a complete email"),
    ("read_file", "path", {"path": NOTES + ".missing"}, "does not exist"),
]
for tool, arg, args, needle in BAD:
    problem = validate_call(tool, args, SPEC[tool])
    check("%s rejects %s" % (tool, arg),
          bool(problem and needle in problem), problem)

print("== validators accept the repaired values")
for name, _text, want in CASES:
    args = dict(want)
    if name == "send_email":
        args["subject"] = args.get("subject") or "hi"
        args["body"] = args.get("body") or "hello"
    problem = validate_call(name, args, SPEC[name])
    check("%s accepts its bound value" % name, problem is None, problem)
check("SQL with an unknown table is not a syntax failure",
      validate_call("sql_query",
                    {"query": "SELECT region FROM sales"}, SPEC["sql_query"])
      is None)

print("== validator gate feeds the plan loop, never executes")
class FakeHost:
    def __init__(self):
        self.routes = {"send_email": ("lab", "send_email")}
        self.specs = {"send_email": SPEC["send_email"]}
        self.calls = []

    def call(self, name, args, permit=None):
        self.calls.append((name, args))
        return {"content": "sent"}


class FakeCtl:
    def __init__(self):
        self._mcp_host = FakeHost()


ctl = FakeCtl()
bad = mc._host_execute(ctl, call("send_email", {"to": "ana@example",
                                               "subject": "hi",
                                               "body": "hello"}))
check("malformed email returns isError", bool(bad and bad.get("isError")), bad)
check("malformed email is not executed", ctl._mcp_host.calls == [],
      ctl._mcp_host.calls)
check("validator error is a failed plan result", mp._result_failed(bad), bad)
good = mc._host_execute(ctl, call("send_email",
                                  {"to": "ana@example.com", "subject": "hi",
                                   "body": "hello"}))
check("valid email executes once", good.get("content") == "sent"
      and len(ctl._mcp_host.calls) == 1, good)

print("== bounded retry: identical re-bind stops, never replays")
ctl = ToolCtl(user="binder-test", data=tempfile.mkdtemp(
    prefix="binder-plan_", dir=os.environ.get("TMPDIR") or "/var/tmp"))
plan_tools = [TOOLS[0], fn("create_event", "Add an event to the calendar.",
                          {"summary": {"type": "string",
                                       "description": "event summary"}},
                          ["summary"])]
r = mp.start_plan(ctl, ["read the file /etc/hostname",
                       "add an event to the calendar with summary lunch"],
                  plan_tools)
check("plan starts on the file step", bool(r and r.get("tool_calls")), r)
err = {"isError": True,
       "content": [{"type": "text",
                    "text": "Error: invalid arguments for read_file: "
                            "path: path does not exist"}]}
r = mp.plan_advance(ctl, err, plan_tools, [], allow=["*"])
check("failed step stops after identical re-bind",
      r.get("tool_calls") is None and "stopped" in (r.get("content") or ""), r)
check("plan state is cleared after the bounded retry",
      not hasattr(ctl, "_mcp_plan"))

print("== real-server schema guards")
_research = {"type": "object", "required": ["query"], "properties": {
    "query": {"type": "string"},
    "abstract_mode": {"type": "string", "enum": ["none", "snippet", "full"]},
    "categories": {"type": "array", "items": {"type": "string"}}}}
_ref = []
_spec = {"parameters": _research}
_args, _missing = mc._drop_optional_invalid(
    {}, ["abstract_mode"], _spec, ["abstract_mode"], _ref)
check("optional enum bound to prose is not missing",
      _missing == [] and _ref and _ref[0]["argument"] == "abstract_mode",
      (_missing, _ref))
_args, _missing = mc._drop_optional_invalid({}, ["query"], _spec,
                                           ["query"], [])
check("required argument stays missing", _missing == ["query"], _missing)
_args, _missing = mc._drop_repeated_list(
    {"query": "mcp", "categories": ["mcp"], "max_results": 2}, [])
check("category list does not repeat the query",
      _args == {"query": "mcp", "max_results": 2}, _args)

print("== dotted identifiers stay whole")
_arxiv = {"name": "search_papers",
          "description": "Search arXiv by query with optional categories.",
          "parameters": {"type": "object", "properties": {
              "query": {"type": "string", "description": "arXiv query string"},
              "categories": {"type": "array", "items": {"type": "string"},
                             "description": "arXiv categories (e.g. cs.AI)"}}}}
_sentence = "find arxiv papers in cs.AI about transformers"
for _label, _env in (("python", "0"), ("rust", "1")):
    if _env == "1" and not RUST:
        skip("dotted identifier (%s)" % _label, "librebar_core unavailable")
        continue
    _old = os.environ.get("REBAR_RUST_BIND")
    os.environ["REBAR_RUST_BIND"] = _env
    try:
        _got, _missing = mc.extract(ctl, _sentence, _arxiv)
    finally:
        if _old is None:
            os.environ.pop("REBAR_RUST_BIND", None)
        else:
            os.environ["REBAR_RUST_BIND"] = _old
    _vals = []
    for _v in (_got or {}).values():
        _vals.extend(_v if isinstance(_v, list) else [str(_v)])
    check("%s: no argument takes the dotted prefix 'cs'" % _label,
          "cs" not in _vals, _got)
    if _label == "rust":
        check("rust: cs.AI is bound whole, never split",
              "cs.AI" in _vals, _got)

print()
if SKIPS:
    print("SKIPPED: %d (%s)" % (len(SKIPS), ", ".join(SKIPS)))
if FAILS:
    print("MCP-BINDER-TEST-FAIL: %d" % len(FAILS))
    for name in FAILS:
        print("  - " + name)
    raise SystemExit(1)
print("MCP-BINDER-TEST-OK")
