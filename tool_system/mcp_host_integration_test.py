#!/usr/bin/env python3
"""MCP host integration: real external servers when present, stubs always.

The hermetic half spawns a fixture stdio server and drives the full path a
turn takes - mcp_host.Host catalogue -> mcp_client.discover -> argument
binding - so a regression in any of the three is caught offline. The
fixture deliberately carries JSON Schema shapes real servers emit: a
`"type": ["boolean", "string"]` parameter and a tool whose description uses
ordinary prose words that the risk screen also reads as verbs.

The real half connects to the official filesystem reference server through
mcp_host and reads a file. It is skipped, never failed, when the server is
not available: point REBAR_TEST_FILESYSTEM_MCP at the `mcp-server-filesystem`
entry point (or at its JS file) to run it. No network is required.
"""
import json
import os
import shlex
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ.setdefault("REBAR_TOTEM", "0")

fails = 0


def check(name, cond, extra=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)[:200]))
    if not cond:
        fails += 1


FIXTURE = r'''
import json, sys
TOOLS = [
  {"name": "add_numbers", "description": "Add two numbers and return the sum",
   "inputSchema": {"type": "object", "properties": {
       "a": {"type": "integer", "description": "first operand"},
       "b": {"type": "integer", "description": "second operand"}},
       "required": ["a", "b"]}},
  {"name": "think_flag", "description": "Think about a problem step by step",
   "inputSchema": {"type": "object", "properties": {
       "flag": {"type": ["boolean", "string"], "description": "a flag"},
       "note": {"type": "string", "description": "a note"}},
       "required": ["flag"]}},
  {"name": "read_note", "description": "Read a note by name",
   "inputSchema": {"type": "object", "properties": {
       "name": {"type": "string", "description": "note name"}},
       "required": ["name"]}},
]
for line in sys.stdin:
    try:
        msg = json.loads(line)
    except Exception:
        continue
    method, mid = msg.get("method"), msg.get("id")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": "2025-03-26", "capabilities": {},
            "serverInfo": {"name": "fixture", "version": "1"}}}
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    elif method == "tools/call":
        p = msg.get("params") or {}
        name, args = p.get("name"), p.get("arguments") or {}
        if name == "add_numbers":
            total = int(args.get("a", 0)) + int(args.get("b", 0))
            resp = {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": str(total)}],
                "structuredContent": {"sum": total}}}
        elif name == "think_flag":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": "thought"}]}}
        else:
            resp = {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text",
                             "text": "note %s" % args.get("name", "")}]}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
'''


def _fixture_host(root, pins):
    import mcp_host
    script = os.path.join(root, "fixture_server.py")
    with open(script, "w") as fh:
        fh.write(FIXTURE)
    host = mcp_host.Host(
        [{"name": "fix", "command": [sys.executable, script]}],
        pins_path=pins)
    host.connect_all()
    return host


def stub_half():
    import mcp_client as mc
    import mcp_host

    root = tempfile.mkdtemp(prefix="mcp-host-int-")
    pins = os.path.join(root, "pins.json")
    host = _fixture_host(root, pins)
    try:
        names = sorted(host.specs)
        check("stub server catalogue merges its tools",
              names == ["add_numbers", "read_note", "think_flag"], names)
        check("first connect reports every tool as an addition",
              sorted(host.last_delta["added"]) == names, host.last_delta)
        # A JSON Schema `type` may be a list.  The catalogue tokeniser used to
        # hand it straight to a regex and the whole MCP turn died.
        ranked, delta = mc.discover("add numbers 3 and 4", host.catalogue())
        check("list-typed schema does not crash discovery",
              bool(ranked) and ranked[0][2] == "add_numbers",
              ranked[:2])
        # Two numeric parameters must take two different numbers.
        f = host.specs["add_numbers"]["function"]
        args, missing = mc._extract_python(None, "add numbers 3 and 4", f)
        check("two numeric arguments bind two distinct numbers",
              args == {"a": 3, "b": 4} and not missing, (args, missing))
        r = host.call("add_numbers", {"a": 3, "b": 4})
        check("host call returns structuredContent verbatim",
              r["structuredContent"] == {"sum": 7} and r["content"] == "7", r)
    finally:
        host.close()

    again = _fixture_host(root, pins)
    try:
        check("second connect has an empty pin delta",
              again.last_delta == {"added": [], "removed": [], "changed": []},
              again.last_delta)
    finally:
        again.close()

    with open(pins) as fh:
        stale = json.load(fh)
    stale["read_note"] = "stale-fingerprint"
    with open(pins, "w") as fh:
        json.dump(stale, fh)
    h = mcp_host.Host(
        [{"name": "fix",
          "command": [sys.executable, os.path.join(root, "fixture_server.py")]}],
        pins_path=pins)
    raised = False
    try:
        h.connect_all()
    except Exception:
        raised = True
    finally:
        h.close()
    check("a changed tool definition is refused, not re-pinned", raised)

    class _StubCtl:
        data = root

        def _settings_load(self):
            return {"mcp_servers": [{
                "name": "fix",
                "command": [sys.executable,
                            os.path.join(root, "fixture_server.py")]}]}

    # _host_for keeps its pins beside the controller's data root.
    with open(os.path.join(root, "mcp_pins.json"), "w") as fh:
        json.dump({"read_note": "stale-fingerprint"}, fh)
    stub = _StubCtl()
    got = mc._host_for(stub)
    check("a refused pin is reported instead of silently hiding tools",
          got is None
          and "changed" in (getattr(stub, "_mcp_host_error", "") or ""),
          (got, getattr(stub, "_mcp_host_error", None)))


def real_half():
    """Drive the official filesystem server through mcp_host when present."""
    import mcp_host

    entry = os.environ.get("REBAR_TEST_FILESYSTEM_MCP", "").strip()
    if not entry:
        print("skip real filesystem MCP server: set REBAR_TEST_FILESYSTEM_MCP "
              "to mcp-server-filesystem (no network needed)")
        return
    root = tempfile.mkdtemp(prefix="mcp-fs-root-")
    with open(os.path.join(root, "hello.txt"), "w") as fh:
        fh.write("hello from a real MCP server\n")
    cmd = shlex.split(entry)
    if cmd and cmd[0].endswith(".js"):
        cmd = ["node"] + cmd
    host = mcp_host.Host(
        [{"name": "filesystem", "command": cmd + [root],
          "allow": ["read_*", "list_*", "search_*", "get_*"]}],
        pins_path=os.path.join(root, "pins.json"), timeout=60)
    try:
        host.connect_all()
        check("real filesystem server connects",
              "filesystem" in host.clients and not host.errors, host.errors)
        r = host.call("read_text_file", {"path": os.path.join(root,
                                                              "hello.txt")})
        check("real filesystem read returns the file",
              "hello from a real MCP server" in (r["content"] or ""), r)
        r = host.call("list_directory", {"path": root})
        check("real filesystem list names the file",
              "hello.txt" in (r["content"] or ""), r)
    finally:
        host.close()


stub_half()
real_half()
print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
