#!/usr/bin/env python3
"""MCP host layer tests (roadmap Phase 4): stdio JSON-RPC client,
multi-server catalogue merge, pin deltas, per-server allow policy,
and turn() execution through the host. Hermetic: the fixture server
is a temp script spawned per test."""
import json
import os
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
  {"name": "text_echo", "description": "Echo text back unchanged",
   "inputSchema": {"type": "object", "properties": {
       "text": {"type": "string", "description": "text to echo"}},
       "required": ["text"]}},
  {"name": "fail_tool", "description": "Always report an error",
   "inputSchema": {"type": "object", "properties": {}}},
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
        elif name == "text_echo":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": str(args.get("text", ""))}]}}
        elif name == "fail_tool":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": "boom"}],
                "isError": True}}
        else:
            resp = {"jsonrpc": "2.0", "id": mid,
                    "error": {"code": -32601, "message": "unknown tool"}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
'''

import mcp_host  # noqa: E402

_tmp = tempfile.mkdtemp()
_fixture = os.path.join(_tmp, "fixture_server.py")
with open(_fixture, "w") as fh:
    fh.write(FIXTURE)
_pins = os.path.join(_tmp, "pins.json")


def _host(allow=None):
    cfg = {"name": "fix", "command": [sys.executable, _fixture]}
    if allow is not None:
        cfg["allow"] = allow
    h = mcp_host.Host([cfg], pins_path=_pins)
    h.connect_all()
    return h


h = _host()
try:
    names = sorted(h.specs)
    check("catalogue lists fixture tools",
          names == ["add_numbers", "fail_tool", "text_echo"], names)
    check("pin delta reports additions on first connect",
          sorted(h.last_delta["added"]) == names, h.last_delta)
    r = h.call("add_numbers", {"a": 3, "b": 4})
    check("call returns structuredContent verbatim",
          r["structuredContent"] == {"sum": 7} and r["content"] == "7"
          and not r["isError"], r)
    r = h.call("fail_tool", {})
    check("isError surfaced as failed result", r["isError"] is True
          and r["content"] == "boom", r)
finally:
    h.close()

h2 = _host()
try:
    check("second connect pin delta empty",
          h2.last_delta == {"added": [], "removed": [], "changed": []},
          h2.last_delta)
finally:
    h2.close()

h3 = _host(allow=["add_numbers"])
try:
    check("per-server allow policy filters catalogue",
          sorted(h3.specs) == ["add_numbers"], sorted(h3.specs))
finally:
    h3.close()

# turn() executes host-routed calls in-process (no harness round trip)
import mcp_client as mc  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

ctl = ToolCtl(user="hosttest", data=tempfile.mkdtemp())
h4 = _host()
ctl._mcp_host = h4
try:
    got = mc.turn(ctl, "add numbers 3 and 4", [], [], allow=["*"])
    content = (got or {}).get("content") or ""
    check("turn executes via host and preserves structured result",
          not ((got or {}).get("tool_calls"))
          and "7" in content
          and "Executed via MCP host" in ((got or {}).get("trace") or ""),
          got)
finally:
    h4.close()

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
