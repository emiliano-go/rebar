#!/usr/bin/env python3
"""MCP host layer tests (roadmap Phase 4): stdio JSON-RPC client,
multi-server catalogue merge, pin deltas, per-server allow policy,
and turn() execution through the host. Hermetic: the fixture server
is a temp script spawned per test."""
import os
import sys
import tempfile
import threading
import time
import json
import subprocess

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
import json, sys, threading, time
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
  {"name": "slow_echo", "description": "Echo text after a delay",
   "inputSchema": {"type": "object", "properties": {
       "text": {"type": "string", "description": "text to echo"},
       "delay": {"type": "number", "description": "seconds to wait"}},
       "required": ["text"]}},
  {"name": "fail_tool", "description": "Always report an error",
   "inputSchema": {"type": "object", "properties": {}}},
  {"name": "unicode_echo", "description": "Echo text as raw UTF-8 bytes",
   "inputSchema": {"type": "object", "properties": {
       "text": {"type": "string", "description": "text to echo"}},
       "required": ["text"]}},
]
write_lock = threading.Lock()


def reply(resp):
    with write_lock:
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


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
        elif name == "slow_echo":
            text = str(args.get("text", ""))
            delay = float(args.get("delay", 0.3))

            def work(mid=mid, text=text, delay=delay):
                time.sleep(delay)
                reply({"jsonrpc": "2.0", "id": mid, "result": {
                    "content": [{"type": "text", "text": text}],
                    "structuredContent": {"text": text}}})

            threading.Thread(target=work, daemon=True).start()
            continue
        elif name == "unicode_echo":
            text = str(args.get("text", ""))
            payload = json.dumps({"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": text}]}},
                ensure_ascii=False) + "\n"
            sys.stdout.buffer.write(payload.encode("utf-8"))
            sys.stdout.buffer.flush()
            continue
        elif name == "fail_tool":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": "boom"}],
                "isError": True}}
        else:
            resp = {"jsonrpc": "2.0", "id": mid,
                    "error": {"code": -32601, "message": "unknown tool"}}
    else:
        continue
    reply(resp)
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
          names == ["add_numbers", "fail_tool", "slow_echo", "text_echo",
                    "unicode_echo"],
          names)
    check("pin delta reports additions on first connect",
          sorted(h.last_delta["added"]) == names, h.last_delta)
    r = h.call("add_numbers", {"a": 3, "b": 4})
    check("call returns structuredContent verbatim",
          r["structuredContent"] == {"sum": 7} and r["content"] == "7"
          and not r["isError"], r)
    r = h.call("fail_tool", {})
    check("isError surfaced as failed result", r["isError"] is True
          and r["content"] == "boom", r)
    denied = False
    try:
        h.call("text_echo", {"text": "x"}, permit=lambda fn: False)
    except mcp_host.MCPError:
        denied = True
    check("call-time permit rejects a previously catalogued tool", denied)
    h.configs[0]["allow"] = ["add_numbers"]
    denied = False
    try:
        h.call("text_echo", {"text": "x"})
    except mcp_host.MCPError:
        denied = True
    finally:
        h.configs[0].pop("allow", None)
    check("call-time server allow rejects after catalogue build", denied)
    # Two requests must overlap on one server, and each reply must land on
    # the request that asked for it.  The old unlocked write could interleave
    # JSON lines under this load.
    results = {}

    def slow_call(key, delay):
        results[key] = h.call("slow_echo", {"text": "reply-%d" % key,
                                             "delay": delay})

    started = time.monotonic()
    threads = [
        threading.Thread(target=slow_call, args=(i, 0.35))
        for i in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2.0)
    elapsed = time.monotonic() - started
    check("concurrent host calls overlap on one stdio server",
          elapsed < 0.9, elapsed)
    check("concurrent replies keep their request ids",
          all(results.get(i, {}).get("content") == "reply-%d" % i
              for i in range(4)), results)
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
    calls = [
        {"id": "call_slow_%d" % i, "type": "function",
         "function": {"name": "slow_echo",
                      "arguments": json.dumps(
                          {"text": "parallel-%d" % i, "delay": 0.35})}}
        for i in range(2)
    ]
    started = time.monotonic()
    got = mc._host_drive(
        ctl, {"content": "", "tool_calls": calls, "trace": ""},
        [], [], allow=["*"])
    elapsed = time.monotonic() - started
    body = (got or {}).get("content") or ""
    check("host drive executes a batch concurrently in order",
          elapsed < 0.9
          and body.find('parallel-0') < body.find('parallel-1')
          and body.find('parallel-0') >= 0
          and "in parallel" in ((got or {}).get("trace") or ""),
          (elapsed, got))
finally:
    h4.close()

# --- changed MCP tool definitions are refused, not silently re-pinned -----
with open(_pins) as fh:
    stale = json.load(fh)
stale["text_echo"] = "stale-fingerprint"
with open(_pins, "w") as fh:
    json.dump(stale, fh)
h5 = mcp_host.Host([
    {"name": "fix", "command": [sys.executable, _fixture], "allow": ["*"]}
], pins_path=_pins)
raised = False
try:
    h5.connect_all()
except mcp_host.MCPError:
    raised = True
finally:
    h5.close()
check("changed pin refuses the catalogue instead of re-saving it",
      raised is True)

# --- the stdio transport is UTF-8 whatever the parent locale says ---------
# A JSON-RPC line is UTF-8 on the wire (MCP spec). Decoding it with the
# locale encoding turns any non-ASCII tool result into a dead reader thread
# and a misleading timeout, so this probe runs under an ASCII locale.
_PROBE = r'''
import sys
sys.path.insert(0, %r)
from mcp_host import Host
h = Host([{"name": "fix", "command": [sys.executable, %r]}],
         pins_path=%r, timeout=10)
try:
    h.connect_all()
    r = h.call("unicode_echo", {"text": "caf\u00e9 \U0001f680"})
    sys.stdout.buffer.write(("GOT:" + r["content"] + "\n").encode("utf-8"))
finally:
    h.close()
'''
_env = dict(os.environ)
_env.update({"LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0",
             "PYTHONCOERCECLOCALE": "0", "REBAR_TOTEM": "0"})
_probe = subprocess.run(
    [sys.executable, "-c", _PROBE % (HERE, _fixture,
                                    os.path.join(_tmp, "utf8-pins.json"))],
    capture_output=True, env=_env, timeout=60)
check("non-ASCII tool output survives an ASCII parent locale",
      _probe.returncode == 0
      and "GOT:caf\u00e9 \U0001f680" in _probe.stdout.decode("utf-8", "replace"),
      (_probe.returncode, _probe.stdout[-300:], _probe.stderr[-300:]))


# --- closed / duplicate configuration -------------------------------------
h = mcp_host.Host([{"name": "fix", "command": [sys.executable, _fixture]}],
                  pins_path=None)
h.connect_all()
h.close()
try:
    h.call("add_numbers", {"a": 1, "b": 2})
    closed_err = None
except Exception as e:  # noqa: BLE001 - the type is what is under test
    closed_err = e
check("call after close raises MCPError, not KeyError",
      isinstance(closed_err, mcp_host.MCPError)
      and not isinstance(closed_err, KeyError), repr(closed_err))

def _children():
    out = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            stat = open("/proc/%s/stat" % entry).read()
            if int(stat.rsplit(")", 1)[1].split()[1]) == os.getpid():
                out.append(int(entry))
        except Exception:
            pass
    return out

_before = set(_children())
_dup = mcp_host.Host([{"name": "same", "command": [sys.executable, _fixture]},
                      {"name": "same", "command": [sys.executable, _fixture]}])
try:
    _dup.connect_all()
    dup_err = None
except Exception as e:  # noqa: BLE001
    dup_err = e
check("duplicate server names are refused before spawn",
      isinstance(dup_err, mcp_host.MCPError) and "duplicate" in str(dup_err),
      repr(dup_err))
time.sleep(0.2)
check("duplicate configuration spawns no child",
      not (set(_children()) - _before), set(_children()) - _before)
_dup.close()

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
