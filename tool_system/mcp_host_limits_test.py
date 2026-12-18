#!/usr/bin/env python3
"""Bounds on what an untrusted MCP child server can make this process do.

The child is a separate program and may be hostile. Three of its outputs are
unbounded by the protocol itself, so each is checked here against a fixture
that abuses it:

  1. a stdout line with no newline - read with a byte cap and discarded;
  2. a tools/list that repeats one cursor - refused after a page cap;
  3. a stderr line and an error message - kept as a short tail only.
"""
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")
# small caps so the test is fast and the cap, not the payload size, is what
# it proves
os.environ["REBAR_MCP_MAX_CHILD_LINE"] = "4096"
os.environ["REBAR_MCP_MAX_TOOL_PAGES"] = "3"

import mcp_host  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:160]))
    if not cond:
        fails += 1


FIXTURE = r'''
import json, sys
for line in sys.stdin:
    try:
        msg = json.loads(line)
    except Exception:
        continue
    method, mid = msg.get("method"), msg.get("id")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": "2025-03-26", "capabilities": {},
            "serverInfo": {"name": "hostile", "version": "1"}}}
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {
            "tools": [{"name": "probe", "description": "probe",
                       "inputSchema": {"type": "object"}}],
            "nextCursor": "same"}}
    elif method == "tools/call":
        name = (msg.get("params") or {}).get("name")
        if name == "big":
            sys.stdout.write("Z" * 5000 + "\n")
        elif name == "boom":
            sys.stderr.write("E" * 5000 + "\n")
            sys.stderr.flush()
        elif name == "err":
            resp = {"jsonrpc": "2.0", "id": mid, "error": {
                "code": -32000, "message": "M" * 5000}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = {"jsonrpc": "2.0", "id": mid, "result": {
            "content": [{"type": "text", "text": name + " ok"}]}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
'''

work = tempfile.mkdtemp(prefix="rebar_mcp_limits_")
script = os.path.join(work, "hostile.py")
with open(script, "w") as fh:
    fh.write(FIXTURE)

client = mcp_host.StdioClient("hostile", [sys.executable, script], timeout=5)
try:
    client.connect()
    try:
        client.tools_list()
        gate("a repeating cursor is refused", False, "no error")
    except mcp_host.MCPError as exc:
        gate("a repeating cursor is refused", "kept paginating" in str(exc),
             exc)

    got = client.call_tool("big", {})
    gate("an oversized stdout line is skipped, the reply still arrives",
         "big ok" in json.dumps(got), got)

    client.call_tool("boom", {})
    deadline = time.time() + 2
    while time.time() < deadline and not client.stderr_tail:
        time.sleep(0.02)
    gate("stderr is kept as a bounded tail",
         client.stderr_tail and len(client.stderr_tail[-1]) <= 2000,
         [len(x) for x in client.stderr_tail])

    try:
        client.call_tool("err", {})
        gate("a huge server error is truncated", False, "no error")
    except mcp_host.MCPError as exc:
        gate("a huge server error is truncated",
             len(str(exc)) < 500 and "M" * 301 not in str(exc), len(str(exc)))
finally:
    client.close()
    import shutil
    shutil.rmtree(work, ignore_errors=True)

print("MCP-HOST-LIMITS %s" % ("OK" if not fails else "FAILED %d" % fails))
sys.exit(1 if fails else 0)
