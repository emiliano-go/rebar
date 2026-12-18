#!/usr/bin/env python3
"""MCP host protocol-compatibility tests.

Hermetic fixture server exercising what a real catalog server does beyond
initialize/tools/call: cursor pagination, every tool content block type,
structuredContent-only results, string content, isError with structured
error data, server-to-client requests (ping, sampling) and list_changed /
logging notifications.
"""
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ.setdefault("REBAR_TOTEM", "0")

fails = 0


def check(name, cond, extra=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)[:300]))
    if not cond:
        fails += 1


FIXTURE = r'''
import json, sys, threading

RECORD = sys.argv[1]
lock = threading.Lock()


def record(kind, value):
    with lock:
        with open(RECORD, "a") as fh:
            fh.write(json.dumps({"kind": kind, "value": value}) + "\n")


def reply(obj):
    with lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()


PAGE1 = [
    {"name": "image_tool", "description": "Return an image",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "echo", "description": "Echo",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}},
]
PAGE2 = [
    {"name": "resource_tool", "description": "Return an embedded resource",
     "inputSchema": {"type": "object"}},
    {"name": "link_tool", "description": "Return a resource link",
     "inputSchema": {"type": "object"}},
    {"name": "audio_tool", "description": "Return audio",
     "inputSchema": {"type": "object"}},
    {"name": "weird_tool", "description": "Return an unknown block",
     "inputSchema": {"type": "object"}},
    {"name": "error_tool", "description": "Fail",
     "inputSchema": {"type": "object"}},
    {"name": "strcontent_tool", "description": "String content",
     "inputSchema": {"type": "object"}},
    {"name": "structured_only_tool", "description": "No content blocks",
     "inputSchema": {"type": "object"}},
]


def call(mid, name):
    if name == "image_tool":
        res = {"content": [{"type": "text", "text": "here"},
                           {"type": "image", "mimeType": "image/png",
                            "data": "iVBORw0KGgo" + "A" * 400}]}
    elif name == "resource_tool":
        res = {"content": [{"type": "resource", "resource": {
            "uri": "demo://r/1", "mimeType": "text/plain", "text": "resource body"}}]}
    elif name == "link_tool":
        res = {"content": [{"type": "resource_link", "name": "Blob 1",
                            "uri": "demo://r/blob/1", "mimeType": "application/octet-stream"}]}
    elif name == "audio_tool":
        res = {"content": [{"type": "audio", "mimeType": "audio/wav",
                            "data": "UklGR" + "B" * 200}]}
    elif name == "weird_tool":
        res = {"content": [{"type": "future_block", "mimeType": "x/y",
                            "data": "secretpayload", "note": "keep me"}]}
    elif name == "error_tool":
        res = {"content": [{"type": "text", "text": "bad input: a must be > 0"}],
               "structuredContent": {"code": "EINVAL", "field": "a"},
               "isError": True}
    elif name == "strcontent_tool":
        res = {"content": "plain string content"}
    elif name == "structured_only_tool":
        res = {"structuredContent": {"answer": 42}}
    else:
        res = {"content": [{"type": "text", "text": "ok"}]}
    return {"jsonrpc": "2.0", "id": mid, "result": res}


for line in sys.stdin:
    try:
        msg = json.loads(line)
    except Exception:
        continue
    method, mid = msg.get("method"), msg.get("id")
    if method is None:
        # A response to one of the server's own requests.
        record("response", {"id": mid, "msg": msg})
        continue
    if method == "initialize":
        record("initialize", msg.get("params"))
        reply({"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": (msg.get("params") or {}).get("protocolVersion"),
            "capabilities": {"tools": {"listChanged": True}},
            "serverInfo": {"name": "compat-fixture", "version": "1"}}})
    elif method == "notifications/initialized":
        reply({"jsonrpc": "2.0", "id": "srv-ping", "method": "ping"})
        reply({"jsonrpc": "2.0", "id": "srv-sample",
               "method": "sampling/createMessage",
               "params": {"messages": [], "maxTokens": 8}})
        reply({"jsonrpc": "2.0", "method": "notifications/message",
               "params": {"level": "info", "logger": "fixture",
                          "data": "hello log"}})
        reply({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
    elif method == "tools/list":
        cursor = (msg.get("params") or {}).get("cursor")
        if cursor == "page2":
            reply({"jsonrpc": "2.0", "id": mid,
                   "result": {"tools": PAGE2}})
        else:
            reply({"jsonrpc": "2.0", "id": mid,
                   "result": {"tools": PAGE1, "nextCursor": "page2"}})
    elif method == "tools/call":
        p = msg.get("params") or {}
        reply(call(mid, p.get("name")))
'''


import mcp_host  # noqa: E402

_tmp = tempfile.mkdtemp()
_fixture = os.path.join(_tmp, "fixture_server.py")
_records = os.path.join(_tmp, "records.jsonl")
with open(_fixture, "w") as fh:
    fh.write(FIXTURE)
_pins = os.path.join(_tmp, "pins.json")

h = mcp_host.Host([{"name": "fix",
                    "command": [sys.executable, _fixture, _records]}],
                  pins_path=_pins, timeout=10)
h.connect_all()
client = h.clients["fix"]
try:
    names = sorted(h.specs)
    check("pagination collects every tools/list page",
          "resource_tool" in names and "structured_only_tool" in names
          and len(names) == 9, names)
    check("client offers the latest implemented protocol",
          client.protocol_version == "2025-06-18",
          client.protocol_version)

    r = h.call("image_tool", {})
    check("image block is described, not pasted",
          "[image image/png" in r["content"] and "iVBORw0KGgo" not in r["content"],
          r["content"][:200])
    r = h.call("resource_tool", {})
    check("embedded resource text is kept",
          "resource body" in r["content"] and "demo://r/1" in r["content"],
          r["content"])
    r = h.call("link_tool", {})
    check("resource_link is rendered",
          "resource_link" in r["content"] and "demo://r/blob/1" in r["content"],
          r["content"])
    r = h.call("audio_tool", {})
    check("audio block is described, not pasted",
          "[audio audio/wav" in r["content"] and "UklGR" not in r["content"],
          r["content"])
    r = h.call("weird_tool", {})
    check("unknown block keeps metadata and drops payload",
          "keep me" in r["content"] and "secretpayload" not in r["content"],
          r["content"])
    r = h.call("error_tool", {})
    check("isError keeps the readable error text",
          r["isError"] is True and "bad input" in r["content"]
          and r["structuredContent"] == {"code": "EINVAL", "field": "a"}, r)
    r = h.call("strcontent_tool", {})
    check("string content is passed through",
          r["content"] == "plain string content", r)
    r = h.call("structured_only_tool", {})
    check("structuredContent-only result yields JSON text",
          json.loads(r["content"]) == {"answer": 42}
          and r["structuredContent"] == {"answer": 42}, r)

    deadline = time.time() + 5
    records = []
    while time.time() < deadline:
        if os.path.exists(_records):
            with open(_records) as fh:
                records = [json.loads(x) for x in fh if x.strip()]
        if any(x["kind"] == "response" for x in records):
            break
        time.sleep(0.05)
    responses = {}
    for rec in records:
        if rec["kind"] == "initialize":
            check("initialize offers 2025-06-18",
                  rec["value"].get("protocolVersion") == "2025-06-18",
                  rec["value"])
        if rec["kind"] == "response":
            responses[rec["value"]["id"]] = rec["value"]["msg"]
    check("server ping is answered",
          responses.get("srv-ping", {}).get("result") == {},
          responses.get("srv-ping"))
    check("unsupported sampling request gets an explicit error",
          (responses.get("srv-sample", {}).get("error") or {}).get("code")
          == -32601, responses.get("srv-sample"))
    check("list_changed notification is recorded",
          client.list_changed == ["tools"], client.list_changed)
    check("logging notification is recorded",
          any(x.get("data") == "hello log" for x in client.log_tail),
          client.log_tail)
finally:
    proc = client.proc
    h.close()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    check("close reaps the child process", proc.poll() is not None,
          proc.poll())

print("%d fail(s)" % fails)
sys.exit(1 if fails else 0)
