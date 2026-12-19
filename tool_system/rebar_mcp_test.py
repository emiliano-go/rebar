"""rebar_mcp.py protocol test: the server the harness will connect to.

Isolated data root + totem project; talks real JSON-RPC over stdio.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = tempfile.mkdtemp(prefix="rebar_mcp_")
sys.path.insert(0, HERE)
from totem_client import TotemClient  # noqa: E402

ok = True


def check(name, cond, note=""):
    global ok
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:120]))
    ok = ok and bool(cond)


ENV = dict(os.environ)
ENV["REBAR_DATA_ROOT"] = os.path.join(ROOT, "data")
ENV["REBAR_TOTEM_PROJECT"] = ROOT
# The memory mirror is this suite's subject, so it says the mirror is on rather
# than inheriting the caller's answer. An evidence runner keeps totem off for
# every suite so no run writes to the owner's store; this suite inherited that
# switch, found the thing it measures disabled, and reported four failures. Its
# project is a scratch root, so nothing here touches real memory.
ENV["REBAR_TOTEM"] = "1"

p = subprocess.Popen([sys.executable, os.path.join(HERE, "rebar_mcp.py")],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE, text=True, bufsize=1, env=ENV)

_id = [0]


def send(method, params=None, notify=False):
    msg = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        msg["params"] = params
    if not notify:
        _id[0] += 1
        msg["id"] = _id[0]
    p.stdin.write(json.dumps(msg) + "\n")
    p.stdin.flush()
    if notify:
        return None
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("server closed")
        res = json.loads(line)
        if res.get("id") == _id[0]:
            return res


def tool(name, args):
    res = send("tools/call", {"name": name, "arguments": args})
    r = res.get("result", {})
    try:
        return json.loads(r["content"][0]["text"])
    except Exception:
        return r


try:
    # M1 handshake + catalog
    r = send("initialize", {"protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "clientInfo": {"name": "t", "version": "0"}})
    check("M1 initialize", "rebar" in json.dumps(r.get("result", {})), "")
    send("notifications/initialized", notify=True)
    r = send("tools/list")
    names = [t["name"] for t in r["result"]["tools"]]
    check("M1 tools/list", "rebar_handle" in names and "rebar_status" in names,
          str(names))
    r = tool("rebar_reconcile", {"user": "recon", "tool": "shopping",
                                 "goal": [{"item": "milk", "qty": 1}],
                                 "confirm": True})
    check("M1 reconcile creates a verified goal",
          r.get("status") == "done" and r.get("verified") is True
          and r.get("count") == 1, r)

    # M2 small talk through MCP
    r = tool("rebar_handle", {"text": "Hi"})
    check("M2 smalltalk", r.get("status") == "smalltalk", r.get("status"))

    # M3 teach as emiliano (mirrored to isolated totem)
    r = tool("rebar_handle", {"text": "Remember that my office wifi is net7",
                             "user": "emiliano"})
    check("M3 teach", r.get("status") == "done", r.get("status"))
    check("M3 totem mirrored", bool(r.get("record", {}).get("totem_id")), "")

    # M4 query back
    r = tool("rebar_handle", {"text": "What is my office wifi",
                             "user": "emiliano"})
    vals = [x.get("value") for x in r.get("records", [])]
    check("M4 query net7", "net7" in vals, str(vals)[:80])

    # M5 supersede through the gate
    r = tool("rebar_handle", {"text": "Remember that my office wifi is net9",
                             "user": "emiliano"})
    check("M5 pending", r.get("status") == "pending_confirm", r.get("status"))
    r = tool("rebar_handle", {"text": "confirm", "user": "emiliano"})
    check("M5 confirmed", r.get("status") == "done", r.get("status"))

    # M6 totem has the new value
    tc = TotemClient(project=ROOT)
    tc._call("totem_init_tool", {"project": ROOT})
    hits = tc.memory_search("wifi", tags=["rebar", "fact", "user:emiliano"],
                            require_all_tags=True)
    blob = json.dumps(hits)
    check("M6 totem updated to net9", "net9" in blob and "net7" not in blob,
          blob[:80])

    # M7 user isolation through MCP
    r = tool("rebar_handle", {"text": "What is my office wifi",
                             "user": "bob"})
    check("M7 bob isolated", r.get("status") == "abstain", r.get("status"))

    # M8 status
    r = tool("rebar_status", {})
    check("M8 status", r.get("totem") is True and r.get("tools", 0) >= 15,
          json.dumps(r)[:100])

    # M9 pipelines are created and managed from one MCP call
    r = tool("rebar_pipeline", {"operation": "templates"})
    check("M9 templates over MCP",
          {t["name"] for t in r.get("templates") or []}
          >= {"chain", "create_then_verify", "daily_query"}, r)
    r = tool("rebar_pipeline", {
        "operation": "create", "template": "daily_query",
        "params": {"tool": "shopping", "at": "07:30"}, "name": "mcp-check"})
    check("M10 create over MCP",
          r.get("ok") is True and r["pipeline"]["name"] == "mcp-check"
          and r["pipeline"]["schedule"]["at"] == "07:30", r)
    r = tool("rebar_pipeline", {"operation": "preview", "request":
                                "add milk to shopping"})
    check("M11 preview over MCP", r.get("ok") and r.get("dry_run"), r)
    r = tool("rebar_pipeline", {"operation": "delete", "name": "mcp-check"})
    check("M12 delete over MCP", r.get("deleted") is True, r)

    # M13-M15 code verification over MCP: generate tests, verify the code,
    # and let a hidden-style test reject an edit that breaks it.
    r = tool("rebar_test_code", {
        "operation": "generate",
        "code": "def add(a, b):\n    return a + b\n",
        "filename": "mathbox.py"})
    check("M13 generate tests over MCP",
          r.get("module") == "mathbox"
          and "test_codeverify_generated.py" in (r.get("tests") or {}),
          json.dumps(r)[:140])
    r = tool("rebar_test_code", {
        "operation": "verify",
        "code": "def add(a, b):\n    return a + b\n",
        "filename": "mathbox.py", "coverage": False})
    check("M14 verify code over MCP",
          r.get("ok") is True and r.get("verdict") == "pass",
          json.dumps(r)[:140])
    r = tool("rebar_test_code", {
        "operation": "check_patch",
        "files": {"m.py": "def add(a, b):\n    return a + b\n"},
        "patched": {"m.py": "def add(a, b):\n    return a - b\n"},
        "hidden_tests": {"test_h.py":
                         "import m\n\ndef test_add():\n"
                         "    assert m.add(2, 3) == 5\n"}})
    check("M15 check_patch rejects a broken edit",
          r.get("verdict") == "reject", json.dumps(r)[:160])

    p.stdin.close()
    p.terminate()
    tc.close()
    print("REBARMCP-%s" % ("DONE" if ok else "FAIL"))
    sys.exit(0 if ok else 1)
finally:
    shutil.rmtree(ROOT, ignore_errors=True)
