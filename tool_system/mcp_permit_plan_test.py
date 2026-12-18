#!/usr/bin/env python3
"""A multi-step plan stays inside the active MCP access profile.

The first plan step is filtered by the profile when it is proposed. A later
step is re-bound from the catalogue, so the same filter has to be threaded
through the advance or the profile only guards step one.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("REBAR_TOTEM", "0")

import mcp_plan as mp  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:160]))
    if not cond:
        fails += 1


def fn(name, desc, props, required=()):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props,
                       "required": list(required)}}}


TOOLS = [
    fn("filesystem_read_file", "Read a file from disk and return its text.",
       {"path": {"type": "string", "description": "path to the file"}}, ["path"]),
    fn("filesystem_delete_file", "Delete a file from disk.",
       {"path": {"type": "string", "description": "path to the file"}}, ["path"]),
]
OK = {"content": [{"type": "text", "text": "body"}]}


def plan():
    ctl = ToolCtl(user="permit-plan", data=tempfile.mkdtemp(prefix="plan_perm_"))
    return ctl, mp.start_plan(
        ctl, ["read the file /etc/hostname",
              "delete the file /etc/hostname"], TOOLS)


ctl, first = plan()
gate("first step is the read", first.get("tool_calls")
     and first["tool_calls"][0]["function"]["name"] == "filesystem_read_file",
     first)

# the instrument can fail: with no profile the second step is the delete
ctl_open, _ = plan()
open_next = mp.plan_advance(ctl_open, OK, TOOLS, [], allow=["*"])
gate("without a permit the delete is reachable (instrument can fail)",
     open_next.get("tool_calls")
     and open_next["tool_calls"][0]["function"]["name"]
     == "filesystem_delete_file", open_next)

# with the profile, the delete is filtered out of the re-bind
ctl_deny, _ = plan()
denied = mp.plan_advance(
    ctl_deny, OK, TOOLS, [], allow=["*"],
    permit=lambda f: f["name"] != "filesystem_delete_file")
calls = denied.get("tool_calls") or []
gate("the permit is applied when a later step is re-bound",
     all(c["function"]["name"] != "filesystem_delete_file" for c in calls),
     denied)

print("MCP-PERMIT-PLAN %s" % ("OK" if not fails else "FAILED %d" % fails))
sys.exit(1 if fails else 0)
