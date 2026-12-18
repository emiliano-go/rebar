#!/usr/bin/env python3
"""A request's required privilege follows what it does, not its exact name.

The action table used to match whole strings ("delete", "create"), so a
compound action such as tasks_delete or a mutation flagged with an unlisted
verb (save, connect, receive) was classified as a read and a read-only
profile could authorise it.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from core_py import rebar_access as ra  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:140]))
    if not cond:
        fails += 1


def priv(**req):
    return ra.required_privilege(req)


gate("plain query is read", priv(tool="shopping", action="query") == "read")
gate("create is local_write",
     priv(tool="shopping", action="create") == "local_write")
gate("a compound delete is destructive",
     priv(tool="tasks", action="tasks_delete") == "destructive")
gate("forget_learning is destructive",
     priv(tool="learn", action="forget_learning") == "destructive")
gate("save is local_write even without the mutation flag",
     priv(tool="docs", action="save") == "local_write")
gate("connect is local_write", priv(tool="databases", action="connect")
     == "local_write")
gate("an unlisted mutating action is local_write",
     priv(tool="x", action="frobnicate", mutation=True) == "local_write")
gate("admin kind is administrative",
     priv(kind="admin", tool="admin", action="whatever") == "administrative")
gate("unregister is administrative",
     priv(tool="admin", action="unregister_tool") == "administrative")

cap = ra.CapabilityPolicy(specs={
    "probe": {"capability": {"privileges": ["read"]}}})
ok, _ = cap.allowed("u", {"kind": "tool", "tool": "probe", "action": "save",
                          "mutation": True})
gate("a read-only spec cannot save", ok is False)
ok, _ = cap.allowed("u", {"kind": "tool", "tool": "probe", "action": "query"})
gate("a read-only spec can query", ok is True)
cap2 = ra.CapabilityPolicy(specs={
    "probe": {"capability": {"privileges": ["read", "local_write"]}}})
ok, _ = cap2.allowed("u", {"kind": "tool", "tool": "probe", "action": "save",
                           "mutation": True})
gate("a local_write spec can save", ok is True)

print("ACCESS-PRIVILEGE %s" % ("OK" if not fails else "FAILED %d" % fails))
sys.exit(1 if fails else 0)
