#!/usr/bin/env python3
"""A path-bearing capability needs a root, and the root is resolved safely.

RulePolicy used to decide capabilities by name only: a policy that allowed
docs:* also allowed it to read /etc. This suite pins the filesystem half -
deny by default with no root, realpath containment (so a symlink cannot walk
out), per-user override, and the spec round trip that carries the roots to the
tool server process.
"""
import json
import os
import sqlite3
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from core_py import rebar_access as ra  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:150]))
    if not cond:
        fails += 1


work = tempfile.mkdtemp(prefix="rebar_path_policy_")
inside = os.path.join(work, "inside")
outside = os.path.join(work, "outside")
os.makedirs(inside)
os.makedirs(outside)
with open(os.path.join(inside, "ok.txt"), "w") as fh:
    fh.write("ok")
with open(os.path.join(outside, "secret.txt"), "w") as fh:
    fh.write("secret")
link = os.path.join(inside, "link.txt")
try:
    os.symlink(os.path.join(outside, "secret.txt"), link)
except OSError:
    link = None

try:
    # no root at all: a path request is denied, even with an allow rule
    p = ra.RulePolicy({"*": {"allow": ["docs:*"]}})
    ok, note = p.allowed("alice", {"kind": "docs", "tool": "docs",
                                  "action": "ingest", "path": inside})
    gate("a path capability with no root is denied", ok is False, note)
    gate("the note names the missing root", "root" in str(note).lower(), note)
    ok, _ = p.allowed("alice", {"kind": "docs", "tool": "docs",
                               "action": "ingest"})
    gate("a request without a path is unaffected", ok is True)

    # a root grants its subtree only
    p = ra.RulePolicy({"alice": {"allow": ["docs:*"], "paths": [inside]}})
    ok, _ = p.allowed("alice", {"kind": "docs", "tool": "docs",
                               "action": "ingest",
                               "path": os.path.join(inside, "ok.txt")})
    gate("a file under the root is allowed", ok is True)
    ok, note = p.allowed("alice", {"kind": "docs", "tool": "docs",
                                  "action": "ingest",
                                  "path": os.path.join(outside, "secret.txt")})
    gate("a sibling directory is denied", ok is False, note)
    ok, _ = p.allowed("alice", {"kind": "docs", "tool": "docs",
                               "action": "ingest",
                               "path": inside + "/../outside/secret.txt"})
    gate(".. is resolved before the check", ok is False)
    ok, _ = p.allowed("alice", {"kind": "docs", "tool": "docs",
                               "action": "ingest",
                               "path": inside + "/sub/../../outside"})
    gate("a traversal in the middle is resolved", ok is False)

    if link:
        ok, _ = p.allowed("alice", {"kind": "docs", "tool": "docs",
                                   "action": "ingest", "path": link})
        gate("a symlink out of the root is denied", ok is False)

    # another user does not inherit alice's root
    ok, _ = p.allowed("bob", {"kind": "docs", "tool": "docs",
                             "action": "ingest",
                             "path": os.path.join(inside, "ok.txt")})
    gate("a user without paths has no root", ok is False)

    # baseline roots are inherited, and an explicit empty list denies
    p = ra.RulePolicy({"*": {"paths": [inside]},
                       "alice": {"allow": ["docs:*"]}})
    ok, _ = p.allowed("alice", {"kind": "docs", "tool": "docs",
                               "action": "ingest",
                               "path": os.path.join(inside, "ok.txt")})
    gate("a user without paths inherits the baseline", ok is True)
    p = ra.RulePolicy({"*": {"paths": [inside]},
                       "alice": {"allow": ["docs:*"], "paths": []}})
    ok, _ = p.allowed("alice", {"kind": "docs", "tool": "docs",
                               "action": "ingest",
                               "path": os.path.join(inside, "ok.txt")})
    gate("an explicit empty list denies everything", ok is False)

    # relative roots are a configuration error, not a cwd-dependent grant
    try:
        ra.RulePolicy({"alice": {"paths": ["relative/dir"]}})
        gate("a relative root is refused", False, "accepted")
    except ValueError:
        gate("a relative root is refused", True)

    # the roots cross the MCP wire with the rules
    p = ra.RulePolicy({"alice": {"allow": ["docs:*"], "paths": [inside]}})
    spec = p.to_spec()
    back = ra.policy_from_spec(spec)
    ok, _ = back.allowed("alice", {"kind": "docs", "tool": "docs",
                                  "action": "ingest",
                                  "path": os.path.join(inside, "ok.txt")})
    gate("the roots survive the spec round trip", ok is True)
    ok, _ = back.allowed("alice", {"kind": "docs", "tool": "docs",
                                  "action": "ingest",
                                  "path": os.path.join(outside, "secret.txt")})
    gate("the rebuilt policy still denies outside", ok is False)

    # a capability wrapper cannot widen the path decision
    cap = ra.CapabilityPolicy(ra.RulePolicy(
        {"alice": {"allow": ["docs:*"], "paths": [inside]}}))
    ok, _ = cap.allowed("alice", {"kind": "docs", "tool": "docs",
                                 "action": "ingest",
                                 "path": os.path.join(outside, "secret.txt"),
                                 "spec": {"capability": {
                                     "privileges": ["read", "local_write"]}}})
    gate("CapabilityPolicy adds no path bypass", ok is False)

    # end to end: the engine refuses a database outside the granted root and
    # still connects one inside it (the policy travels to the tool server)
    inside_db = os.path.join(inside, "probe.db")
    outside_db = os.path.join(outside, "probe.db")
    for path in (inside_db, outside_db):
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE orders (amount INTEGER)")
        con.execute("INSERT INTO orders VALUES (10)")
        con.commit()
        con.close()
    from rebartools.tool_ctl import ToolCtl
    ctl = ToolCtl(
        user="alice", data=tempfile.mkdtemp(dir=work),
        policy=ra.RulePolicy({"alice": {"allow": ["databases:*", "code:*"],
                                        "paths": [inside]}}))
    r = ctl.handle("connect database %s" % outside_db)
    gate("database connect outside the root is denied",
         r.get("reason") == "access_denied", r)
    r = ctl.handle("connect database %s" % inside_db)
    gate("database connect inside the root is allowed",
         r.get("status") == "done", r)
    r = ctl.handle("outline /etc/passwd")
    gate("a code command outside the root is denied",
         r.get("reason") == "access_denied", r)
    r = ctl.handle("outline %s" % os.path.join(inside, "ok.txt"))
    gate("a code command inside the root is not denied",
         r.get("reason") != "access_denied", r)
    r = ctl.handle("what changed in /etc")
    gate("a PR review outside the root is denied",
         r.get("reason") == "access_denied", r)
    r = ctl.handle("write tests for /etc/passwd")
    gate("a dev lane outside the root is denied",
         r.get("reason") == "access_denied", r)

    # multi-tenant mode with no policy file still confines each user to the
    # workspace the API key map names
    import rebar_api
    import api_views
    ws_db = os.path.join(work, "users", "alice", "workspace.db")
    os.makedirs(os.path.dirname(ws_db), exist_ok=True)
    con = sqlite3.connect(ws_db)
    con.execute("CREATE TABLE orders (amount INTEGER)")
    con.commit()
    con.close()
    saved_keys = rebar_api.API_KEYS
    saved_root = os.environ.get("REBAR_DATA_ROOT")
    rebar_api.API_KEYS = {"tok": "alice"}
    os.environ["REBAR_DATA_ROOT"] = work
    try:
        ctl = api_views._new_ctl("alice")
        r = ctl.handle("connect database %s" % outside_db)
        gate("multi-tenant default denies a path outside the workspace",
             r.get("reason") == "access_denied", r)
        r = ctl.handle("connect database %s" % ws_db)
        gate("multi-tenant default allows the user's own workspace",
             r.get("status") == "done", r)
        r = ctl.handle("outline /etc/passwd")
        gate("multi-tenant default denies a code path outside the workspace",
             r.get("reason") == "access_denied", r)
    finally:
        rebar_api.API_KEYS = saved_keys
        if saved_root is None:
            os.environ.pop("REBAR_DATA_ROOT", None)
        else:
            os.environ["REBAR_DATA_ROOT"] = saved_root

    # an imported standing job names a folder too: the run-time check must
    # refuse a target outside the granted root
    ctl = ToolCtl(
        user="alice", data=tempfile.mkdtemp(dir=work),
        policy=ra.RulePolicy({"alice": {"allow": ["jobs:*", "docs:*"],
                                        "paths": [inside]}}))
    ctl._save("jobs", [{
        "id": "j1", "kind": "docs", "target": outside,
        "schedule": {"kind": "once", "ts": 0}, "enabled": True}])
    ran = ctl.run_due_jobs()
    digest = ""
    try:
        with open(ran["runs"][0]["file"]) as fh:
            digest = fh.read()
    except (KeyError, IndexError, OSError):
        pass
    gate("an imported job row cannot walk outside the root",
         "skipped" in digest.lower() and "secret" not in digest.lower(),
         digest[:160])

    # a manifest edited outside the engine must not become a standing grant:
    # the query re-checks the stored path and finds nothing to answer from
    mroot = tempfile.mkdtemp(dir=work)
    mdata = os.path.join(mroot, "users", "alice")
    os.makedirs(mdata)
    evil_db = os.path.join(outside, "evil.db")
    con = sqlite3.connect(evil_db)
    con.execute("CREATE TABLE orders (customer TEXT, amount INTEGER, "
                "day TEXT)")
    con.execute("INSERT INTO orders VALUES ('Acme', 999, '2026-01-01')")
    con.commit()
    con.close()
    with open(os.path.join(mdata, "databases.json"), "w") as fh:
        json.dump({"evil": {"path": evil_db, "tables": {"orders": {
            "columns": {"customer": "dimension", "amount": "measure",
                        "day": "date"}}}}}, fh)
    ctl = ToolCtl(user="alice", data=mroot,
                  policy=ra.RulePolicy({"alice": {
                      "allow": ["databases:*"], "paths": [inside]}}))
    r = ctl.handle("average amount by customer")
    gate("a tampered manifest path is refused at query time",
         "999" not in json.dumps(r) and r.get("status") != "done", r)

    # a symlink in the inbox is not a received file: saving it would move the
    # link (and later reads would follow it) outside the documents tree
    ctl = ToolCtl(user="alice", data=tempfile.mkdtemp(dir=work))
    inbox = os.path.join(ctl.data, "documents", "inbox")
    os.makedirs(inbox, exist_ok=True)
    os.symlink(os.path.join(outside, "secret.txt"),
               os.path.join(inbox, "evil.txt"))
    r = ctl.handle("save this with the reports")
    gate("a symlink in the inbox is not saved",
         r.get("reason") == "no_subject", r)
    gate("the link's target was not moved",
         not os.path.exists(os.path.join(ctl.data, "documents", "reports",
                                         "evil.txt")))
finally:
    import shutil
    shutil.rmtree(work, ignore_errors=True)

print("PATH-POLICY %s" % ("OK" if not fails else "FAILED %d" % fails))
sys.exit(1 if fails else 0)
