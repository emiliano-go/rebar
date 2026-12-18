"""Registry API battery - the user-facing tool-creation controller.

Everything runs against an isolated REBAR_REGISTRY_FILE + data root: the
production registry and workspaces are never touched. Gates cover the
programmatic register/unregister API, the chat grammar behind the confirm
gate, the collision/refusal rules, persistence, isolation and the
renderer.
"""

import json
import os
import shutil
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/tmp/rebar_suites/registry_api"
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(os.path.join(ROOT, "users"), exist_ok=True)

# isolated registry + data + no Totem mirroring, BEFORE importing the
# engine (module constants read the env at import time)
os.environ["REBAR_REGISTRY_FILE"] = os.path.join(ROOT, "registry.json")
os.environ["REBAR_DATA_ROOT"] = ROOT
os.environ["REBAR_TOTEM"] = "0"
# Direct register/unregister gates use the shared registry; strict MCP keeps
# that process-wide surface off unless the deployment opts in.
os.environ.setdefault("REBAR_MCP_ALLOW_BROAD", "1")
sys.path.insert(0, HERE)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

shutil.copy(tool_ctl.BUNDLED,
            os.environ["REBAR_REGISTRY_FILE"])

fail = 0
skipped = 0


def gate(name, ok, detail=""):
    global fail
    print("%-58s %s%s" % (name, "PASS" if ok else "FAIL",
                          (" - " + str(detail)[:220]) if not ok else ""))
    if not ok:
        fail += 1


def skip(name, why):
    global skipped
    skipped += 1
    print("%-58s SKIP - %s" % (name, why))


def vinyl_spec():
    # keywords/nouns measured absent from every shipped tool: a spec that
    # collides with nothing (the production registry already has books,
    # so 'reading'/'dune' style words would be refused - correctly)
    return {"name": "vinyl",
            "keywords": ["vinyl", "turntable", "lp"],
            "archive": "vinyl.json",
            "actions": ["create", "edit", "delete", "query"],
            "id_prefix": "vy",
            "fields": {"item": "keyword"},
            "nouns": {"specific": ["abbey", "darkside", "heroin"],
                      "generic": ["record"]}}


# ---- programmatic register ----
ctl = tool_ctl.ToolCtl(user="alice", data=ROOT)
base_n = len(ctl.tools)

r = ctl.register_tool(vinyl_spec())
gate("valid spec registers", r.get("status") == "done", r)
gate("hot-update: tool routes immediately", "vinyl" in ctl.tools)
gate("registry file persisted",
      any(t["name"] == "vinyl"
          for t in json.load(open(os.environ["REBAR_REGISTRY_FILE"]))["tools"]))
# Judgement: the REGISTRY is this file's subject, so the data checks below
# read through the ToolCtl API. This one stays on the JSON placeholder:
# validate_tool (core_py/shared.py) still requires <archive>.json to exist
# before a spec can register, so the placeholder is the deferred artifact.
gate("archive placeholder provisioned (deferred JSON artifact)",
      os.path.exists(os.path.join(ctl.data, "vinyl.json")))

ctl2 = tool_ctl.ToolCtl(user="alice", data=ROOT)
gate("new instance sees the tool", "vinyl" in ctl2.tools)
gate("tool count grew by exactly one", len(ctl2.tools) == base_n + 1)

# ---- end-to-end CRUD on the new tool ----
c = ctl.handle("add abbey to my vinyl")
gate("create routes to the new tool",
      c.get("status") == "done" and c.get("tool") == "vinyl", c)
q = ctl.handle("what vinyl do i have")
gate("query lists the record",
      q.get("status") == "done" and any(rec.get("item") == "abbey"
                                        for rec in q.get("records", [])), q)

# ---- chat grammar behind the confirm gate ----
p = ctl.handle("create a tool called workouts with keywords workout, "
               "training and nouns run, swim")
gate("chat creation pends", p.get("status") == "pending_confirm", p)
gate("pending note names the spec",
      "workouts" in p.get("note", "") and "workout" in p.get("note", ""))
d = ctl.handle("wait, let me think")
gate("non-confirm declines cleanly", d.get("status") == "declined", d)
gate("declined registration left no tool", "workouts" not in ctl.tools)
p2 = ctl.handle("create a tool called workouts with keywords workout, "
                "training and nouns run, swim")
d2 = ctl.handle("confirm")
gate("confirm registers the chat tool",
      d2.get("status") == "done" and d2.get("tool") == "workouts", d2)
c2 = ctl.handle("add a run to my workouts")
gate("chat-created tool does CRUD",
      c2.get("status") == "done" and c2.get("tool") == "workouts", c2)

# ---- shared definitions, isolated data (before any unregister) ----
bob = tool_ctl.ToolCtl(user="bob", data=ROOT)
gate("other user sees the shared definition",
      any(t["name"] == "workouts" for t in bob.registry["tools"]))
gate("other user's data starts empty", bob._load("workouts") == [])

# ---- refusals: every rule, and nothing left behind ----
r = ctl.register_tool(vinyl_spec())
gate("duplicate name refused",
      r.get("status") == "abstain" and "already exists" in
      " ".join(r.get("errors", [])), r)
bad = vinyl_spec()
bad["name"] = "other"
r = ctl.register_tool(bad)
gate("duplicate archive refused", "already belongs" in
      " ".join(r.get("errors", [])), r)
bad2 = vinyl_spec()
bad2["name"] = "other2"
bad2["archive"] = "other2.json"
r = ctl.register_tool(bad2)
gate("duplicate id_prefix refused", "id_prefix" in
      " ".join(r.get("errors", [])), r)
clash = vinyl_spec()
clash["name"] = "clasher"
clash["archive"] = "clasher.json"
clash["id_prefix"] = "cx"
clash["keywords"] = ["vinyl", "uniqueword"]
r = ctl.register_tool(clash)
gate("keyword collision refused with the clash named",
      "already route to" in " ".join(r.get("errors", []))
      and "vinyl" in " ".join(r.get("errors", [])), r)
gate("refused spec leaves no archive file",
      not os.path.exists(os.path.join(ctl.data, "clasher.json")))
badtype = vinyl_spec()
badtype["name"] = "badtype"
badtype["archive"] = "badtype.json"
badtype["id_prefix"] = "bt"
badtype["fields"] = {"item": "keyword", "amount": "monies"}
r = ctl.register_tool(badtype)
gate("contract violation refused (unknown field type)",
      "unknown type" in " ".join(r.get("errors", [])), r)

# ---- injected bench registries are read-only ----
ctl_inj = tool_ctl.ToolCtl(user="alice", data=ROOT,
                           registry={"tools": [vinyl_spec()]})
r = ctl_inj.register_tool(vinyl_spec())
gate("injected registry refuses registration",
      r.get("status") == "abstain" and "read-only" in r.get("detail", ""), r)

# ---- unregister ----
u = ctl.unregister_tool("workouts")
gate("unregister removes the tool",
      u.get("status") == "done" and "workouts" not in ctl.tools, u)
gate("unregister keeps data in the store",
      any(r.get("id") for r in ctl._load("workouts")))
u2 = ctl.unregister_tool("nope")
gate("unregister nonexistent refused", u2.get("status") == "abstain")
lf = ctl.unregister_tool("facts")
gate("locked tool (facts) refuses removal",
      lf.get("status") == "abstain" and "locked" in lf.get("detail", ""), lf)
p3 = ctl.handle("remove the vinyl tool")
d3 = ctl.handle("confirm")
gate("chat removal confirms then removes",
      d3.get("status") == "done" and "vinyl" not in ctl.tools, d3)
q2 = ctl.handle("what vinyl do i have")
gate("removed tool no longer routes",
     q2.get("status") == "abstain", q2)

# ---- concurrent registrations: reload under the registry lock ----


def conc_spec(n):
    return {"name": n, "keywords": [n], "archive": n + ".json",
            "actions": ["query"], "id_prefix": "c" + n[-1],
            "fields": {"item": "keyword"},
            "nouns": {"specific": [n + "thing"], "generic": [n]}}


r1 = tool_ctl.ToolCtl(user="alice", data=ROOT)
r2 = tool_ctl.ToolCtl(user="alice", data=ROOT)
reg_errors = []


def _register(inst, n):
    try:
        res = inst.register_tool(conc_spec(n))
        if res.get("status") != "done":
            reg_errors.append((n, res))
    except Exception as e:
        reg_errors.append((n, repr(e)))


threads = [threading.Thread(target=_register, args=(r1, "conc1")),
           threading.Thread(target=_register, args=(r2, "conc2"))]
for t in threads:
    t.start()
for t in threads:
    t.join()
disk_names = {t.get("name")
              for t in json.load(open(os.environ["REBAR_REGISTRY_FILE"]))
              ["tools"]}
gate("two instances registering at once both land",
     not reg_errors and {"conc1", "conc2"} <= disk_names, reg_errors)

# ---- a failed registry save must not half-apply the mutation ----
# r1 is an MCP proxy: _save_registry runs in the server process, so assigning
# it here only shadows the name in this client and the mutation would
# succeed. The rollback is exercised on an in-process controller (the same
# engine class the server runs) and SKIPPED, with the reason, when the engine
# is not importable - a skipped rollback is not a passed one.
_ROLLBACK = ["a failed register rolls the in-memory registry back",
             "a failed register removes its provisional archive",
             "a failed register leaves the registry file unchanged",
             "a failed unregister keeps the registry and tools in step"]
try:
    from core_py.paths import MCP_HOME as _MCP_HOME
except Exception:
    _MCP_HOME = None
roll = None
if _MCP_HOME and os.path.isdir(os.path.join(_MCP_HOME, "rebar_mcp_server")):
    if _MCP_HOME not in sys.path:
        sys.path.insert(0, _MCP_HOME)
    try:
        from rebar_mcp_server import engine as _engine
        roll = _engine.ToolCtl(user="alice", data=ROOT)
    except Exception as e:
        print("in-process engine unavailable: %r" % (e,))

if roll is None:
    for _name in _ROLLBACK:
        skip(_name, "no in-process engine to inject a save failure into")
else:
    reg_before = open(os.environ["REBAR_REGISTRY_FILE"]).read()
    orig_save = roll._save_registry

    def _refuse_save():
        raise OSError("disk full")

    roll._save_registry = _refuse_save
    try:
        try:
            roll.register_tool(conc_spec("rollbackone"))
        except OSError:
            pass
    finally:
        roll._save_registry = orig_save
    gate("a failed register rolls the in-memory registry back",
         "rollbackone" not in roll.tools
         and not any(t.get("name") == "rollbackone"
                     for t in roll.registry["tools"]))
    gate("a failed register removes its provisional archive",
         not os.path.exists(os.path.join(roll.data, "rollbackone.json")))
    gate("a failed register leaves the registry file unchanged",
         open(os.environ["REBAR_REGISTRY_FILE"]).read() == reg_before)

    roll._save_registry = _refuse_save
    try:
        try:
            roll.unregister_tool("shopping")
        except OSError:
            pass
    finally:
        roll._save_registry = orig_save
    gate("a failed unregister keeps the registry and tools in step",
         "shopping" in roll.tools
         and any(t.get("name") == "shopping" for t in roll.registry["tools"]))

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None
if _fcntl is not None:
    _fh = open(os.environ["REBAR_REGISTRY_FILE"] + ".lock", "a+")
    try:
        _fcntl.flock(_fh.fileno(), _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        _free = True
    except OSError:
        _free = False
    finally:
        _fh.close()
    gate("the registry lock is free after a failed mutation", _free)

# ---- renderer ----
reg_resp = ctl.register_tool({"name": "rendererx", "keywords": ["rx"],
                              "archive": "rendererx.json",
                              "actions": ["query"], "id_prefix": "rx",
                              "fields": {"item": "keyword"},
                              "nouns": {"specific": ["widget"],
                                        "generic": ["rendererx"]}})
txt = rebar_api.render(reg_resp)
gate("renderer names the registered tool", "rendererx" in txt, txt)
ctl.unregister_tool("rendererx")

NGATES = 36 - skipped
print("\n%d gates, %d failed, %d skipped" % (NGATES, fail, skipped))
print("REGISTRY-API-DONE fail=%d skip=%d" % (fail, skipped))
sys.exit(1 if fail else 0)
