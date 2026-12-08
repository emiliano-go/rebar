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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/tmp/rebar_suites/registry_api"
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(os.path.join(ROOT, "users"), exist_ok=True)

# isolated registry + data + no Totem mirroring, BEFORE importing the
# engine (module constants read the env at import time)
os.environ["REBAR_REGISTRY_FILE"] = os.path.join(ROOT, "registry.json")
os.environ["REBAR_DATA_ROOT"] = ROOT
os.environ["REBAR_TOTEM"] = "0"
sys.path.insert(0, HERE)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

shutil.copy(os.path.join(HERE, "tools_registry.json"),
            os.environ["REBAR_REGISTRY_FILE"])

fail = 0


def gate(name, ok, detail=""):
    global fail
    print("%-58s %s%s" % (name, "PASS" if ok else "FAIL",
                          (" - " + str(detail)[:220]) if not ok else ""))
    if not ok:
        fail += 1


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
gate("archive auto-provisioned",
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
gate("other user's data starts empty",
      os.path.exists(os.path.join(bob.data, "workouts.json"))
      and json.load(open(os.path.join(bob.data, "workouts.json"))) == [])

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
gate("unregister keeps data on disk",
      os.path.exists(os.path.join(ctl.data, "workouts.json")))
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

NGATES = 30
print("\n%d gates, %d failed" % (NGATES, fail))
print("REGISTRY-API-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
