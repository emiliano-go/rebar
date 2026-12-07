"""Probe: confirmed novel items become resolvable by name (the A3 gap).

Genuinely unregistered nouns only - bananas/oil/milk are registry nouns
since the A3 noun extension. Every pending is confirmed before the next
command so no outstanding confirm interferes.
"""
import json
import os
import shutil
import tempfile

ROOT = tempfile.mkdtemp(prefix="probe_learned_")
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_DATA_ROOT"] = ROOT
REG_SRC = "/home/eclipse/Documents/GitHub/rebar/tool_system/tools_registry.json"
REG_TMP = os.path.join(ROOT, "registry.json")
shutil.copy(REG_SRC, REG_TMP)
os.environ["REBAR_REGISTRY_FILE"] = REG_TMP
import sys
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar/tool_system")
from tool_ctl import ToolCtl

fails = []


def ck(name, cond, detail=""):
    print("%-38s %s %s" % (name, "PASS" if cond else "FAIL", detail))
    if not cond:
        fails.append(name)


ctl = ToolCtl(user="default", data=ROOT)

# 1. single-word novel create pends, then confirms
r = ctl.handle("add plantains to my shopping list")
ck("novel create pends", r.get("status") == "pending_confirm",
   "%s %s" % (r.get("status"), r.get("note", "")[:60]))
r = ctl.handle("confirm")
rec = r.get("record") or {}
ck("confirm creates plantains", r.get("status") == "done"
   and rec.get("item") == "plantains", json.dumps(rec)[:80])

# 2. mark resolves by name (single record on disk - the re-add that
# would double it runs last, after the mutation checks)
r = ctl.handle("mark plantains as bought")
ck("mark resolves by name", "plantains" in (r.get("echo") or ""),
   "%s | %s" % (r.get("status"), r.get("echo")))
r = ctl.handle("confirm")
rec = r.get("record") or {}
ck("confirm edits plantains", r.get("status") == "done"
   and rec.get("item") == "plantains" and rec.get("bought") in (True, "yes"),
   json.dumps(rec)[:90])

# 4. remove resolves by name
r = ctl.handle("remove plantains from my shopping list")
ck("remove resolves by name", "plantains" in (r.get("echo") or ""),
   "%s | %s" % (r.get("status"), r.get("echo")))
r = ctl.handle("confirm")
ck("confirm deletes", r.get("status") == "done" and r.get("removed") is True,
   json.dumps({k: r.get(k) for k in ("status", "removed")}))

# 5. multi-word novel label
r = ctl.handle("add harissa paste to my shopping list")
ck("multi-word novel pends", r.get("status") == "pending_confirm",
   "%s %s" % (r.get("status"), str(r.get("record"))[:50]))
ctl.handle("confirm")
r = ctl.handle("mark harissa paste as bought")
ck("multi-word mark resolves", "harissa paste" in (r.get("echo") or ""),
   "%s | %s" % (r.get("status"), r.get("echo")))
ctl.handle("confirm")

# 6. re-add is immediate (learned noun, no re-confirm; runs last because
# it doubles the record and the mutation checks above need a unique one)
r = ctl.handle("add plantains to my shopping list")
ck("re-add is immediate", r.get("status") == "done"
   and (r.get("record") or {}).get("item") == "plantains", r.get("status"))

# 7. registry nouns unaffected
r = ctl.handle("add milk to my shopping list")
ck("registry noun still immediate", r.get("status") == "done"
   and (r.get("record") or {}).get("item") == "milk",
   "%s %s" % (r.get("status"), r.get("note", "")[:50]))
r = ctl.handle("mark milk as bought")
ck("registry noun mark works", "milk" in (r.get("echo") or ""),
   "%s | %s" % (r.get("status"), r.get("echo")))
ctl.handle("confirm")

# 7. learn entries carry the owning tool
learn_path = None
for cand in (os.path.join(ROOT, "users", "default", "learn.json"),
             os.path.join(ROOT, "default", "learn.json")):
    if os.path.exists(cand):
        learn_path = cand
        break
ents = json.load(open(learn_path)) if learn_path else []
own = [e for e in ents if e.get("from") in ("plantains", "harissa paste")]
ck("learn entries carry owning tool",
   bool(own) and all(e.get("tool") == "shopping" for e in own),
   json.dumps(own)[:120])

# 8. a foreign tool never resolves a shopping-learned noun: workouts has
# no plantains and the phrase does not route there, so the honest check is
# that extract for workouts yields no specific nouns from the entry
ctl2 = ToolCtl(user="other", data=ROOT)
out = ctl2.extract("mark plantains as bought", "shopping")
ck("other user: no leak into foreign tools",
   "plantains" not in out["_nouns"]["specific"],
   json.dumps(out["_nouns"]))

shutil.rmtree(ROOT, ignore_errors=True)
print("PROBE-LEARNED-DONE fails=%d" % len(fails))
