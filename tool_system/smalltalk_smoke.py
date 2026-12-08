"""Smoke: smalltalk layer fires on bare greetings only; real requests route."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rebartools.tool_ctl as tool_ctl

ROOT = "/tmp/rebar_suites/smalltalk_smoke"  # isolated: suites never touch production workspaces
import shutil
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)

if not os.path.exists(DATA):
    os.makedirs(DATA)
for t in json.load(open(os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "tools_registry.json")))["tools"]:
    p = os.path.join(DATA, t["archive"])
    if not os.path.exists(p):
        json.dump([], open(p, "w"))
json.dump([{"id": "s1", "item": "milk", "qty": 1}],
          open(os.path.join(DATA, "shopping.json"), "w"))

ctl = tool_ctl.ToolCtl(data=ROOT)
for q in ["Hi", "Hello!", "How are you?", "what's up??", "who are you",
          "What can you do", "thanks", "BYE",
          "hi, add juice to the shopping list",
          "Hello, what shopping items do I have?"]:
    out = ctl.handle(q)
    tag = out.get("status")
    extra = out.get("action") or out.get("reason") or ""
    print("%-42s -> %-12s %s" % (q, tag, extra))
