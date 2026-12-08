"""registry_test - lever 1.3: measured rename-hazard warnings.

The registry (fixtures/rename_registry.json) records hazards execution
proved (bash 'read' builtin, flask 'post' HTTP verb, py 'list' builtin)
and pairs proven safe by suites. The machine never refuses on a hazard
warning - it does exactly what is asked; the warning records what
execution measured, keyed by the file KIND being renamed.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

from rebartools.tool_ctl import ToolCtl  # noqa: E402

ROOT = tempfile.mkdtemp(prefix="rebar_registry_")
passed, failed = 0, 0


def gate(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print("PASS %s" % name)
    else:
        failed += 1
        print("FAIL %s | %s" % (name, detail))


# ---- R0: the registry itself is well-formed ----
with open(os.path.join(HERE, "fixtures", "rename_registry.json"),
          encoding="utf-8") as fh:
    reg = json.load(fh)
gate("R0a registry parses with hazards and safe pairs",
     isinstance(reg.get("hazards"), list) and len(reg["hazards"]) >= 3
     and isinstance(reg.get("measured_safe"), list)
     and len(reg["measured_safe"]) >= 5, str(reg)[:200])
gate("R0b every hazard has segment, kinds, detail",
     all(h.get("segment") and h.get("kinds") and h.get("detail")
         for h in reg["hazards"]), "")
gate("R0c every safe pair carries evidence",
     all(p.get("old") and p.get("new") and p.get("evidence")
         for p in reg["measured_safe"]), "")

ctl = ToolCtl(user="u-reg", data=os.path.join(ROOT, "data"))

# ---- R1: the flask 'post' hazard warns on py scaffolds ----
ctl.handle("read the whole repo at /tmp/flask")
r1 = ctl.handle("scaffold warn_app from examples/tutorial/flaskr renaming "
                "post to review everywhere")
w1 = r1.get("warnings") or []
gate("R1a the measured post hazard warns",
     len(w1) == 1 and "post" in w1[0] and "HTTP" in w1[0],
     str(w1)[:300])
gate("R1b the scaffold still does exactly what was asked",
     r1.get("status") == "done" and r1.get("renames") == {"post": "review"},
     "%s %s" % (r1.get("status"), r1.get("renames")))

# ---- R2: safe measured pairs stay silent ----
r2 = ctl.handle("scaffold ok_app from examples/tutorial renaming "
                "blog to reviews everywhere")
gate("R2a the measured-safe blog->reviews map warns nothing",
     r2.get("status") == "done" and not (r2.get("warnings") or []),
     str(r2.get("warnings"))[:200])

# ---- R3: the bash 'read' hazard warns on shell generates ----
ctl.handle("read the whole repo at /tmp/bash")
r3 = ctl.handle("generate z2 from examples/scripts/zprintf renaming "
                "read to scan everywhere")
w3 = r3.get("warnings") or []
gate("R3a the measured read hazard warns on shell templates",
     len(w3) == 1 and "read" in w3[0] and "builtin" in w3[0],
     str(w3)[:300])

# ---- R4: the py 'list' hazard warns on python generates ----
ctl.handle("read the whole repo at /tmp/fastapi")
r4 = ctl.handle("generate items2 from "
                "docs_src/bigger_applications/app/routers/items.py renaming "
                "list to items")
w4 = r4.get("warnings") or []
gate("R4a the py 'list' hazard warns on python templates",
     len(w4) == 1 and "list" in w4[0],
     str(w4)[:300])

# ---- R5: the renderer surfaces the warning ----
import rebar_api  # noqa: E402
txt = rebar_api.render(r4)
gate("R5a the chat render shows MEASURED HAZARD",
     "MEASURED HAZARD" in txt and "'list'" in txt, txt[:250])

print("REGISTRY-DONE %d pass, %d fail" % (passed, failed))
sys.exit(1 if failed else 0)
