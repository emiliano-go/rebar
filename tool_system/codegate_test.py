"""codegate_test: the deterministic verification ladder (rustc analogy).

Layers: L1 parse, L2 pyflakes undefined-names, L3 tree import smoke,
L4 entry object. Every layer must be honest: 'na' when its tool is
missing, never faked. The good scaffolded app must pass everything
(no false positives) and constructed breakage must be caught with a
diagnosis (sensitivity).

Run: REBAR_VERIFY_PYTHON=/tmp/rebarboot/bin/python <venv> codegate_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import codegate  # noqa: E402
import skeleton  # noqa: E402

FASTAPI = "/tmp/fastapi"
VITE = "/tmp/vite/packages/create-vite"
BOOT = "/tmp/rebarboot/bin/python"

FAILS = []


def gate(name, ok, detail=None):
    print("  %-52s %s%s" % (name, "PASS" if ok else "FAIL",
                            "" if ok or detail is None else " | " + str(detail)[:160]))
    if not ok:
        FAILS.append(name)


print("== codegate ladder ==")

# ---- L1/L2 on single python sources ----
v = codegate.verify_python("x = 1\nprint(x)\n")
gate("G1 clean source: parse ok, undefined ok",
     v["parse"] is True and v["undefined"] is True, v)

v = codegate.verify_python("def f():\n    return g()\n")
gate("G2 undefined name caught (g)",
     v["parse"] is True and v["undefined"] is False and
     any("g" in e for e in v["errors"]), v)

v = codegate.verify_python("def f(:\n")
gate("G3 parse error caught with line number",
     v["parse"] is False and "line" in " ".join(v["errors"]), v)

v = codegate.verify_python("import os\n")
gate("G4 unused import caught",
     v["undefined"] is False and any("os" in e for e in v["errors"]), v)

# ---- na honesty without REBAR_VERIFY_PYTHON ----
os.environ.pop("REBAR_VERIFY_PYTHON", None)
codegate._CACHE.pop("pf", None)
v = codegate.verify_python("x = 1\n")
gate("G5 undefined is na without a pyflakes interpreter",
     v["undefined"] == "na", v)
t = codegate.verify_tree({"app/main.py": "x = 1\n"}, entry="app/main:app")
gate("G6 import smoke is na without REBAR_VERIFY_PYTHON",
     t["import_smoke"] == "na", t)

# ---- js ladder ----
v = codegate.verify_js("const a = 1\n")
gate("G7 js parse ok", v["parse"] is True, v)
v = codegate.verify_js("const a = {\n")
gate("G8 js parse error caught", v["parse"] is False, v)

# ---- the real unit: a scaffolded fastapi app tree ----
os.environ["REBAR_VERIFY_PYTHON"] = BOOT
codegate._CACHE.pop("pf", None)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import tempfile  # noqa: E402
import json  # noqa: E402

tmp = tempfile.mkdtemp(prefix="rebar_gate_test_")
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_DATA_ROOT"] = tmp
ctl = tool_ctl.ToolCtl(user="gtester", data=tmp)

if not os.path.isdir(FASTAPI):
    print("SKIP G9+ fastapi fixture absent (/tmp/fastapi) - clone it to run")
    print("CODEGATE-TEST-DONE")
    sys.exit(0)
r = ctl.handle("read the whole repo at %s" % FASTAPI)
gate("G9 fastapi archive loaded", r.get("status") == "done"
     and r.get("files", 0) > 3000, r.get("files"))

r = ctl.handle("scaffold reviews_app from docs_src/bigger_applications "
               "renaming user to review and users to reviews "
               "and username to reviewer everywhere")
gate("G10 good scaffold done",
     r.get("status") == "done" and r.get("action") == "scaffold", r)
out = r.get("output") or {}
gate("G11 gate attached to scaffold response",
     "gate" in r and isinstance(r["gate"], dict), r.get("gate"))
g = r.get("gate") or {}
gate("G12 no false positives: undefined clean",
     g.get("undefined_bad") == 0 and g.get("undefined_ok", 0) >= 7, g)
gate("G13 tree import smoke passes (good map)",
     g.get("import_smoke") is True, g)
gate("G14 entry object passes (reviews_app boots in-memory)",
     g.get("entry") is True, g)

# ---- constructed breakage: a map that breaks the imports ----
r2 = ctl.handle("scaffold broken_app from docs_src/bigger_applications "
                "renaming user to review and dependencies to dep2 everywhere")
gate("G15 broken map still emits (display-only), but gate flags it",
     r2.get("status") == "done" and
     r2.get("gate", {}).get("import_smoke") is False, r2.get("gate"))
errs = " ".join((r2.get("gate") or {}).get("errors") or [])
gate("G16 breakage diagnosed with the tool's own message",
     "dep2" in errs or "Error" in errs or "error" in errs,
     (r2.get("gate") or {}).get("errors"))

# ---- unit-of-verification finding: a component file alone ----
users_src = open(FASTAPI + "/docs_src/bigger_applications/app/routers/users.py").read()
v = codegate.verify_python(users_src)
gate("G17 component file: L2 clean (no false alarm at file level)",
     v["undefined"] is True, v)
t = codegate.verify_tree({"users.py": users_src}, entry="users:app")
gate("G18 same component as a 'tree': entry import fails (unit mismatch)",
     t["import_smoke"] is False or t["entry"] is False, t)

# ---- frontend tree: js files gate, tree smoke honestly na ----
r3 = ctl.handle("read the documents in %s" % VITE)
r3 = ctl.handle("scaffold my_todo from template-react renaming app to todo")
gate("G19 frontend scaffold gate attaches",
     r3.get("status") == "done" and "gate" in r3, r3.get("gate"))
g3 = r3.get("gate") or {}
gate("G20 frontend: no python, tree smoke na honestly",
     g3.get("import_smoke") == "na", g3)

print()
print("FAILS: %d" % len(FAILS))
for f in FAILS:
    print("  - " + f)
print("CODEGATE-TEST-DONE")
