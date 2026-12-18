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

# Minimal fixture trees, built here: the hazards key on file KIND and the
# renamed segment, not on the real flask/bash/fastapi corpora this suite
# used to read from /tmp (absent on a fresh machine, and /tmp does not
# survive a reboot - the suite failed 6 gates on exactly that).
FLASK = os.path.join(ROOT, "flask")
BASH = os.path.join(ROOT, "bash")
FASTAPI = os.path.join(ROOT, "fastapi")


def _fixture(base, rel, text):
    path = os.path.join(base, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


# Two files: a one-file template directory routes to `generate` instead of
# `scaffold` ("resolves to a single file"), which is not the path under test.
_fixture(FLASK, "examples/tutorial/flaskr/__init__.py", "")
_fixture(FLASK, "examples/tutorial/flaskr/app.py",
         'post = "value"\nprint(post)\n')
# The printed line is fixed text, so the copy+rename behavior check sees
# identical output modulo the rename (printing "$name" would differ: the
# renamed script no longer reads). The hazard keys on segment+kind, which
# the `read` token and the shebang already establish.
_fixture(BASH, "examples/scripts/zprintf",
         "#!/bin/bash\nread name\nprintf 'ok\\n'\n")
_fixture(FASTAPI, "docs_src/bigger_applications/app/routers/items.py",
         "list = []\nprint(list)\n")
ORGAN = os.environ.get("REBAR_ORGAN_RS_BIN") or os.path.join(
    os.path.dirname(HERE), "organ-rs", "target", "release", "rebar-organ")

passed, failed, skipped = 0, 0, 0


def gate(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print("PASS %s" % name)
    else:
        failed += 1
        print("FAIL %s | %s" % (name, detail))


def skip(names, why):
    global skipped
    skipped += len(names)
    for name in names:
        print("SKIP %s | %s" % (name, why))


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

# ---- R1-R5: these need the document archive, hence the organ binary ----
if not os.path.exists(ORGAN):
    skip(["R1a the measured post hazard warns",
          "R1b the scaffold still does exactly what was asked",
          "R2a the measured-safe blog->reviews map warns nothing",
          "R3a the measured read hazard warns on shell templates",
          "R4a the py 'list' hazard warns on python templates",
          "R5a the chat render shows MEASURED HAZARD"],
         "no rebar-organ binary (build organ-rs or set REBAR_ORGAN_RS_BIN)")
else:
    os.environ["REBAR_ORGAN_RS_BIN"] = ORGAN

    # ---- R1: the flask 'post' hazard warns on py scaffolds ----
    ctl.handle("read the whole repo at " + FLASK)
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
    ctl.handle("read the whole repo at " + BASH)
    r3 = ctl.handle("generate z2 from examples/scripts/zprintf renaming "
                    "read to scan everywhere")
    w3 = r3.get("warnings") or []
    gate("R3a the measured read hazard warns on shell templates",
         len(w3) == 1 and "read" in w3[0] and "builtin" in w3[0],
         str(w3)[:300])

    # ---- R4: the py 'list' hazard warns on python generates ----
    ctl.handle("read the whole repo at " + FASTAPI)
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

print("REGISTRY-DONE %d pass, %d fail, %d skip" % (passed, failed, skipped))
sys.exit(1 if failed else 0)
