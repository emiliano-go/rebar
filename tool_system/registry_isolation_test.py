"""Registry isolation: redirecting REBAR_REGISTRY_FILE after import must
land registrations on the redirected file, never the shipped registry.

Regression for 10/12/26: bfcl_run seeded its copy in main(), after the
engine import had already bound REG to the production file, and 369
bench tools were written into it (routing changed silently until the
file was reverted). REG is lazy now; this gates that it stays lazy.
"""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rebartools.tool_ctl as tool_ctl  # noqa: E402
from core_py import sqlite_store  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:160]))
    if not cond:
        fails += 1


real_before = open(tool_ctl.BUNDLED, "rb").read()
work = tempfile.mkdtemp(prefix="reg_iso_")
copy_path = os.path.join(work, "registry.json")
shutil.copy(tool_ctl.BUNDLED, copy_path)
os.environ["REBAR_REGISTRY_FILE"] = copy_path
try:
    ctl = tool_ctl.ToolCtl(user="iso", data=os.path.join(work, "data"))
    spec = json.loads(json.dumps(
        [t for t in json.load(open(tool_ctl.BUNDLED))["tools"]
         if t["name"] == "expenses"][0]))
    spec.update({"name": "iso_probe_tool", "keywords": ["isoprobe"],
                 "archive": "iso_probe.json", "id_prefix": "z9"})
    spec.pop("strong_keywords", None)
    sqlite_store.save_records(
        os.path.join(work, "data", "users", "iso"), "iso_probe_tool", [])
    r = ctl.register_tool(spec)
    gate("registration accepted on the redirected registry",
         r.get("status") == "done", r)
    saved = json.load(open(copy_path))
    gate("the tool landed in the redirected copy",
         any(t["name"] == "iso_probe_tool" for t in saved["tools"]))
    gate("the shipped registry is byte-identical",
         open(tool_ctl.BUNDLED, "rb").read() == real_before)
finally:
    os.environ.pop("REBAR_REGISTRY_FILE", None)

print("REGISTRY-ISOLATION-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
