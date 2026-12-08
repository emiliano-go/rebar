"""Stdlib corpus test: given python source as the archive, can the
machine write python scripts? Measured answer: by copy+rename of
script-shaped templates - the clone RUNS (executed here); renames that
touch import strings corrupt the clone (the measured boundary, gated);
fit evidence flags semantically-unfit choices on this corpus too."""
import json as _json
import os
import subprocess
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebartools.tool_ctl as tool_ctl

PASS = FAIL = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, str(detail)[:250]))


SP = subprocess.run([sys.executable, "-c",
                     "import sysconfig; print(sysconfig.get_path('stdlib'))"],
                    capture_output=True, text=True).stdout.strip()
JSONDIR = os.path.join(SP, "json")
gate("S0 stdlib corpus present",
     os.path.isfile(os.path.join(JSONDIR, "tool.py")), JSONDIR)

root = tempfile.mkdtemp(prefix="stdlib_data_")
ctl = tool_ctl.ToolCtl(user="stdlibian", data=root)
r0 = ctl.handle("read the whole repo at %s" % JSONDIR)
gate("S1 python source ingested as archive",
     r0.get("status") == "done" and r0.get("files", 0) >= 4,
     str(r0)[:200])

# ---- S2: clone the json.tool CLI verbatim, then RUN it ----
r2 = ctl.handle("plan geojson_tool\n"
                "  issue: a CLI that pretty-prints JSON files\n"
                "  generate geojson_tool.py from json/tool.py\n"
                "end")
f2 = r2.get("files") or {}
tool = f2.get("geojson_tool.py") or ""
gate("S2a script clone resolves",
     r2.get("score", {}).get("fraction") == 1.0 and "geojson_tool.py" in f2,
     str(r2.get("score")) + str(r2.get("unresolved")))
import ast
try:
    ast.parse(tool)
    ok = True
except SyntaxError:
    ok = False
gate("S2b clone parses", ok, "syntax")
wdir = os.path.join(root, "run")
os.makedirs(wdir, exist_ok=True)
with open(os.path.join(wdir, "geojson_tool.py"), "w") as fh:
    fh.write(tool)
with open(os.path.join(wdir, "sample.json"), "w") as fh:
    fh.write('{"a": [1, 2], "b": "text"}')
run = subprocess.run([sys.executable, "geojson_tool.py", "sample.json"],
                     cwd=wdir, capture_output=True, text=True)
gate("S2c the generated script RUNS",
     run.returncode == 0 and _json.loads(run.stdout) ==
     {"a": [1, 2], "b": "text"} and "\n" in run.stdout,
     run.stdout[:100] + run.stderr[-150:])
fit2 = r2.get("fit") or {}
gate("S2d fit evidence unflagged for the right template",
     fit2.get("flagged") is False, str(fit2))

# ---- S3: renaming the import string corrupts the clone (boundary) ----
r3 = ctl.handle("plan broken_clone renaming json to geojson everywhere\n"
                "  generate geojson2.py from json/tool.py\n"
                "end")
tool3 = (r3.get("files") or {}).get("geojson2.py") or ""
gate("S3a import-corruption boundary measured",
     "import geojson" in tool3 or "from geojson" in tool3,
     "the everywhere string-rename rewrites import paths")
os.makedirs(os.path.join(root, "run3"), exist_ok=True)
with open(os.path.join(root, "run3", "geojson2.py"), "w") as fh:
    fh.write(tool3)
run3 = subprocess.run([sys.executable, "geojson2.py"],
                      cwd=os.path.join(root, "run3"),
                      capture_output=True, text=True)
gate("S3b corrupted clone fails at runtime (not silently)",
     run3.returncode != 0 and "geojson" in run3.stderr, run3.stderr[-150:])

# ---- S4: fit evidence on the misfit choice (csv request, json template) ----
r4 = ctl.handle("plan csv_plot\n"
                "  issue: parse csv files and plot the data\n"
                "  generate csv_tool.py from json/tool.py\n"
                "end")
fit4 = r4.get("fit") or {}
gate("S4 fit flags the semantically-unfit template",
     fit4.get("flagged") is True
     and all(w in (fit4.get("missing") or [])
             for w in ("csv", "plot", "data")),
     str(fit4.get("missing")))

# ---- S5: novel logic is refused, not faked ----
r5 = ctl.handle("plan novel\n"
                "  issue: a script that watches a folder and syncs new "
                "files to s3\n"
                "  generate s3_sync.py from json/tool.py\n"
                "end")
fit5 = r5.get("fit") or {}
gate("S5 novel-logic request flagged unfit",
     fit5.get("flagged") is True and fit5.get("coverage", 1.0) < 0.4,
     str(fit5))

print("STDLIB-TEST-DONE %d pass, %d fail" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
