"""corpus_click_test - lever 1.2, second corpus: the click repository.

Same claim as corpus_flask_test on a different repo: ingest a real
dependency's sources, scaffold an example app with a coherent map,
then prove it by EXECUTION - the renamed CLI must answer --help with
its renamed subcommands and run one of them.
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

from rebartools.tool_ctl import ToolCtl  # noqa: E402

CLICK = "/tmp/click"
BOOT = "/tmp/rebarboot/bin/python"   # click installed by the suite setup

if not os.path.exists(BOOT):
    # A corpus suite that cannot start its verify interpreter has not failed,
    # it could not run: sweep.py reports this as SKIP, because an environment
    # that is absent is not evidence about the engine either way.
    print("SKIP %s: no verify interpreter at %s (set REBAR_VERIFY_PYTHON)"
          % (os.path.basename(__file__), BOOT))
    sys.exit(0)
ROOT = tempfile.mkdtemp(prefix="rebar_click_")

passed, failed = 0, 0


def gate(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print("PASS %s" % name)
    else:
        failed += 1
        print("FAIL %s | %s" % (name, detail))


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


# venv prerequisite: click itself (the machine copies it, never invents it)
run(["uv", "pip", "install", "--python", BOOT, "click"], timeout=120)

# ---- C0: whole-repo ingest ----
ctl = ToolCtl(user="u-click", data=os.path.join(ROOT, "data"))
r0 = ctl.handle("read the whole repo at %s" % CLICK)
gate("C0a click repo ingested whole",
     r0.get("status") == "done" and r0.get("files", 0) >= 150,
     "%s files=%s" % (r0.get("status"), r0.get("files")))

# ---- C1: scaffold the naval example, renamed ----
r1 = ctl.handle("scaffold fleet_app from examples/naval renaming "
                "ship to vessel and mine to torpedo everywhere")
files = r1.get("output") or {}
code = files.get("fleet_app/naval.py", "")
gate("C1a scaffold done", r1.get("status") == "done"
     and r1.get("action") == "scaffold", r1.get("detail", "")[:200])
gate("C1b python parses",
     r1.get("validated_bad", 1) == 0,
     "bad=%s" % r1.get("validated_bad"))
gate("C1c map reported",
     r1.get("renames") == {"ship": "vessel", "mine": "torpedo"},
     str(r1.get("renames")))
gate("C1d groups and decorators renamed coherently",
     "def vessel():" in code and "@vessel.command" in code
     and "def torpedo():" in code and "@torpedo.command" in code
     and "@ship.command" not in code,
     [l_ for l_ in code.splitlines() if l_.startswith("def ")
      or ".command(" in l_][:8])

# ---- C2: extract and EXECUTE the renamed CLI ----
for out_path, c in files.items():
    dest = os.path.join(ROOT, out_path)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w", encoding="utf-8") as fh:
        fh.write(c)

# naval.py has no __main__ guard - the CLI must be invoked directly.
def invoke(args):
    """Run the scaffolded naval CLI through its cli() entry point."""
    return run([BOOT, "-c",
                "import sys; sys.argv = %r; sys.path.insert(0, %r); "
                "import naval; naval.cli()" % (["naval"] + args,
                                                os.path.join(ROOT,
                                                             "fleet_app"))],
               timeout=60)


rr = invoke(["vessel", "new", "Bismarck"])
gate("C2a the renamed CLI executes: 'Created vessel Bismarck'",
     rr.returncode == 0 and "Created vessel Bismarck" in rr.stdout
     and "ship" not in rr.stdout,
     "rc=%s out=%s err=%s" % (rr.returncode, rr.stdout[:150],
                              rr.stderr[-200:]))
rr = invoke(["torpedo", "remove", "1", "2"])
gate("C2b the second renamed group executes",
     rr.returncode == 0 and "Removed torpedo at 1.0,2.0" in rr.stdout,
     "rc=%s out=%s err=%s" % (rr.returncode, rr.stdout[:150],
                              rr.stderr[-200:]))
rr = invoke(["vessel", "move", "Bismarck", "10", "20"])
gate("C2c the renamed move command executes (f-string renamed)",
     rr.returncode == 0 and "vessel" in rr.stdout and "Bismarck" in rr.stdout,
     "rc=%s out=%s err=%s" % (rr.returncode, rr.stdout[:150],
                              rr.stderr[-200:]))

shutil.rmtree(ROOT, ignore_errors=True)
print("CLICK-DONE %d pass, %d fail" % (passed, failed))
sys.exit(1 if failed else 0)
