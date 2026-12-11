"""Composed problems on the bash corpus - chains, function libraries,
pipelines, bridges and scale.

P1  chained generation: step 2 uses step 1's output as its template.
P2  function-library scaffold: 37 shell functions, one shared map -
    coherence proven by EXECUTION (renamed recursion, renamed callers).
P3  composed pipeline task: with the CURATED bridge template (lever 1.1,
    fixtures/bridges/pipe_driver) all 4 steps resolve and the driver
    composes the modules at execution time.
P4  assemble (the merge layer) on shell templates: honest refusal.
P5  chained bridge attempt: mechanics resolve at 1.00 while fit flags
    the composed semantics - 'resolving is not solving', machine-detected.
P6  scale: scaffold the whole 129-file examples tree (C sources, an .xz
    binary, extensionless functions) with one shared map.
P7  the solved bridge: with the curated template BOTH score (1.00) and
    fit (unflagged, full coverage) pass - the flip P5 could not reach.
"""
import os
import shutil
import subprocess
import sys

ROOT = "/tmp/rebar_suites/bashcomp"
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(ROOT, exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_LEARN"] = "0"
os.environ["REBAR_SCHEDULE"] = "0"
from rebartools.tool_ctl import ToolCtl  # noqa: E402

BASH = "/tmp/bash"
if not os.path.isdir(BASH):
    print("SKIP bash fixtures absent (/tmp/bash) - clone the bash tree there to run")
    sys.exit(0)
SAMPLE = os.path.join(ROOT, "sample.txt")
with open(SAMPLE, "w") as fh:
    fh.write("alpha\nbeta\n")

# Lever 1.1 - curated bridge templates: copy into the corpus before
# ingest. Curation is corpus work; the machine stays copy+rename.
BRIDGES = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "fixtures", "bridges")
for _b in ("pipe_driver", "runlib"):
    shutil.copy(os.path.join(BRIDGES, _b),
                os.path.join(BASH, "examples", "scripts", _b))

passed = failed = 0


def gate(name, cond, detail=None):
    global passed, failed
    if cond:
        passed += 1
    else:
        failed += 1
        print("FAIL %s: %s" % (name, detail))


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def write_out(files, name, where):
    with open(where, "w") as fh:
        fh.write(files[name])


ctl = ToolCtl(user="u-bashcomp", data=os.path.join(ROOT, "data"))

# ---- P0: corpus ----
r1 = ctl.handle("read the whole repo at %s" % BASH)
arch = ctl.docs["files"] if ctl.docs else []
gate("P0 archive loaded", r1.get("status") == "done"
     and r1.get("files", 0) >= 1500, str(r1)[:150])
gate("P0b function library in archive",
     any(f.endswith("examples/functions/seq") for f in arch)
     and any(f.endswith("examples/functions/shcat") for f in arch),
     "functions missing")

# ---- P1: chained generation - step 2 renames step 1's output ----
plan_p1 = """plan chained renaming shcat to dumpcat everywhere
  generate dump.sh from examples/scripts/cat.sh renaming shcat to dumpcat
  generate dump2.sh from dump.sh renaming dumpcat to dumpcat2
end
"""
rp1 = ctl.handle(plan_p1)
files1 = rp1.get("files") or {}
gate("P1a chained plan resolves at 1.00",
     rp1.get("status") == "done" and rp1.get("score", {}).get("fraction") == 1.0,
     "%s %s" % (rp1.get("status"), rp1.get("score")))
gate("P1b chaining fired", (rp1.get("chained") or 0) >= 1,
     str(rp1.get("chained")))
gate("P1c both artifacts present",
     "dump.sh" in files1 and "dump2.sh" in files1, str(list(files1)))
if "dump2.sh" in files1:
    write_out(files1, "dump2.sh", os.path.join(ROOT, "dump2.sh"))
    write_out(files1, "dump.sh", os.path.join(ROOT, "dump.sh"))
    gate("P1d second-order rename reached the code",
         "dumpcat2" in files1["dump2.sh"], files1["dump2.sh"][:80])
    rr = run(["bash", os.path.join(ROOT, "dump2.sh"), SAMPLE])
    gate("P1e chained artifact RUNS (prints the file)",
         rr.returncode == 0 and rr.stdout == "alpha\nbeta\n",
         "rc=%s out=%r" % (rr.returncode, rr.stdout))
    rr2 = run(["bash", os.path.join(ROOT, "dump.sh"), SAMPLE])
    gate("P1f first artifact runs too",
         rr2.returncode == 0 and rr2.stdout == "alpha\nbeta\n",
         "rc=%s" % rr2.returncode)
else:
    gate("P1d second-order rename reached the code", False, "no dump2.sh")
    gate("P1e chained artifact RUNS (prints the file)", False, "-")
    gate("P1f first artifact runs too", False, "-")

# ---- P2: function-library scaffold - coherence by execution ----
rp2 = ctl.handle("scaffold funclib from examples/functions "
                 "renaming seq to range and shcat to dumpcat")
files2 = rp2.get("output") or {}
gate("P2a funclib scaffold done", rp2.get("status") == "done"
     and len(files2) >= 30, "%s n=%d" % (rp2.get("status"), len(files2)))
gate("P2b files renamed by the map",
     "funclib/range" in files2 and "funclib/dumpcat" in files2
     and "funclib/seq" not in files2, str(list(files2))[:150])
if "funclib/range" in files2:
    gate("P2c recursion renamed coherently in source",
         "range ()" in files2["funclib/range"]
         and "range 1 " in files2["funclib/range"],
         files2["funclib/range"][:120])
    write_out(files2, "funclib/range", os.path.join(ROOT, "range"))
    write_out(files2, "funclib/dumpcat", os.path.join(ROOT, "dumpcat"))
    rr = run(["bash", "-c",
              "source %s/range; range 5" % ROOT])
    gate("P2d renamed RECURSIVE function executes correctly",
         rr.returncode == 0 and rr.stdout.strip() == "1 2 3 4 5",
         "rc=%s out=%r err=%r" % (rr.returncode, rr.stdout, rr.stderr))
    rr = run(["bash", "-c",
              "source %s/dumpcat; dumpcat < %s" % (ROOT, SAMPLE)])
    gate("P2e renamed cat-clone function executes",
         rr.returncode == 0 and rr.stdout == "alpha\nbeta\n",
         "rc=%s out=%r" % (rr.returncode, rr.stdout))
else:
    for nm in ("P2c recursion renamed coherently in source",
               "P2d renamed RECURSIVE function executes correctly",
               "P2e renamed cat-clone function executes"):
        gate(nm, False, "no funclib")

# ---- P3: composed pipeline WITH the curated bridge (lever 1.1) ----
plan_p3 = """plan composed renaming shcat to dumpcat and seq to range everywhere
  issue: print a centered header then the numbers 1 to 5 then the file lines
  generate banner from examples/scripts/center renaming center to banner
  generate seqlib from examples/functions/seq renaming seq to range
  generate dump.sh from examples/scripts/cat.sh renaming shcat to dumpcat
  generate driver from examples/scripts/pipe_driver
end
"""
rp3 = ctl.handle(plan_p3)
files3 = rp3.get("files") or {}
gate("P3a composed plan 4/4 with the curated bridge",
     rp3.get("status") == "done" and rp3.get("score", {}).get("fraction") == 1.0,
     "%s %s" % (rp3.get("status"), rp3.get("score")))
gate("P3b the bridge (driver) artifact present",
     "driver" in files3, str(list(files3)))
gate("P3c the three modules present",
     "banner" in files3 and "seqlib" in files3 and "dump.sh" in files3,
     str(list(files3)))
if all(k in files3 for k in ("banner", "seqlib", "dump.sh", "driver")):
    for nm, key in (("banner", "banner"), ("seqlib", "seqlib"),
                    ("dump.sh", "dump.sh"), ("driver", "driver")):
        write_out(files3, key, os.path.join(ROOT, nm))
    rr = run(["bash", os.path.join(ROOT, "banner")], input="Report\n")
    gate("P3d banner module runs",
         rr.returncode == 0 and "Report" in rr.stdout,
         "rc=%s out=%r" % (rr.returncode, rr.stdout))
    rr = run(["bash", "-c", "source %s/seqlib; range 5" % ROOT])
    gate("P3e sequence module runs",
         rr.returncode == 0 and rr.stdout.strip() == "1 2 3 4 5",
         "out=%r" % rr.stdout)
    rr = run(["bash", os.path.join(ROOT, "driver"),
              os.path.join(ROOT, "dump.sh"),
              os.path.join(ROOT, "banner"), SAMPLE])
    gate("P3f THE BRIDGE COMPOSES: reader piped through driver into banner",
         rr.returncode == 0 and "alpha" in rr.stdout and "beta" in rr.stdout
         and rr.stdout != rr.stdout.lstrip(),
         "rc=%s out=%r" % (rr.returncode, rr.stdout))
else:
    for nm in ("P3d banner module runs", "P3e sequence module runs",
               "P3f THE BRIDGE COMPOSES: reader piped through driver into banner"):
        gate(nm, False, "modules missing")
fit3 = rp3.get("fit") or {}
gate("P3g fit still reports the corpus-honest gap",
     "numbers" in (fit3.get("missing") or []),
     str(fit3)[:200])

# ---- P4: the merge layer on shell templates - honest refusal ----
rp4 = ctl.handle("assemble combined.sh from examples/scripts/cat.sh "
                 "and examples/scripts/center")
gate("P4a merge layer refuses shell templates",
     rp4.get("status") == "abstain"
     and ("parse" in str(rp4.get("detail", ""))
          or "python" in str(rp4.get("detail", "")).lower()),
     str(rp4)[:200])

# ---- P5: chained bridge attempt - resolves, not solves ----
plan_p5 = """plan bridgekit renaming shcat to dumpcat everywhere
  issue: a driver script that runs dump.sh and pipes its output into banner
  generate dump.sh from examples/scripts/cat.sh renaming shcat to dumpcat
  generate driver from dump.sh renaming dumpcat to pipestage
end
"""
rp5 = ctl.handle(plan_p5)
gate("P5a chained bridge resolves mechanically at 1.00",
     rp5.get("status") == "done" and rp5.get("score", {}).get("fraction") == 1.0
     and (rp5.get("chained") or 0) >= 1,
     "%s %s %s" % (rp5.get("status"), rp5.get("score"),
                   rp5.get("chained")))
fit5 = rp5.get("fit") or {}
gate("P5b fit flags the composed gap",
     fit5.get("flagged") is True
     and "banner" in (fit5.get("missing") or []),
     str(fit5)[:250])

# ---- P6: scale - the whole 129-file examples tree, one map ----
rp6 = ctl.handle("scaffold exkit from examples renaming seq to range "
                 "and cat to dump and center to banner")
files6 = rp6.get("output") or {}
b64_6 = rp6.get("output_b64") or {}
gate("P6a exkit scaffold done at scale", rp6.get("status") == "done"
     and len(files6) + len(b64_6) >= 100,
     "%s text=%d b64=%d" % (rp6.get("status"), len(files6), len(b64_6)))
gate("P6b the map renamed across the tree",
     "exkit/functions/range" in files6
     and "exkit/scripts/dump.sh" in files6
     and "exkit/scripts/banner" in files6,
     str(list(files6))[:200])
gate("P6c the .xz binary rode along byte-identical",
     any(k.endswith(".xz") for k in b64_6), str(list(b64_6))[:120])
if "exkit/scripts/dump.sh" in files6 and "exkit/functions/range" in files6:
    write_out(files6, "exkit/scripts/dump.sh",
              os.path.join(ROOT, "ex_dump.sh"))
    write_out(files6, "exkit/functions/range", os.path.join(ROOT, "ex_range"))
    rr = run(["bash", os.path.join(ROOT, "ex_dump.sh"), SAMPLE])
    gate("P6d scaled tree's renamed reader runs",
         rr.returncode == 0 and rr.stdout == "alpha\nbeta\n",
         "rc=%s out=%r" % (rr.returncode, rr.stdout))
    rr = run(["bash", "-c", "source %s/ex_range; range 5" % ROOT])
    gate("P6e scaled tree's renamed recursion runs",
         rr.returncode == 0 and rr.stdout.strip() == "1 2 3 4 5",
         "rc=%s out=%r" % (rr.returncode, rr.stdout))
else:
    gate("P6d scaled tree's renamed reader runs", False, "missing files")
    gate("P6e scaled tree's renamed recursion runs", False, "missing files")

# ---- P7: the solved bridge - curated template flips score AND fit ----
plan_p7 = """plan solved_bridge renaming shcat to dumpcat everywhere
  issue: a driver script that will run dump.sh and pipe its output into banner
  generate dump.sh from examples/scripts/cat.sh renaming shcat to dumpcat
  generate banner from examples/scripts/center renaming center to banner
  generate driver from examples/scripts/pipe_driver renaming pipe_driver to driver
end
"""
rp7 = ctl.handle(plan_p7)
files7 = rp7.get("files") or {}
gate("P7a solved bridge resolves at 1.00",
     rp7.get("status") == "done" and rp7.get("score", {}).get("fraction") == 1.0,
     "%s %s" % (rp7.get("status"), rp7.get("score")))
fit7 = rp7.get("fit") or {}
gate("P7b AND fit is no longer flagged (the flip)",
     fit7.get("flagged") is False and fit7.get("coverage") == 1.0,
     str(fit7)[:250])
if all(k in files7 for k in ("driver", "dump.sh", "banner")):
    for nm, key in (("driver", "driver"), ("dump7.sh", "dump.sh"),
                    ("banner7", "banner")):
        write_out(files7, key, os.path.join(ROOT, nm))
    rr = run(["bash", os.path.join(ROOT, "driver"),
              os.path.join(ROOT, "dump7.sh"),
              os.path.join(ROOT, "banner7"), SAMPLE])
    gate("P7c the solved bridge executes end to end",
         rr.returncode == 0 and "alpha" in rr.stdout and "beta" in rr.stdout
         and rr.stdout != rr.stdout.lstrip(),
         "rc=%s out=%r" % (rr.returncode, rr.stdout))
else:
    gate("P7c the solved bridge executes end to end", False, str(list(files7)))

# ---- P8: fit provenance (lever 2.2) - renames cannot hide concepts ----
plan_p8 = """plan confound renaming center to banner everywhere
  issue: center the file lines read from disk
  generate banner8 from examples/scripts/center renaming center to banner8
end
"""
rp8 = ctl.handle(plan_p8)
fit8 = rp8.get("fit") or {}
gate("P8a rename-confound fixed: 'center' found via provenance",
     "center" not in (fit8.get("missing") or []),
     str(fit8)[:250])
gate("P8b honest: a truly absent concept ('disk') still missing",
     "disk" in (fit8.get("missing") or []),
     str(fit8)[:250])

print("BASH-COMPOSITE-DONE %d/%d" % (passed, passed + failed))
