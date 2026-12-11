"""Strategy comparison on the real bash corpus (examples + manual):
one-go vs module-per-module for a composite read-and-print task.

Task: 'read a file and print its lines centered' (read and print only).
Strategy A (one-go): a single generate from the monolithic template.
Strategy A2 (toolkit): one scaffold of the whole scripts tree.
Strategy B (modular): one plan, one step per module + a driver step -
the 'intersection' (one script bridging the modules) has no template.
Strategy C (complex): a task whose counter operation has NO template
in the corpus - both strategies are template-blocked.

Every produced artifact is RUN with real bash - proof by execution.
"""
import os
import shutil
import subprocess
import sys

ROOT = "/tmp/rebar_suites/bash"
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


ctl = ToolCtl(user="u-bash", data=os.path.join(ROOT, "data"))

# ---- B1: the corpus - bash source + manual, whole-repo ingest ----
r1 = ctl.handle("read the whole repo at %s" % BASH)
arch = ctl.docs["files"] if ctl.docs else []
gate("B1 archive loaded", r1.get("status") == "done"
     and r1.get("files", 0) >= 1500, str(r1)[:150])
gate("B1b scripts + manual in archive",
     any(f.endswith("examples/scripts/center") for f in arch)
     and any(f.endswith("cat.sh") for f in arch)
     and any(f.endswith("doc/bash.1") for f in arch), "corpus incomplete")

# ---- A: ONE-GO - a single generate from the monolith ----
rA = ctl.handle("generate reporter from examples/scripts/center "
                "renaming center to reporter")
gate("A1 one-go generate resolves", rA.get("status") == "done"
     and rA.get("new_name") == "reporter"
     and rA.get("text_mode") is True, str(rA)[:200])
gate("A1b bash -n validated", rA.get("validated") is True,
     str(rA.get("validated")))
rep = os.path.join(ROOT, "reporter")
with open(rep, "w") as fh:
    fh.write(rA.get("code") or "")
p = run(["bash", rep, SAMPLE])
centered = p.stdout.splitlines()
gate("A2 the generated script RUNS",
     p.returncode == 0 and centered
     and all(ln.startswith("  ") for ln in centered),
     "rc=%s out=%r" % (p.returncode, p.stdout[:80]))

# ---- A2: ONE-GO toolkit - scaffold the whole scripts tree ----
rT = ctl.handle("scaffold toolkit from examples/scripts "
                "renaming cat to dump and center to banner")
outs = rT.get("output") or {}
names = sorted(outs.keys())
gate("T1 toolkit scaffold (extensionless sniffed)",
     rT.get("status") == "done"
     and "toolkit/dump.sh" in names and "toolkit/banner" in names
     and "toolkit/bcalc" in names and "toolkit/zprintf" in names,
     ",".join(names))
tk = os.path.join(ROOT, "toolkit")
for rel, code in outs.items():
    q = os.path.join(ROOT, rel)
    os.makedirs(os.path.dirname(q), exist_ok=True)
    with open(q, "w") as fh:
        fh.write(code)
pp = run(["bash", os.path.join(tk, "dump.sh"), SAMPLE])
pipe = run("bash %s | bash %s" % (os.path.join(tk, "dump.sh"),
                                   os.path.join(tk, "banner")),
           shell=True, cwd=ROOT)
gate("T2 renamed toolkit runs (pipe composition)",
     pp.returncode == 0 and pipe.returncode == 0
     and all(ln.startswith("  ") for ln in pipe.stdout.splitlines()),
     "dump rc=%s pipe rc=%s out=%r" % (pp.returncode, pipe.returncode,
                                       pipe.stdout[:80]))
tfiles = [x for x in (rT.get("files") or []) if x.get("out", "").endswith(
    ("dump.sh", "banner", "bcalc"))]
gate("T3 per-kind validation marks",
     all(x.get("validated") is True for x in tfiles)
     and len(tfiles) == 3, str(tfiles)[:200])

# ---- B: MODULAR - one plan, module per module + intersection ----
PLAN_B = """plan modular renaming cat to dump and center to banner everywhere
  issue: read a file and print its lines centered
  generate dump.sh from examples/scripts/cat.sh
  generate banner from examples/scripts/center
  generate driver from examples/scripts/pipeline_driver
end"""
rB = ctl.handle(PLAN_B)
filesB = rB.get("files") or {}
unresB = rB.get("unresolved") or []
stepsB = rB.get("steps") or []
detB = " ".join((s.get("detail") or "") for s in stepsB)
gate("M1 modular plan compiles 2/3 (driver has no template)",
     rB.get("status") == "done" and len(unresB) == 1
     and "not in the loaded archive" in detB,
     str(unresB)[:150] + detB[:150])
gate("M1b both modules produced",
     "dump.sh" in filesB and "banner" in filesB,
     ",".join(filesB.keys()))
mod = os.path.join(ROOT, "modular")
for rel, code in filesB.items():
    q = os.path.join(mod, rel)
    os.makedirs(os.path.dirname(q), exist_ok=True)
    with open(q, "w") as fh:
        fh.write(code)
pipeB = run("bash %s | bash %s" % (os.path.join(mod, "dump.sh"),
                                   os.path.join(mod, "banner")),
           shell=True, cwd=mod)
gate("M2 modules run, piped (shell = the intersection)",
     pipeB.returncode == 0
     and all(ln.startswith("  ") for ln in pipeB.stdout.splitlines()),
     "rc=%s out=%r" % (pipeB.returncode, pipeB.stdout[:80]))
fitB = rB.get("fit") or {}
gate("M3 fit measured, rename-confound visible",
     fitB.get("coverage") is not None and "centered" in (fitB.get("missing") or []),
     str(fitB)[:220])

# ---- C: COMPLEX task - the counter has NO template ----
PLAN_C = """plan counter_tool
  issue: read a file and print its lines centered and the total line count
  generate banner_mod from examples/scripts/center
  generate counter_mod from examples/scripts/line_counter
end"""
rC = ctl.handle(PLAN_C)
unresC = rC.get("unresolved") or []
detC = " ".join((s.get("detail") or "") for s in (rC.get("steps") or []))
fitC = rC.get("fit") or {}
gate("C1 counter module honestly unresolved",
     rC.get("status") == "done" and len(unresC) == 1
     and "not in the loaded archive" in detC,
     str(unresC)[:150])
gate("C2 fit reports the missing semantics",
     "count" in (fitC.get("missing") or [])
     and "total" in (fitC.get("missing") or []),
     str(fitC)[:250])

# ---- V: differential execution verification (lever 2.4) ----
import skeleton  # noqa: E402

rV = ctl.handle("generate reporter2 from examples/scripts/center "
                "renaming center to reporter2")
bhV = rV.get("behavior") or {}
gate("V1 benign rename: behavior verified equal",
     rV.get("status") == "done" and bhV.get("verified") is True,
     str(bhV)[:150])
# the star case: renaming a bash BUILT-IN passes bash -n but breaks
# behavior - only differential execution catches it
rW = skeleton.generate(["/tmp/bash/examples/scripts/center"],
                       "generate broken from center renaming read to scan")
gate("V2 built-in rename (read->scan) is REFUSED on behavior",
     rW is not None and rW.get("status") == "abstain"
     and "behavior" in str(rW.get("detail", "")),
     str(rW)[:250])
rX = ctl.handle("generate scanner from examples/scripts/cat.sh "
                 "renaming shcat to scanner")
bhX = rX.get("behavior") or {}
gate("V3 .sh template also gets the behavior check",
     rX.get("status") == "done" and bhX.get("verified") is True,
     str(bhX)[:150])

# ---- verdict data: strategy comparison on this corpus/task ----
one_go = (rA.get("status") == "done" and p.returncode == 0)
modular = (rB.get("status") == "done" and pipeB.returncode == 0
           and len(unresB) == 1)
print("VERDICT one-go: %s | modular(+pipe): %s (driver step refused: "
      "%s) | complex task: template-blocked in both" %
      ("SOLVED, runs" if one_go else "blocked",
       "modules SOLVED, run" if modular else "blocked",
       "yes" if unresB else "no"))

print("BASH-TEST-DONE %d/%d" % (passed, passed + failed))
sys.exit(1 if failed else 0)
