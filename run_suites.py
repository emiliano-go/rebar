#!/usr/bin/env python3
"""Run every regression suite against its own data root, and report a table.

    python3 run_suites.py            # fast suites, no network, no checkpoints
    python3 run_suites.py --heavy    # also the batteries that need a checkpoint
    python3 run_suites.py -k facts   # only suites whose name contains "facts"
    python3 run_suites.py --python ../accroresolv/.venv/bin/python
                                     # the interpreter that has torch

Each suite gets a fresh REBAR_DATA_ROOT so no run can touch a real user's
archives, and REBAR_TOTEM=0 so nothing is written to a memory store.

Exit code 0 means nothing failed. A suite that needs a module this interpreter
does not have is reported SKIP with the module named, not FAIL: the caller can
tell "the code is wrong" from "the model is not installed here", which a table
that says neither cannot.
"""

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE_DIRS = ["tool_system", "model", "calc"]

# The tool packages live beside this repository, not inside it: rebartools is in
# ../rebar-mcp. A suite that imports it fails with ModuleNotFoundError, which a
# reader sees as dozens of broken suites rather than as one missing path, so the
# sibling is put on the import path here and its absence is said once below.
SIBLING_TOOLS = os.path.join(os.path.dirname(HERE), "rebar-mcp")

# Suites that need a checkpoint, a corpus, or many minutes: opt in.
HEAVY = {
    "paraphrase_battery.py",
    "bfcl_run.py",
    "snips_run.py",
    "longmemeval_run.py",
    "enterprise_bench.py",
    "pair_battery.py",
    "args_battery.py",
    "tool_eval.py",
}

# Not suites: helpers, data generators, servers.
SKIP = {
    "isolate_suites.py",
    "pair_scorer.py",
    "pair_data.py",
    "add_smalltalk.py",
    "jobs_tick.py",
    "launch_rebar.sh",
}

TIMEOUT = 300

# A suite that needs longer than the default is given the room it needs by name.
# A suite killed at the deadline is not evidence either way, and reporting it as
# FAIL is a measurement artifact of this runner rather than a fault. bash_test
# writes the most scratch of any suite here: the tenth-round audit recorded it
# taking four minutes and then timing out, and on 08/12/26 it turned out to run
# in four seconds once /tmp could write again, so the allowance is headroom for a
# slow machine and the disk floor below is what catches the case that made it slow.
SLOW = {"bash_test.py": 900}

# Modules a suite may need that are not in the interpreter this runs under. The
# runner asks which interpreter it used and reads the module a failing suite says
# it is missing, so "torch is not installed here" is reported as SKIP instead of
# as a broken suite: the tenth-round audit counted pair_join_test and
# loop_measure_test as failures for exactly that, and both pass under the
# interpreter the service runs.
OPTIONAL_MODULES = {"torch"}
MISSING_MODULE = re.compile(r"No module named '([^']+)'")

# A suite that cannot write its fixtures fails in its own vocabulary: a manifest
# that will not save, a scaffold with no files, a clone that dies. On 08/12/26 a
# leaked fixture tree had filled /tmp, and the same EDQUOT read as four broken
# cegis gates and as bash_test hanging for fifteen minutes past a deadline it
# passes in four seconds when the disk can write. The floor turns that into one
# sentence, so a full machine is never reported as broken code.
MIN_FREE_MB = int(os.environ.get("REBAR_SUITE_MIN_FREE_MB") or 500)


def free_mb():
    st = os.statvfs(tempfile.gettempdir())
    return (st.f_bavail * st.f_frsize) // (1024 * 1024)


def discover(heavy, pattern):
    out = []
    for d in SUITE_DIRS:
        base = os.path.join(HERE, d)
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            if not name.endswith(".py") or name in SKIP:
                continue
            is_suite = (
                name.endswith("_test.py")
                or name.endswith("_battery.py")
                or name in HEAVY
            )
            if not is_suite:
                continue
            if name in HEAVY and not heavy:
                continue
            if pattern and pattern not in name:
                continue
            out.append(os.path.join(base, name))
    return out


def root_for(path):
    """The scratch root a suite owns, and which is removed after it runs."""
    return os.path.join(tempfile.gettempdir(), "rebar_suites_run",
                        os.path.basename(path)[:-3])


def run(path, python):
    name = os.path.relpath(path, HERE)
    free = free_mb()
    if free < MIN_FREE_MB:
        # Asked before the suite runs, because after it runs there is no way to
        # tell a broken feature from a full disk in the suite's own words.
        return (name, 125, "needs about %d MB of scratch, %d MB free in %s"
                % (MIN_FREE_MB, free, tempfile.gettempdir()), "disk")
    root = root_for(path)
    try:
        return _spawn(path, name, python, root)
    finally:
        # Everything a suite creates belongs to it, so it goes with the root.
        # Twenty-eight suites here call mkdtemp and remove nothing, and one of
        # them leaked a 59 MB clone per run until /tmp could not take a write and
        # two other suites were reported as broken code. REBAR_SUITE_KEEP=1 keeps
        # the root to read after a failure.
        if os.environ.get("REBAR_SUITE_KEEP") != "1":
            shutil.rmtree(root, ignore_errors=True)


def _spawn(path, name, python, root):
    scratch = os.path.join(root, "tmp")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(scratch, exist_ok=True)
    env = dict(os.environ)
    env["REBAR_TOTEM"] = "0"
    env["REBAR_DATA_ROOT"] = root
    # A suite's temporary files are its own, so TMPDIR points inside its root
    # rather than at a shared /tmp: fixing the leaks one suite at a time would
    # leave the next suite written to leak again.
    env["TMPDIR"] = scratch
    env.pop("REBAR_AUTO_WEB", None)
    # Every suite gets the same import path, so a suite that passes on its own
    # passes here, and a real failure is never hidden behind an ImportError.
    imports = [HERE]
    if os.path.isdir(SIBLING_TOOLS):
        imports.append(SIBLING_TOOLS)
    if env.get("PYTHONPATH"):
        imports.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(imports)
    deadline = SLOW.get(os.path.basename(path), TIMEOUT)
    # The deadline has to hold for a suite that spawns children. subprocess.run
    # kills its own child and then waits for the pipe to close, and a grandchild
    # holding stdout keeps that pipe open, so a suite that leaks a child keeps the
    # whole run waiting long past a deadline that has already expired: bash_test
    # held a round-91 audit for twenty minutes past its 900 s allowance. The suite
    # gets its own process group, and the group is what gets killed, so "timeout"
    # means the suite stopped rather than that this runner is still waiting.
    # Never a terminal. bash_test runs a toolkit script that reads its standard
    # input when it is given no file, and with the controlling terminal inherited
    # that read waits for a person who is not there: the suite sat at zero CPU on
    # /dev/pts/0 while the same suite finished in four seconds with input closed.
    # A runner hands suites EOF, so a suite that reads input is exercising a
    # fixture rather than asking the machine's owner a question.
    p = subprocess.Popen(
        [python, path], cwd=HERE, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    pgid = os.getpgid(p.pid)
    try:
        out, _ = p.communicate(timeout=deadline)
    except subprocess.TimeoutExpired:
        # the group id is read from the live child, so it has to be taken before
        # any wait: a suite that exits and leaves a child behind has no pid left
        # to look up, and its group is the only handle on the leaked child.
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            p.kill()
        p.communicate()
        return name, 124, "timeout after %ds" % deadline, None
    rc = p.returncode
    lines = [ln for ln in (out or "").strip().split("\n") if ln.strip()]
    last = lines[-1].strip() if lines else ""
    missing = None
    if rc != 0:
        m = MISSING_MODULE.search(out or "")
        if m and m.group(1) in OPTIONAL_MODULES:
            missing = m.group(1)
    return name, rc, last, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heavy", action="store_true", help="include checkpoint suites")
    ap.add_argument("-k", dest="pattern", default="", help="filter by name")
    ap.add_argument("-p", "--python", default=sys.executable,
                    help="interpreter to run the suites with")
    args = ap.parse_args()

    suites = discover(args.heavy, args.pattern)
    if not suites:
        print("no suites matched")
        return 1

    if not os.path.isdir(SIBLING_TOOLS):
        # Its import failure would surface as one suite failing per importer,
        # so the single thing actually wrong is said once and named.
        print("warning: %s is missing, so every suite importing rebartools "
              "will fail with ModuleNotFoundError" % SIBLING_TOOLS)

    # Which interpreter ran the table is part of the evidence: the same suites
    # answer differently under one without torch.
    print("interpreter: %s" % args.python)
    print("scratch: %d MB free in %s (floor %d MB)"
          % (free_mb(), tempfile.gettempdir(), MIN_FREE_MB))
    fails = 0
    skips = 0
    rows = []
    for path in suites:
        name, rc, last, missing = run(path, args.python)
        if missing == "disk":
            # last already says how much is free and what the suite needs
            skips += 1
            status = "SKIP"
        elif missing:
            skips += 1
            status = "SKIP"
            last = "needs %s: rerun with --python <interpreter that has it>" % missing
        else:
            status = "PASS" if rc == 0 else "FAIL"
            if rc != 0:
                fails += 1
        rows.append((name, status, last))
        print("%-46s %s  %s" % (name, status, last[:80]))

    print()
    print("%d suites, %d passed, %d skipped, %d failed"
          % (len(rows), len(rows) - fails - skips, skips, fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
