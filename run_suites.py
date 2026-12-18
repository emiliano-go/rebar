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
import ast
import atexit
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# `training` was missing from this list, and the cost of that omission was not a
# quieter sweep but a louder lie: eight suites were written and registered in
# sweep.py's manifest for the docs page, so a reader scrolling the suites page saw
# them named as gates, and none of them had ever been executed by the runner that
# writes that page. The training program is the part of this repository whose
# results are quoted most often, so its gates are the ones most worth running.
SUITE_DIRS = ["tool_system", "model", "calc", "training"]

# research/scripts is deliberately not a suite directory. Its files named *_test.py are
# experiment scripts from earlier lines of work rather than gates: gen_test and
# generalize_test fail on import of the model modules they need, rzo_test passes but
# compares optimisers rather than measuring the product, and none of the three is
# discovered here. Said at this line so that a reader who finds one of them concludes the
# boundary is deliberate rather than that a suite went unrecorded - which is exactly the
# reading that hid three real suites from the record until they were counted.

# The engine package (rebartools) lives beside the suites in tool_system/;
# the sibling ../rebar-mcp holds only the tools themselves (the registry
# the engine loads through paths.py's fallback chain). The sibling stays on
# the import path so a suite that reads the registry by path keeps working,
# and its absence is said once below.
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
SLOW = {"bash_test.py": 900, "mathbooks_test.py": 900}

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

# Where the runner writes what it measured. `docs/reference/suites.md` is built
# from this file and said of itself that its numbers are copied rather than
# recomputed, which was true and was the whole problem: nothing recomputed them,
# so the page carried a 900 s bash_test red for a day after the suite had run in
# four seconds, and most of the suites this project actually worked on read "not
# recorded", because a hand written file is only as fresh as the last hand. The
# runner that runs the table writes the table now, and every record carries the
# digest of the suite it measured, so a green line cannot outlive the edit that
# should have made it green-or-nothing. `--no-record` leaves the file alone.
RECORD = os.path.join(HERE, "docs", "_generated", "measured.json")


def digest(path):
    """The digest a record carries, so a green line cannot outlive its edit."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(65536), b""):
                h.update(block)
    except OSError:
        return ""
    return h.hexdigest()


DEPTH_LIMIT = 2
FILE_LIMIT = 80


def _repo_module(name, root):
    """The file a bare or dotted module name resolves to in the repository."""
    tail = os.path.join(*name.split("."))
    for candidate in (tail + ".py", os.path.join(tail, "__init__.py"),
                      os.path.join("training", tail + ".py"),
                      os.path.join("tool_system", tail + ".py"),
                      os.path.join("model", tail + ".py")):
        got = os.path.join(root, candidate)
        if os.path.isfile(got):
            return got
    return None


def _imported_files(path, root, depth=DEPTH_LIMIT, found=None):
    """The repository files this one imports, transitively, to a bounded depth."""
    found = {} if found is None else found
    if depth <= 0 or len(found) >= FILE_LIMIT:
        return found
    try:
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
    except (OSError, SyntaxError):
        return found
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.append(node.module)
    for name in names:
        got = _repo_module(name, root)
        if not got or os.path.abspath(got) in found:
            continue
        found[os.path.abspath(got)] = None
        _imported_files(got, root, depth - 1, found)
    return found


def input_digests(path, root=None):
    """What a pass vouches for: the suite it ran and the modules it exercises.

    The file alone was not enough. eval_interval_test went on reporting a green
    pass for as long as eval_window returned a float where it now returns a rate
    and a row count, because the suite file had not moved and the record guarded
    nothing else - so the page called a dead suite green, which is worse than
    calling it stale. Keys are relative to the repository so a record means the
    same thing wherever it is read from.
    """
    root = root or os.path.dirname(os.path.abspath(__file__))
    out = {}
    try:
        out[os.path.relpath(os.path.abspath(path), root)] = digest(path)
    except OSError:
        pass
    for full in sorted(_imported_files(path, root)):
        out[os.path.relpath(full, root)] = digest(full)
    return {k: v for k, v in out.items() if v}


def record(path, measured, interpreter):
    """Merge what this run measured into the file the suites page is built from.

    A merge rather than a rewrite, because `-k` measures some suites and the
    numbers for the ones it did not run are still the last true thing said about
    them; the page then marks a suite whose file moved on rather than showing its
    old result. Returns how many records were written and how many are known.

    A skipped suite is recorded with its reason, not as a failure: this runner
    already tells "the code is wrong" from "the module is not installed here",
    and a record that flattened the two would put the runner's own verdict back
    through the same confusion.
    """
    blob = {}
    try:
        with open(path) as fh:
            blob = json.load(fh) or {}
    except Exception:
        blob = {}
    suites = blob.get("suites")
    if not isinstance(suites, dict):
        suites = {}
    stamp = time.strftime("%d/%m/%y")
    for rel, rc, status, last, sha in measured:
        suites[os.path.basename(rel)[:-3]] = {
            "file": rel,
            "rc": rc,
            "status": status.lower(),
            "result": last,
            "recorded": stamp,
            "sha256": sha,
            # The modules this pass exercised as well as the file it ran, so a
            # green line cannot outlive an edit to the thing it measures.
            "imports": input_digests(rel),
        }
    blob["suites"] = suites
    blob["recorded"] = stamp
    blob["interpreter"] = interpreter
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(blob, fh, indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)
    return len(measured), len(suites)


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


_RUN_ROOT = None


def run_root():
    """The scratch root this runner process owns, unique to it.

    One shared `rebar_suites_run` root meant two runs started at the same time
    ran suites in the same directory: the second removed the first's fixtures
    mid-run, and the first reported failures that were not the code's. The
    process id separates live runs and the nonce separates a run from the next
    one that reuses its pid, so no run can clobber another's scratch.
    """
    global _RUN_ROOT
    if _RUN_ROOT is None:
        _RUN_ROOT = os.path.join(
            tempfile.gettempdir(), "rebar_suites_run",
            "%d-%s" % (os.getpid(), os.urandom(4).hex()))
        atexit.register(_clean_run_root)
    return _RUN_ROOT


def _clean_run_root():
    """Remove this process's scratch root when the runner exits.

    REBAR_SUITE_KEEP=1 is the documented way to read a failed suite's scratch
    after the run, so the exit cleanup honours it too: without that, the
    per-suite keep below was undone by this handler and the flag kept nothing.
    """
    if _RUN_ROOT and os.environ.get("REBAR_SUITE_KEEP") != "1":
        shutil.rmtree(_RUN_ROOT, ignore_errors=True)


def root_for(path):
    """The scratch root a suite owns, and which is removed after it runs."""
    return os.path.join(run_root(), os.path.basename(path)[:-3])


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
    env["REBAR_BASE_DATE"] = "2026-12-07"
    env["REBAR_DATA_ROOT"] = root
    # A suite's temporary files are its own, so TMPDIR points inside its root
    # rather than at a shared /tmp: fixing the leaks one suite at a time would
    # leave the next suite written to leak again.
    env["TMPDIR"] = scratch
    env.pop("REBAR_AUTO_WEB", None)
    # Every suite gets the same import path, so a suite that passes on its own
    # passes here, and a real failure is never hidden behind an ImportError.
    imports = [HERE, os.path.join(HERE, "tool_system")]
    if os.path.isdir(SIBLING_TOOLS):
        imports.append(SIBLING_TOOLS)
        # the same checkout on the import path is the one the engine's MCP
        # child must run: mcp_home() would otherwise resolve it by package
        # search, and a stale sibling could serve a suite written here
        env.setdefault("REBAR_MCP_HOME", SIBLING_TOOLS)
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
    ap.add_argument("--record", default=RECORD,
                    help="merge the results into this file; the suites page is "
                         "built from it")
    ap.add_argument("--no-record", action="store_true",
                    help="measure without writing results anywhere")
    args = ap.parse_args()

    suites = discover(args.heavy, args.pattern)
    if not suites:
        print("no suites matched")
        return 1

    local_registry = os.path.join(HERE, "tool_system", "rebartools",
                                  "tools_registry.json")
    if not os.path.isfile(local_registry) and not os.path.isdir(SIBLING_TOOLS):
        print("error: no tools_registry.json at %s and no sibling at %s; "
              "suites importing rebartools cannot run" % (local_registry,
                                                          SIBLING_TOOLS))
        return 2

    # Which interpreter ran the table is part of the evidence: the same suites
    # answer differently under one without torch.
    print("interpreter: %s" % args.python)
    print("scratch: %d MB free in %s (floor %d MB)"
          % (free_mb(), tempfile.gettempdir(), MIN_FREE_MB))
    fails = 0
    skips = 0
    rows = []
    measured = []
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
        elif rc == 0 and last.upper().startswith("SKIP"):
            # A suite that could not run says so in its own last line and exits
            # 0, because a skip is not a failure. Counting it as a pass is the
            # mirror of the mistake this runner already fixed in the other
            # direction: the table read "100 suites, 100 passed, 0 skipped"
            # while three corpus suites printed SKIP on that same line, and the
            # page then counted their rows clean.
            skips += 1
            status = "SKIP"
        else:
            status = "PASS" if rc == 0 else "FAIL"
            if rc != 0:
                fails += 1
        rows.append((name, status, last))
        measured.append((name, rc, status, last, digest(path)))
        print("%-46s %s  %s" % (name, status, last[:80]))

    print()
    print("%d suites, %d passed, %d skipped, %d failed"
          % (len(rows), len(rows) - fails - skips, skips, fails))
    if not args.no_record:
        wrote, known = record(args.record, measured, args.python)
        # The default lives in the repository, so it reads as a relative path;
        # anything else is printed as the caller wrote it, since a relative path
        # escaping the repository five levels up is not a path a person can use.
        shown = args.record
        if shown.startswith(HERE + os.sep):
            shown = os.path.relpath(shown, HERE)
        print("recorded %d suite(s) in %s, %d known" % (wrote, shown, known))
        # The page is built from the file this run just wrote, so stopping here
        # would make every audit end by making the documentation stale - which is
        # the staleness this recorder exists to end. Regenerating is part of
        # recording, and a failure is said rather than swallowed: a generated
        # page that silently stopped being generated is how the old table drifted
        # for a day.
        proc = subprocess.run(
            [sys.executable, os.path.join(HERE, "tool_system", "gen_docs.py")],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if proc.returncode == 0:
            print("regenerated the docs pages from that record")
        else:
            tail = (proc.stderr or "").strip().split("\n")[-1]
            print("could not regenerate the docs pages: %s" % tail)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
