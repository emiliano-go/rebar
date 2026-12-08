#!/usr/bin/env python3
"""Run every regression suite against its own data root, and report a table.

    python3 run_suites.py            # fast suites, no network, no checkpoints
    python3 run_suites.py --heavy    # also the batteries that need a checkpoint
    python3 run_suites.py -k facts   # only suites whose name contains "facts"

Each suite gets a fresh REBAR_DATA_ROOT so no run can touch a real user's
archives, and REBAR_TOTEM=0 so nothing is written to a memory store.

Exit code 0 means every suite exited 0. The last line a suite prints is the
line reported, because each of them ends with its own verdict.
"""

import argparse
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE_DIRS = ["tool_system", "model", "calc"]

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


def run(path):
    name = os.path.relpath(path, HERE)
    root = os.path.join(tempfile.gettempdir(), "rebar_suites_run",
                        os.path.basename(path)[:-3])
    env = dict(os.environ)
    env["REBAR_TOTEM"] = "0"
    env["REBAR_DATA_ROOT"] = root
    env.pop("REBAR_AUTO_WEB", None)
    try:
        p = subprocess.run(
            [sys.executable, path],
            cwd=HERE, env=env, timeout=TIMEOUT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        lines = [ln for ln in p.stdout.strip().split("\n") if ln.strip()]
        last = lines[-1].strip() if lines else ""
        return name, p.returncode, last
    except subprocess.TimeoutExpired:
        return name, 124, "timeout after %ds" % TIMEOUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heavy", action="store_true", help="include checkpoint suites")
    ap.add_argument("-k", dest="pattern", default="", help="filter by name")
    args = ap.parse_args()

    suites = discover(args.heavy, args.pattern)
    if not suites:
        print("no suites matched")
        return 1

    fails = 0
    rows = []
    for path in suites:
        name, rc, last = run(path)
        rows.append((name, rc, last))
        if rc != 0:
            fails += 1
        print("%-46s %s  %s" % (name, "PASS" if rc == 0 else "FAIL", last[:80]))

    print()
    print("%d suites, %d passed, %d failed" % (len(rows), len(rows) - fails, fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
