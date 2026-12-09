"""The evidence runner gives every suite the sibling tool packages on its path.

Rule 3 of the review runs every suite every tenth round. The run on 08/12/26
reported 66 failures whose last line was "ModuleNotFoundError: No module named
'rebartools'": rebartools lives in the sibling repository ../rebar-mcp, and the
runner passed the caller's PYTHONPATH through untouched. Nothing was broken, but
the table read as a broken project, which is the failure mode a scoreboard cannot
afford.

This holds the runner to putting the sibling on the path itself, with the caller's
environment deliberately stripped of PYTHONPATH, and it reads the runner's own
summary line rather than a suite's.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SUITE = "registry_contract"      # a suite that imports rebartools

ok = True


def check(name, cond, note=""):
    global ok
    print("%s %s%s" % ("PASS" if cond else "FAIL", name,
                       ("  [%s]" % str(note)[:200]) if note else ""))
    ok = ok and bool(cond)


def main():
    sibling = os.path.join(os.path.dirname(ROOT), "rebar-mcp")
    if not os.path.isdir(sibling):
        print("SKIP suite_runner_test.py: no sibling at %s" % sibling)
        return 0

    # Deliberately no PYTHONPATH: the runner has to supply it.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    try:
        p = subprocess.run(
            [sys.executable, os.path.join(ROOT, "run_suites.py"), "-k", SUITE],
            cwd=ROOT, env=env, timeout=300, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.TimeoutExpired:
        check("the runner finishes", False, "timed out after 300s")
        return 1

    out = p.stdout or ""
    check("the runner exits 0", p.returncode == 0,
          "exit %s; last line %r" % (p.returncode,
                                     (out.strip().splitlines() or [""])[-1]))
    check("no suite is reported as failing",
          re.search(r"0 failed", out) is not None,
          (out.strip().splitlines() or [""])[-1])
    check("the suite asked for is the one it reported",
          re.search(r"^tool_system/%s_test\.py\s+PASS" % SUITE, out, re.M)
          is not None, [ln for ln in out.splitlines() if SUITE in ln][:1])
    check("no import error anywhere in the table",
          "ModuleNotFoundError" not in out,
          [ln for ln in out.splitlines() if "ModuleNotFoundError" in ln][:1])

    # The other half of an unreadable table: a suite that needs more than the
    # default deadline reported as failing. bash_test passes in about four
    # minutes on its own, and the tenth-round audit called that a failure.
    sys.path.insert(0, ROOT)
    try:
        import run_suites
        check("a suite known to be slow is allowed longer than the default",
              run_suites.SLOW.get("bash_test.py", 0) > run_suites.TIMEOUT,
              (run_suites.TIMEOUT, run_suites.SLOW))
    except Exception as e:
        check("the runner's own deadline table can be read", False,
              "%s: %s" % (type(e).__name__, e))

    print()
    print("SUITE-RUNNER-OK" if ok else "SUITE-RUNNER-FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
