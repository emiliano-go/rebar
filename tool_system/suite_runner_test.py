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

The same table reported pair_join_test and loop_measure_test as failures for a
second reason that was not the code's: the runner used whichever interpreter
invoked it, and the system one has no torch, so a suite that needs the model could
only fail. The runner now names the interpreter it used and reports such a suite
as SKIP with the module missing, which is what the second half of this suite
checks.
"""
import os
import re
import subprocess
import sys
import tempfile
import time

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
    local_registry = os.path.join(ROOT, "tool_system", "rebartools",
                                  "tools_registry.json")
    if not os.path.isfile(local_registry):
        print("FAIL suite_runner_test.py: no vendored registry at %s"
              % local_registry)
        return 1

    # Deliberately no PYTHONPATH: the runner has to supply it. Every invocation below
    # passes --no-record, because the runner records into the shared `measured.json` by
    # default: a fixture that exists to make the runner *report* something was writing
    # that report into the record, so the deliberately-full-disk run further down
    # replaced the real registry_contract verdict with a skip, and the skip carried a
    # live free-space figure that changed the page on every run for no reason.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    try:
        p = subprocess.run(
            [sys.executable, os.path.join(ROOT, "run_suites.py"), "-k", SUITE,
             "--no-record"],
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

    # The third way the table read wrong: a suite that needs torch counted as a
    # broken suite when the interpreter had none. Under an interpreter without
    # it the runner must say SKIP and name the module, and still exit 0.
    # Hermetic missing-module fixture: a suite importing a module that
    # cannot exist, so the SKIP path is exercised regardless of which
    # real suites pass or fail today.
    fake = os.path.join(ROOT, "tool_system", "zz_missing_module_test.py")
    with open(fake, "w") as fh:
        fh.write("raise ModuleNotFoundError(\"No module named 'torch'\")\n")
    try:
        p2 = subprocess.run(
            [sys.executable, os.path.join(ROOT, "run_suites.py"), "-k",
             "zz_missing_module", "--no-record"],
            cwd=ROOT, env=env, timeout=300, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.TimeoutExpired:
        check("a suite needing a missing module is reported", False,
              "timed out after 300s")
        os.unlink(fake)
        return 1
    os.unlink(fake)
    out2 = p2.stdout or ""
    row = [ln for ln in out2.splitlines() if "zz_missing_module_test.py" in ln][:1]
    check("a suite needing a missing module is reported SKIP, not FAIL",
          re.search(r"zz_missing_module_test\.py\s+SKIP", out2) is not None
          and "needs torch" in out2, row)
    check("a skipped suite does not fail the run", p2.returncode == 0,
          "exit %s" % p2.returncode)

    # The deadline has to hold for a suite that leaks a child. This one spawns a
    # sleep that inherits its stdout and exits immediately: the pipe stays open,
    # and a runner that kills only its own child waits on it anyway. That is what
    # held a round-91 audit twenty minutes past a 900 s allowance.
    hostile = os.path.join(tempfile.mkdtemp(prefix="suite_runner_"),
                           "hostile_test.py")
    with open(hostile, "w") as fh:
        fh.write("import subprocess\n"
                 "subprocess.Popen(['sleep', '120'])\n"
                 "print('HOSTILE-END')\n")
    run_suites.SLOW[os.path.basename(hostile)] = 2
    t0 = time.time()
    _name, rc, last, _missing = run_suites.run(hostile, sys.executable)
    took = time.time() - t0
    check("a suite that leaks a child is killed at its deadline",
          rc == 124 and took < 30,
          "rc %s after %.1fs: %s" % (rc, took, last))

    # A full machine must say so. The floor is asked before a suite runs, because
    # afterwards there is no way to tell a broken feature from a full disk: on
    # 08/12/26 the same EDQUOT read as four broken cegis gates and as bash_test
    # hanging fifteen minutes past a deadline it passes in four seconds.
    env3 = dict(env)
    env3["REBAR_SUITE_MIN_FREE_MB"] = "999999"
    try:
        p3 = subprocess.run(
            [sys.executable, os.path.join(ROOT, "run_suites.py"), "-k", SUITE,
             "--no-record"],
            cwd=ROOT, env=env3, timeout=120, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.TimeoutExpired:
        check("a full disk is reported instead of run against", False,
              "timed out")
    else:
        out3 = p3.stdout or ""
        row3 = [ln for ln in out3.splitlines() if SUITE in ln][:1]
        check("a full disk is reported as a skip",
              re.search(r"%s\S*\s+SKIP" % SUITE, out3) is not None
              and "MB free" in out3, row3)
        check("a disk skip does not fail the run", p3.returncode == 0,
              "exit %s" % p3.returncode)

    # A suite that reads standard input must get EOF rather than a terminal. The
    # fixture below blocks on readline when one is open, and a runner that passes
    # its own terminal to a suite waits for a person who is not there: that is
    # what held bash_test at zero CPU on /dev/pts/0 for a minute while the same
    # suite finished in four seconds with its input closed.
    reader = os.path.join(tempfile.mkdtemp(prefix="suite_runner_"),
                          "reader_test.py")
    with open(reader, "w") as fh:
        fh.write("import sys\n"
                 "line = sys.stdin.readline()\n"
                 "print('READER-DONE', repr(line))\n")
    run_suites.SLOW[os.path.basename(reader)] = 5
    t0 = time.time()
    _n, rc2, last2, _m = run_suites.run(reader, sys.executable)
    took2 = time.time() - t0
    check("a suite that reads input gets EOF, not a terminal",
          rc2 == 0 and "READER-DONE ''" in last2 and took2 < 30,
          "rc %s after %.1fs: %s" % (rc2, took2, last2))

    # A suite's scratch belongs inside the root this runner owns for it, and that
    # root goes when the suite ends: twenty-eight suites make temp directories and
    # remove none, which is what filled /tmp.
    leaker = os.path.join(tempfile.mkdtemp(prefix="suite_runner_"),
                          "leaker_test.py")
    with open(leaker, "w") as fh:
        fh.write("import tempfile\n"
                 "print(tempfile.mkdtemp(prefix='leaked_'))\n")
    _n3, rc3, where, _m3 = run_suites.run(leaker, sys.executable)
    inside = (rc3 == 0 and where.startswith(
        run_suites.root_for(leaker) + os.sep))
    check("a suite's temp files live inside its own root", inside,
          "rc %s, %s" % (rc3, where))
    check("a suite's scratch is gone when it ends",
          inside and not os.path.exists(where), where)

    # A suite named on the docs page has to be one this runner can reach. The
    # manifest in sweep.py and the discovery here were two separate directory
    # lists, and `training` was in the first and not the second, so eight suites
    # were published as gates and had never been executed by the runner that
    # publishes them. Only names that are suites by the runner's own rule are asked
    # for, because the same manifest also lists plain scripts.
    sys.path.insert(0, HERE)
    import sweep                                            # noqa: E402
    reachable = {os.path.basename(p)
                 for p in run_suites.discover(True, None)}
    named = [(e[0] if isinstance(e, (list, tuple)) else e)
             for e in sweep.SUITES]
    usable = [n for n in named
              if n.endswith("_test.py") or n.endswith("_battery.py")]
    missing = sorted(set(usable) - reachable)
    check("every suite the manifest names is reachable by the runner",
          not missing, "unreachable: %s" % (missing[:5],) if missing else "")
    check("and the manifest names suites to begin with",
          len(usable) > 50, "%d named" % len(usable))

    print()
    print("SUITE-RUNNER-OK" if ok else "SUITE-RUNNER-FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
