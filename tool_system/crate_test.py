#!/usr/bin/env python
"""Regression suite for tool_system/crate.py.

    .venv/bin/python tool_system/crate_test.py

The contract under test is the bounded-task one: a spec that is not bounded
is refused, a crate that leaves its path lease is vetoed, a worker over its
deadline is killed rather than waited for, verification failures are vetoes,
and only passing commits integrate. Every scenario runs against a throwaway
git repository; nothing here touches the real checkout or the network.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import crate  # noqa: E402

CHECKS = 0
FAILS = []


def check(name, cond, detail=""):
    global CHECKS
    CHECKS += 1
    if cond:
        print("PASS %s" % name)
    else:
        FAILS.append(name)
        print("FAIL %s  %s" % (name, detail))


def sh(*args, cwd=None):
    done = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError("%s failed: %s" % (" ".join(args),
                                             done.stderr.strip()))
    return done.stdout


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def make_repo(path):
    os.makedirs(path)
    sh("git", "init", "-q", cwd=path)
    write(os.path.join(path, "docs", "a.md"), "base\n")
    sh("git", "add", "-A", cwd=path)
    sh("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
       "-m", "base", cwd=path)
    return path


def head(repo):
    return sh("git", "-C", repo, "rev-parse", "HEAD").strip()


def py(code):
    return [sys.executable, "-c", code]


def contract(**over):
    base = {
        "kind": "edit",
        "goal": "touch docs",
        "allowed_paths": ["docs/**"],
        "worker": {"argv": py("open('docs/a.md','a').write('worker\\n')"),
                   "timeout_s": 30},
        "verify": [{"name": "smoke", "argv": py("import sys; sys.exit(0)"),
                    "timeout_s": 30}],
    }
    base.update(over)
    return base


def spec(repo, crates, **over):
    out = {"name": "suite", "repo": repo, "crates": crates}
    out.update(over)
    return out


def planned(root, repo, crates, **over):
    return crate.plan(spec(repo, crates, **over), root=root)


def result_of(run_dir, crate_id):
    path = os.path.join(run_dir, "crates", crate_id, "result.json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def gate_of(run_dir, crate_id):
    path = os.path.join(run_dir, "crates", crate_id, "gate.json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def raises(fn, kind):
    try:
        fn()
    except kind:
        return True
    except Exception:
        return False
    return False


def test_contract():
    check("a bounded contract validates",
          crate.validate_contract(contract()) == [],
          crate.validate_contract(contract()))
    for label, bad in (
            ("an absolute path", contract(allowed_paths=["/etc/passwd"])),
            ("a parent traversal", contract(allowed_paths=["docs/../../etc"])),
            ("a secret in worker.env",
             contract(worker={"argv": py("pass"), "env": {"API_TOKEN": "x"}})),
            ("a task with no verify", contract(verify=[])),
            ("a worker with no argv", contract(worker={"argv": []})),
            ("an unknown kind", contract(kind="deploy"))):
        errors = crate.validate_contract(bad)
        check("%s is refused" % label, bool(errors), errors)
    check("a limit above the hard cap is refused",
          raises(lambda: crate._resolve_limits({"max_concurrency": 99}),
                 crate.ContractError))


def test_plan(root, repo):
    first = planned(root, repo, [contract()])
    second = planned(root, repo, [contract()])
    check("replanning the same spec is idempotent",
          first["run"] == second["run"] and second["created"] is False,
          (first, second))
    task_path = os.path.join(first["dir"], "crates", first["crates"][0],
                             "task.json")
    with open(task_path, encoding="utf-8") as handle:
        task = json.load(handle)
    check("the task records the resolved base",
          task["base"] == head(repo), task["base"])
    check("a prompt is written for a harness or CLI worker",
          os.path.exists(os.path.join(first["dir"], "crates",
                                      first["crates"][0], "prompt.md")))
    check("the worktree does not exist before the run",
          not os.path.exists(task["worktree"]))
    check("a crate root inside a checkout is refused",
          raises(lambda: crate.ensure_root(os.path.join(repo, "scratch")),
                 crate.CrateError))


def test_pass(root, repo):
    summary = crate.run(planned(root, repo, [contract()])["dir"])
    row = summary["crates"][0]
    check("a passing crate exits 0",
          summary["exit"] == 0 and row["state"] == crate.PASSED, summary)
    run_dir = os.path.join(root, "runs", summary["run"])
    result = result_of(run_dir, row["crate"])
    check("the result carries a commit and a diffstat",
          bool(result["commit"]) and result["diffstat"]["files"] == 1, result)
    check("the result carries worker and contract provenance",
          result["provenance"]["worker"] and result["provenance"]["contract"],
          result["provenance"])
    check("the candidate commit is on its own branch",
          sh("git", "-C", repo, "log", "-1", "--format=%s",
             result["commit"]).strip().startswith("crate:"))
    st = crate.status(run_dir)
    check("status aggregates a passing run", st["exit"] == 0, st)
    merged = crate.merge(run_dir)
    check("a passing crate integrates", merged["exit"] == 0
          and len(merged["merged"]) == 1, merged)
    with open(os.path.join(merged["worktree"], "docs", "a.md"),
              encoding="utf-8") as handle:
        text = handle.read()
    check("the integration worktree holds the change", "worker" in text, text)
    again = crate.merge(run_dir)
    check("merging twice returns the recorded result",
          again.get("cached") is True, again)
    cleaned = crate.cleanup(run_dir)
    check("a passed worktree is cleaned up",
          any(a["action"] == "removed" for a in cleaned["actions"]), cleaned)
    return run_dir


def test_path_violation(root, repo):
    bad = contract(worker={
        "argv": py("import os; os.makedirs('tool_system', exist_ok=True); "
                   "open('tool_system/x.py','w').write('x')"),
        "timeout_s": 30})
    summary = crate.run(planned(root, repo, [bad], name="outside")["dir"])
    row = summary["crates"][0]
    check("a path outside the contract is vetoed",
          row["state"] == crate.FAILED and summary["exit"] == 1, summary)
    run_dir = os.path.join(root, "runs", summary["run"])
    gate = gate_of(run_dir, row["crate"])
    check("the gate names the offending path",
          any("outside the contract" in reason for reason in gate["reasons"]),
          gate["reasons"])
    with open(os.path.join(run_dir, "crates", row["crate"], "task.json"),
              encoding="utf-8") as handle:
        task = json.load(handle)
    check("a failed worktree is kept as evidence",
          os.path.exists(task["worktree"]))


def test_verify_failure(root, repo):
    red = contract(verify=[{"name": "red", "argv": py("import sys; sys.exit(1)"),
                            "timeout_s": 30}])
    summary = crate.run(planned(root, repo, [red], name="red")["dir"])
    row = summary["crates"][0]
    run_dir = os.path.join(root, "runs", summary["run"])
    gate = gate_of(run_dir, row["crate"])
    check("a failing verification command is a veto",
          row["state"] == crate.FAILED
          and any("verify red exited 1" in reason
                  for reason in gate["reasons"]), gate["reasons"])


def test_timeout(root, repo):
    slow = contract(worker={"argv": py("import time; time.sleep(30)"),
                            "timeout_s": 1})
    started = time.monotonic()
    summary = crate.run(planned(root, repo, [slow], name="slow")["dir"])
    elapsed = time.monotonic() - started
    row = summary["crates"][0]
    check("a worker over its deadline is killed, not waited for",
          row["state"] == crate.TIMEOUT and elapsed < 10,
          (row, elapsed))
    check("a timeout is a budget exit, not a pass", summary["exit"] == 3,
          summary)


def test_budget(root, repo):
    wide = contract(
        worker={"argv": py("open('docs/b.md','w').write('b\\n'); "
                           "open('docs/a.md','a').write('more\\n')"),
                "timeout_s": 30},
        budget={"max_files": 1})
    summary = crate.run(planned(root, repo, [wide], name="wide")["dir"])
    run_dir = os.path.join(root, "runs", summary["run"])
    gate = gate_of(run_dir, summary["crates"][0]["crate"])
    check("a diff over the file budget is a veto",
          any("files changed, budget is" in reason
              for reason in gate["reasons"]), gate["reasons"])


def test_leases(root, repo):
    check("two crates claiming one path are refused",
          raises(lambda: planned(root, repo, [contract(), contract()],
                                 name="lease"), crate.ContractError))
    summary = planned(root, repo, [contract(), contract()], name="overlap",
                      allow_overlap=True)
    check("allow_overlap plans them", len(summary["crates"]) == 2, summary)


def test_conflict(root, repo):
    left = contract(worker={"argv": py("open('docs/a.md','w').write('left\\n')"),
                            "timeout_s": 30})
    right = contract(worker={"argv": py("open('docs/a.md','w').write('right\\n')"),
                             "timeout_s": 30})
    run_dir = planned(root, repo, [left, right], name="conflict",
                      allow_overlap=True)["dir"]
    summary = crate.run(run_dir)
    check("both overlapping crates can still pass alone", summary["exit"] == 0,
          summary)
    merged = crate.merge(run_dir)
    check("a cherry-pick conflict is returned to the owner",
          merged["exit"] == 1 and merged["conflicts"], merged)
    states = [row["state"] for row in crate.status(run_dir)["crates"]]
    check("the conflicted crate is marked needs_owner",
          crate.NEEDS_OWNER in states, states)


def main():
    # The crate root must live outside the checkout, so the suite owns two
    # throwaway trees: one is the git repository, the other the crate root.
    root = tempfile.mkdtemp(prefix="crate-suite-")
    checkout = tempfile.mkdtemp(prefix="crate-repo-")
    try:
        repo = make_repo(os.path.join(checkout, "repo"))
        test_contract()
        test_plan(root, repo)
        test_pass(root, repo)
        test_path_violation(root, repo)
        test_verify_failure(root, repo)
        test_timeout(root, repo)
        test_budget(root, repo)
        test_leases(root, repo)
        test_conflict(root, repo)
    finally:
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(checkout, ignore_errors=True)
    print("\n%d checks, %d failed" % (CHECKS, len(FAILS)))
    if FAILS:
        print("FAILED: %s" % ", ".join(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
