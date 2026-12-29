#!/usr/bin/env python3
"""rebar_subagent_check: the baseline verification for a subagent crate.

Why this exists
---------------
A crate must declare at least one verification command, and a caller who only
has a request ("add a note to the docs") has no test command to name.  This is
the honest floor for any bounded text edit: it reads the crate's own task and
worktree and vetoes the things a text edit should never produce.

It is not a substitute for a real test.  It checks, for every path the crate
changed against its base commit:

* the path is inside the task's allowed paths and outside its forbidden ones
  (the same lease rule the orchestrator enforces, re-run independently);
* the file is not binary and decodes as UTF-8;
* no merge-conflict marker was committed;
* a ``.py`` file compiles and a ``.json`` file parses.

Inputs are crate's own environment: ``$CRATE_TASK`` (which carries the
worktree, base and lease) and the worktree itself.  Exit 0 passes, 1 vetoes
with reasons, 2 means the task could not be read.  The output is one bounded
JSON object so the reason ends up in the crate gate without a log search.
"""
import argparse
import json
import os
import subprocess
import sys

from crate_contract import _match_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MAX_FILE_BYTES = 2 << 20
CONFLICT = ("<<<<<<< ", ">>>>>>> ")


def _git(worktree, *args):
    done = subprocess.run(["git", "-C", worktree] + list(args),
                          capture_output=True, text=True, errors="replace",
                          timeout=60)
    return done.returncode, done.stdout, done.stderr


def _changed(worktree, base):
    rc, out, err = _git(worktree, "diff", "--name-only", "-z",
                       "%s..HEAD" % base)
    if rc != 0:
        raise RuntimeError("cannot list the crate diff: %s"
                           % (err or out).strip()[:300])
    return [path for path in out.split("\0") if path]


def check_file(worktree, path):
    """Reasons one changed path is not an acceptable text edit."""
    reasons = []
    full = os.path.join(worktree, path)
    if not os.path.exists(full):
        return reasons                     # a deletion has no content to check
    if os.path.islink(full):
        return ["symlink changed: %s" % path]
    if os.path.getsize(full) > MAX_FILE_BYTES:
        return ["file is larger than %d bytes: %s" % (MAX_FILE_BYTES, path)]
    with open(full, "rb") as handle:
        raw = handle.read()
    if b"\0" in raw:
        return ["binary file changed: %s" % path]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return ["not UTF-8: %s (%s)" % (path, exc)]
    for number, line in enumerate(text.splitlines(), 1):
        if line.startswith(CONFLICT):
            reasons.append("conflict marker at %s:%d" % (path, number))
            break
    if path.endswith(".py"):
        try:
            compile(text, path, "exec")
        except SyntaxError as exc:
            reasons.append("python does not compile: %s: %s" % (path, exc))
    if path.endswith(".json"):
        try:
            json.loads(text)
        except ValueError as exc:
            reasons.append("invalid JSON: %s: %s" % (path, exc))
    return reasons


def check_evidence(worktree, files):
    """Reasons a research lane did not leave one valid evidence document."""
    research_plan = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'research_plan')

    reasons = []
    evidence_files = [path for path in files
                      if path.endswith("/evidence.json")]
    if not evidence_files:
        reasons.append("no evidence.json under the lane lease")
    for path in evidence_files:
        full = os.path.join(worktree, path)
        if not os.path.exists(full):
            reasons.append("evidence file was deleted: %s" % path)
            continue
        try:
            with open(full, encoding="utf-8") as handle:
                document = json.load(handle)
        except (OSError, ValueError) as exc:
            reasons.append("evidence is not readable JSON: %s: %s"
                           % (path, exc))
            continue
        for error in research_plan.validate_evidence(document):
            reasons.append("%s: %s" % (path, error))
        if not document.get("lane"):
            reasons.append("%s: evidence has no lane" % path)
    return reasons


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="rebar_subagent_check",
        description="Baseline verification for a subagent crate.")
    parser.add_argument("--evidence", action="store_true",
                        help="also require one valid evidence.json under the "
                             "lane lease (research crates)")
    args = parser.parse_args(argv)
    task_path = os.environ.get("CRATE_TASK")
    if not task_path or not os.path.exists(task_path):
        print(json.dumps({"ok": False, "error": "CRATE_TASK is not set"}))
        return 2
    try:
        with open(task_path, encoding="utf-8") as handle:
            task = json.load(handle)
    except (OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": "cannot read task: %s" % exc}))
        return 2
    worktree = task.get("worktree") or os.environ.get("CRATE_WORKTREE")
    if not worktree or not os.path.isdir(worktree):
        print(json.dumps({"ok": False, "error": "no worktree"}))
        return 2
    allowed = task.get("allowed_paths") or []
    forbidden = task.get("forbidden_paths") or []
    try:
        files = _changed(worktree, task["base"])
    except (RuntimeError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2

    reasons = []
    for path in files:
        if not any(_match_path(path, pattern) for pattern in allowed):
            reasons.append("path outside the lease: %s" % path)
            continue
        if any(_match_path(path, pattern) for pattern in forbidden):
            reasons.append("forbidden path changed: %s" % path)
            continue
        reasons += check_file(worktree, path)
    if args.evidence:
        reasons += check_evidence(worktree, files)
    print(json.dumps({"ok": not reasons, "files": files, "reasons": reasons},
                     sort_keys=True))
    return 0 if not reasons else 1


if __name__ == "__main__":
    sys.exit(main())
