"""rebar_pr + outline suite (rebar-code round 2).

Everything runs inside one scratch git repository built by this file:
v1 is committed, the worktree then carries a modified file (with a
pre-existing issue on an UNCHANGED line that must not be reported), a new
staged file, an untracked file, and a deletion. The scope-discipline gates
(P3) are the heart of the suite: diff review reports only what the diff
touches.

Also covers: AST function-level changes, triage ranking, the TODO
inventory, the outline organ, renderer output, ToolCtl end-to-end wiring,
and the no-hijack guards (docs-diff questions, reminders, shopping lists).
"""
import os
import subprocess
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebar_api
import rebar_code
import rebar_pr
import rebartools.tool_ctl as tool_ctl

PASS = FAIL = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, detail))


def git(repo, *args, check=True):
    r = subprocess.run(["git", "-C", repo] + list(args),
                       capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError("git %s: %s" % (args, r.stderr))
    return r.stdout


def W(root, rel, s):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p) or root, exist_ok=True)
    with open(p, "w") as fh:
        fh.write(s)
    return p


# ---------- fixture ----------
REPO = tempfile.mkdtemp(prefix="lcpr_repo_")
git(REPO, "init", "-q")
git(REPO, "config", "user.email", "t@example.com")
git(REPO, "config", "user.name", "T")

W(REPO, "src/a.py",
  "import os\n\n\n"
  "def keep_fn(x):\n    return x + 1\n\n\n"
  "def chg_fn(x):\n    return x * 2\n")
W(REPO, "src/b.py",
  "import sys\n\n\n"
  "def risky(items=[]):\n    return sorted(items)\n")
W(REPO, "src/c.py", "raise NotImplementedError\n")
git(REPO, "add", "-A")
git(REPO, "commit", "-q", "-m", "v1")

# worktree changes vs v1: a.py modified (body only - the unused import on
# line 1 is PRE-EXISTING and outside the touched lines), d.py new+staged,
# e.py new+untracked, c.py deleted
W(REPO, "src/a.py",
  "import os\n\n\n"
  "def keep_fn(x):\n    return x + 1\n\n\n"
  "# TODO tighten this after the migration\n"
  "def chg_fn(x):\n    return x * 3\n")
W(REPO, "src/d.py",
  "def fresh(y):\n    return later(y)  # TODO revisit naming\n")
git(REPO, "add", "src/d.py")
git(REPO, "rm", "-q", "src/c.py")
W(REPO, "src/e.py",
  "def stray(z):\n    return missing(z)  # FIXME bound this\n")

# ---------- 1. diff summary ----------
r = rebar_pr.handle("what changed", REPO)
gate("P1a diff done", r and r["status"] == "done", r)
files = {e["path"]: e for e in (r or {}).get("files", [])}
gate("P1b four files vs HEAD",
     r["totals"]["files"] == 4, sorted(files))
gate("P1c statuses",
     files.get("src/a.py", {}).get("status") == "M"
     and files.get("src/d.py", {}).get("status") == "A"
     and files.get("src/e.py", {}).get("status") == "A"
     and files.get("src/c.py", {}).get("status") == "D",
     {k: v.get("status") for k, v in files.items()})
a = files.get("src/a.py", {}).get("functions") or {}
gate("P2a a.py chg_fn changed",
     a.get("changed") == ["chg_fn"] and not a.get("added")
     and not a.get("removed"), a)
d = files.get("src/d.py", {}).get("functions") or {}
gate("P2b d.py fresh added",
     d.get("added") == ["fresh"] and not d.get("changed"), d)
gate("P2c deleted has no functions",
     (files.get("src/c.py", {}).get("functions") or {}) ==
     {"added": [], "removed": [], "changed": []})
txt = rebar_api.render(r)
gate("P2d renderer", "Changed vs HEAD" in txt and "chg_fn" in txt
     and "deleted" in txt, txt[:200])

# ---------- 2. diff-scoped review: the discipline gates ----------
r = rebar_pr.handle("review my changes", REPO)
gate("P3a review done", r and r["status"] == "done"
     and r["action"] == "review", r)
fs = (r or {}).get("findings", [])
by_file = {}
for f in fs:
    by_file.setdefault(f["file"], []).append(f["code"])
gate("P3b new files reported",
     "F821" in by_file.get("d.py", []) and
     "F821" in by_file.get("e.py", []), by_file)
gate("P3c a.py pre-existing F401 NOT reported (unchanged line)",
     "F401" not in by_file.get("a.py", []), by_file.get("a.py"))
gate("P3d untouched b.py NOT reported",
     "b.py" not in by_file, sorted(by_file))
gate("P3e deleted counted", r.get("deleted_files") == 1, r)

# whole-file review still shows the pre-existing issue (round 1 intact)
r = rebar_code.review([os.path.join(REPO, "src/a.py")], "review a.py")
gate("P3f whole-file review still sees F401",
     r["status"] == "done" and "F401" in [f["code"]
                                          for f in r["findings"]],
     [f["code"] for f in (r or {}).get("findings", [])])

# ---------- 3. clean diff after commit ----------
git(REPO, "add", "-A")
git(REPO, "commit", "-q", "-m", "v2")
r = rebar_pr.handle("review my changes", REPO)
gate("P4 clean after commit",
     r["status"] == "done" and r.get("clean") is True
     and r.get("changed_files") == 0, r)
r = rebar_pr.handle("what changed", REPO)
gate("P4b nothing vs HEAD",
     r["totals"]["files"] == 0 and "clean" in rebar_api.render(r), r)

# committed range: HEAD~1 brings the v2 change back into scope
r = rebar_pr.handle("what changed since HEAD~1", REPO)
files = {e["path"]: e for e in r["files"]}
gate("P5 since HEAD~1",
     r["status"] == "done" and "src/a.py" in files
     and files["src/a.py"]["functions"]["changed"] == ["chg_fn"]
     and "src/c.py" in files
     and files["src/c.py"]["status"] == "D", [r.get("totals"), files])

# ---------- 4. triage ----------
r = rebar_pr.handle("what needs review", REPO)
gate("P6a triage done", r and r["status"] == "done"
     and r["action"] == "triage" and r["scanned"] >= 3, r)
paths = [f["path"] for f in (r or {}).get("files", [])]
gate("P6b untouched b.py flagged (pre-existing risk)",
     "src/b.py" in paths, paths)
brow = [f for f in r["files"] if f["path"] == "src/b.py"]
gate("P6c breakdown present",
     brow and brow[0]["breakdown"]["structure"] >= 1
     and brow[0]["breakdown"]["ruff"] >= 1, brow)
gate("P6d renderer risk", "risk" in rebar_api.render(r).lower()
     and "src/b.py" in rebar_api.render(r))

# ---------- 5. todos ----------
r = rebar_pr.handle("todo list", REPO)
gate("P7a todos done", r and r["status"] == "done"
     and r["action"] == "todos", r)
items = (r or {}).get("items", [])
tags = {(i["file"], i["tag"], i["line"]) for i in items}
gate("P7b planted TODOs found",
     ("src/a.py", "TODO", 8) in tags
     and ("src/d.py", "TODO", 2) in tags
     and ("src/e.py", "FIXME", 2) in tags, sorted(tags))
gate("P7c renderer", "TODO inventory" in rebar_api.render(r))

# ---------- 6. outline ----------
r = rebar_code.outline([os.path.join(REPO, "src/a.py")],
                      "outline a.py")
gate("P8a outline done", r and r["status"] == "done"
     and r["action"] == "outline", r)
fns = {f["name"]: f for f in (r or {}).get("functions", [])}
gate("P8b functions with spans",
     "chg_fn" in fns and fns["chg_fn"]["span"] == 2
     and "keep_fn" in fns, fns)
gate("P8c renderer", "def chg_fn" in rebar_api.render(r))

# ---------- 7. ToolCtl end-to-end ----------
DATA = tempfile.mkdtemp(prefix="lcpr_data_")
ctl = tool_ctl.ToolCtl(user="alice", data=DATA)
r = ctl.handle("read the documents in " + REPO)
gate("P9a archive loaded", r["status"] == "done"
     and r.get("tool") == "docs", r)
r = ctl.handle("what changed")
gate("P9b e2e diff", r.get("tool") == "pr"
     and r.get("action") == "diff", r)
r = ctl.handle("review my changes")
gate("P9c e2e diff review", r.get("tool") == "pr"
     and r.get("action") == "review", r)
r = ctl.handle("what needs review")
gate("P9d e2e triage", r.get("tool") == "pr"
     and r.get("action") == "triage", r)
r = ctl.handle("todo list")
gate("P9e e2e todos", r.get("tool") == "pr"
     and r.get("action") == "todos", r)
r = ctl.handle("outline a.py")
gate("P9f e2e outline", r.get("tool") == "outline", r)

# ---------- 8. no-hijack guards ----------
gate("P10a docs-diff question not hijacked",
     rebar_pr.handle("what changed between the plans", REPO) is None)
gate("P10b reminder not hijacked",
     rebar_pr.handle("remind me to call the dentist", REPO) is None)
gate("P10c shopping not hijacked",
     rebar_pr.handle("add a todo to my shopping list", REPO) is None)
r = ctl.handle("remind me to call the dentist tomorrow")
gate("P10d time-less reminder pends (default time stated)",
     r.get("status") == "pending_confirm"
     and "remind me to call the dentist" in (r.get("note") or "")
     and "09:00" in (r.get("note") or ""), r)
r = ctl.handle("confirm")
gate("P10d2 confirm activates the job",
     r.get("status") == "done", r)
r = ctl.handle("explain the warranty")
gate("P10e non-file explain falls through to docs",
     r.get("tool") != "outline", r)
r = ctl.handle("what is my sister's name")
gate("P10f facts untouched",
     r.get("tool") != "pr", r)

# ---------- 9. honest abstains ----------
PLAIN = tempfile.mkdtemp(prefix="lcpr_plain_")
r = rebar_pr.handle("what changed", PLAIN)
gate("P11 not a repo -> abstain",
     r and r["status"] == "abstain", r)
r = rebar_pr.handle("what changed since deadbeef", REPO)
gate("P13 bad ref -> abstain with reason",
     r and r["status"] == "abstain" and "deadbeef" in
     r.get("detail", ""), r)
r = rebar_pr.handle("what changed in %s" % PLAIN, None)
gate("P12 explicit non-repo path -> abstain",
     r and r["status"] == "abstain" and "not a git repository" in
     r.get("detail", ""), r)

print("PASS %d FAIL %d" % (PASS, FAIL))
print("REBARPR-TEST-DONE" if FAIL == 0 else "REBARPR-TEST-FAILED")
