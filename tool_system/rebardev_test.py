"""rebar_dev round-3 suite: the measured-usage parts (tests, debug,
docstrings) + the security review mode. Fixture git repo, real pytest
gates, attribution gates, scope-discipline gates, e2e, renderers."""
import ast
import os
import subprocess
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebar_api
import rebar_code
import rebar_dev
import rebartools.tool_ctl as tool_ctl

PASS = FAIL = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, str(detail)[:250]))


def git(repo, *args):
    r = subprocess.run(["git", "-C", repo] + list(args),
                        capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return r.stdout


# ---------- fixture ----------
repo = tempfile.mkdtemp(prefix="rebardev_repo_")
git(repo, "init", "-q")
git(repo, "config", "user.email", "t@example.com")
git(repo, "config", "user.name", "T")


def W(name, s):
    with open(os.path.join(repo, name), "w") as fh:
        fh.write(s)


W("calc.py", "def add(a, b):\n    return a + b\n\n\n"
             "def mul(a, b):\n    return a * b\n\n\n"
             "def div(a, b):\n    return a // b\n")
W("ops.py", '"""Arithmetic ops."""\n\n\ndef add(a, b):\n    "Add."\n'
            '    return a + b\n\n\ndef mul(a, b):\n    "Multiply."\n'
            "    return a * b\n\n\ndef div(a, b):\n    \"Divide.\"\n"
            "    return a // b\n")
W("auth.py", "def verify(token: str) -> bool:\n"
              "    \"Check a token.\"\n    return bool(token)\n")
W("shapes.py", "def scale(s: str) -> str:\n    return s * 2\n\n\n"
               "def area(w: float = 1.0, h: float = 2.0) -> float:\n"
               "    return w * h\n\n\n"
               "def head(s: str) -> str:\n    return s[0]\n\n\n"
               "def raw(x):\n    return x\n")
W("insecure.py", "import hashlib\nimport os\n\n\ndef digest(data):\n"
                 "    return hashlib.md5(data).hexdigest()\n\n\n"
                 "def is_admin(user):\n    assert user == \"admin\"\n"
                 "    return True\n")
W("test_calc.py", "from calc import add, mul, div\n\n\ndef test_add():\n"
                  "    assert add(1, 2) == 3\n\n\ndef test_mul():\n"
                  "    assert mul(2, 3) == 6\n\n\ndef test_div():\n"
                  "    assert div(6, 3) == 2\n")
W("test_partial.py", "from shapes import scale\n\n\ndef test_scale():\n"
                     "    assert scale('a') == 'aa'\n")
git(repo, "add", "-A")
git(repo, "commit", "-qm", "v1")
files = [os.path.join(repo, f) for f in os.listdir(repo)
         if f.endswith(".py")]

# ---------- T: test layer ----------
r = rebar_dev.test_handler(files, "write tests for ops.py")
gate("T1 done", r.get("status") == "done", str(r)[:250])
gate("T1 template+map",
     (r.get("template") or "").endswith("test_calc.py")
     and r.get("map") == {"calc": "ops"}, str(r.get("map")))
gate("T1 out name", r.get("out") == "test_ops.py", str(r.get("out")))
g = r.get("gate") or {}
gate("T1 gate runs+passes",
     g.get("parses") and g.get("passed", 0) >= 2
     and g.get("failed", 0) == 0 and (g.get("errors") or 0) == 0,
     str(g)[:250])

r2 = rebar_dev.test_handler(files, "write tests for auth.py")
g2 = r2.get("gate") or {}
gate("T2 smoke-only (no shape-similar template)",
     r2.get("status") == "done" and r2.get("smoke_only") is True
     and r2.get("template") is None
     and g2.get("passed", 0) == 1 and g2.get("failed", 0) == 0
     and (g2.get("errors") or 0) == 0,
     str(r2)[:300])

r3 = rebar_dev.test_handler(files, "write tests for test_calc.py")
gate("T3a target-is-test abstain", r3.get("status") == "abstain",
     str(r3)[:200])
r4 = rebar_dev.test_handler([], "write tests for ops.py")
gate("T3b no archive abstain", r4.get("status") == "abstain",
     str(r4)[:200])
norepo = tempfile.mkdtemp(prefix="rebardev_norepo_")
with open(os.path.join(norepo, "plain.py"), "w") as fh:
    fh.write("def ping(x: int) -> int:\n    return x\n")
r5 = rebar_dev.test_handler([os.path.join(norepo, "plain.py")],
                         "write tests for plain.py")
g5 = r5.get("gate") or {}
gate("T3c no-templates smoke-only",
     r5.get("status") == "done" and r5.get("smoke_only") is True
     and g5.get("passed", 0) == 1,
     str(r5)[:250])

# v2: uncovered detection + smoke synthesis on a partially-tested module
r5b = rebar_dev.test_handler(files, "write tests for shapes.py")
g5b = r5b.get("gate") or {}
gate("T4a template copy + smoke append",
     r5b.get("status") == "done"
     and (r5b.get("template") or "").endswith("test_partial.py")
     and r5b.get("covered") == ["scale"]
     and r5b.get("smoke_added") == ["area", "head"],
     str(r5b)[:300])
gate("T4b untyped function skipped honestly",
     any(s["fn"] == "raw" and "untyped" in s["reason"]
         for s in (r5b.get("smoke_skipped") or [])),
     str(r5b.get("smoke_skipped")))
gate("T4c honest gate (head('') fails, area passes)",
     g5b.get("parses") and g5b.get("passed", 0) == 2
     and g5b.get("failed", 0) == 1 and (g5b.get("errors") or 0) == 0,
     str(g5b)[:250])

# v2: nothing derivable -> honest abstain with the reason
drepo = tempfile.mkdtemp(prefix="rebardev_dark_")
with open(os.path.join(drepo, "dark.py"), "w") as fh:
    fh.write("def raw(x):\n    return x\n")
r5c = rebar_dev.test_handler([os.path.join(drepo, "dark.py")],
                          "write tests for dark.py")
gate("T5 nothing-derivable abstain",
     r5c.get("status") == "abstain"
     and "untyped" in (r5c.get("detail") or ""),
     str(r5c)[:200])

# v2: fully covered module -> identity copy of its own suite, no smoke
r5d = rebar_dev.test_handler(files, "write tests for calc.py")
gate("T6 fully-covered identity copy",
     r5d.get("status") == "done"
     and (r5d.get("template") or "").endswith("test_calc.py")
     and r5d.get("smoke_added") == [],
     str(r5d)[:250])

# ---------- W: whole-token renames (multi-segment pairs) ----------
import skeleton as _sk
_wcode = ("def read_user():\n"
          "    return read_user_me and ReadUser and users\n")
_wnew, _wstats = _sk.rename_source(_wcode, {"read_user": "list_users"})
gate("W1 whole-token renamed",
     "def list_users():" in _wnew and "list_users()" in _wnew, _wnew)
gate("W2 variants untouched (exact-token semantics)",
     "read_user_me" in _wnew and "ReadUser" in _wnew
     and "users" in _wnew, _wnew)

# ---------- M: assemble layer ----------
r8 = rebar_dev.merge_handler(files,
                          "assemble mixed.py from ops.py and auth.py")
g8 = r8.get("gate") or {}
gate("M1 assembled", r8.get("status") == "done" and g8.get("parses")
     and r8.get("blocks") == 4 and r8.get("out") == "mixed.py",
     str(r8)[:300])
_c = r8.get("code") or ""
gate("M2 all four functions present",
     all("def %s(" % fn in _c for fn in
         ("add", "mul", "div", "verify")), _c[:200])
r8b = rebar_dev.merge_handler(
    files, "assemble clash.py from calc.py and ops.py")
gate("M3 collision refused",
     r8b.get("status") == "abstain"
     and "add" in (r8b.get("detail") or ""),
     str(r8b)[:200])

# ---------- D: debug layer ----------
r6 = rebar_dev.debug_handler("run the tests", repo)
gate("D4 green", r6.get("ok") is True and r6.get("passed") == 4,
     str(r6)[:250])

# break div so the exception ORIGINATES inside calc.py: the traceback
# must anchor the calc.py frame and attribute it to the uncommitted diff
with open(os.path.join(repo, "calc.py"), "w") as fh:
    fh.write("def add(a, b):\n    return a + b\n\n\n"
             "def mul(a, b):\n    return a * b\n\n\n"
             "def div(a, b):\n    return a // (b - 3)\n")
r7 = rebar_dev.debug_handler("what broke", repo)
gate("D5 not ok", r7.get("ok") is False and r7.get("failed") == 1,
     str(r7)[:200])
fl = (r7.get("failures") or [{}])[0]
gate("D5 test named", "test_div" in (fl.get("test") or ""),
     str(fl)[:200])
fr = [f for f in (fl.get("frames") or []) if f.get("file") == "calc.py"]
gate("D5 frame anchored",
     len(fr) >= 1 and "return a // (b - 3)" in (fr[0].get("code") or ""),
     str(fr)[:250])
gate("D5 uncommitted attribution",
     bool(fr) and fr[0].get("in_uncommitted_diff") is True,
     str(fr)[:250])
gate("D5 last commit", bool(fr) and "v1" in (fr[0].get("last_commit")
                                             or ""), str(fr)[:250])
# the frame names its function and the functions it calls: where is not why
gate("D6 frame names its function",
     bool(fr) and fr[0].get("in_function") == "div", str(fr)[:250])
_sus = fl.get("suspects") or []
gate("D6 suspects are the callees",
     any(x.get("name") == "div" for x in _sus), str(_sus)[:250])
gate("D6 suspect carries the body",
     any("return a // (b - 3)" in (x.get("snippet") or "") for x in _sus),
     str(_sus)[:250])
with open(os.path.join(repo, "calc.py"), "w") as fh:
    fh.write("def add(a, b):\n    return a + b\n\n\n"
             "def mul(a, b):\n    return a * b\n\n\n"
             "def div(a, b):\n    return a // b\n")

# ---------- S: security review mode ----------
r8 = rebar_code.review(files, "review insecure.py for security")
gate("S1 mode security", r8.get("mode") == "security",
     str(r8.get("mode")))
codes = {f["code"] for f in (r8.get("findings") or [])}
gate("S2 bandit findings", "S324" in codes, str(codes))
gate("S3 no lint in security mode", "F401" not in codes, str(codes))
gate("S3b security mode is pure bandit",
     not ({f["engine"] for f in (r8.get("findings") or [])}
          - {"ruff-security"})
     and all(f["code"].startswith("S")
             for f in (r8.get("findings") or [])),
     str({f["engine"] for f in (r8.get("findings") or [])}))
r9 = rebar_code.review(files, "review insecure.py")
codes2 = {f["code"] for f in (r9.get("findings") or [])}
gate("S4 lint mode has F401", "F401" in codes2, str(codes2))
gate("S5 lint mode has no S-codes",
     not ({"S324", "S101"} & codes2), str(codes2))

# ---------- DOC: docstring inventory ----------
r10 = rebar_dev.doc_inventory(files, "docstring coverage")
expected_missing, total_pub = 0, 0
for f in files:
    if os.path.basename(f).startswith("test_"):
        continue
    with open(f) as fh:
        tree = ast.parse(fh.read())
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)) \
                and not node.name.startswith("_"):
            total_pub += 1
            if ast.get_docstring(node) is None:
                expected_missing += 1
gate("DOC1 coverage math",
     r10.get("missing") == expected_missing
     and r10.get("total_public") == total_pub
     and r10.get("coverage_pct")
     == round(100.0 * (total_pub - expected_missing) / total_pub, 1),
     "%s vs %s/%s" % (r10.get("missing"), expected_missing, total_pub))
gate("DOC1b tests excluded",
     r10.get("test_files_excluded") == 2
     and all(not (f.get("path") or "").split("/")[-1]
             .startswith("test_") for f in (r10.get("files") or [])),
     str(r10.get("test_files_excluded")))
top = (r10.get("files") or [{}])[0]
gate("DOC2 ranked first",
     (top.get("path") or "").endswith("shapes.py")
     and top.get("missing") == 4
     and "area" in (top.get("items") or []), str(top)[:200])

# ---------- E: end to end through ToolCtl ----------
data = tempfile.mkdtemp(prefix="rebardev_data_")
ctl = tool_ctl.ToolCtl(user="alice", data=data)
rr = ctl.handle("read the documents in %s" % repo)
gate("E1 archive loaded", rr.get("status") == "done", str(rr)[:200])
rr = ctl.handle("what broke")
gate("E2 debug e2e", rr.get("tool") == "debug" and rr.get("ok") is True,
     str(rr)[:250])
rr = ctl.handle("write tests for ops.py")
gate("E3 tests e2e",
     rr.get("tool") == "tests"
     and (rr.get("gate") or {}).get("passed", 0) >= 2, str(rr)[:250])
rr = ctl.handle("docstring coverage")
gate("E4 docstrings e2e", rr.get("tool") == "docstrings", str(rr)[:200])
rr = ctl.handle("review insecure.py for security")
gate("E5 security e2e",
     rr.get("tool") == "review" and rr.get("mode") == "security",
     str(rr)[:200])
rr = ctl.handle("assemble mixed.py from ops.py and auth.py")
gate("E6 assemble e2e",
     rr.get("tool") == "assemble" and rr.get("status") == "done",
     str(rr)[:250])
rr = ctl.handle("write tests for auth.py")
gate("E7 smoke-only e2e",
     rr.get("tool") == "tests" and rr.get("smoke_only") is True
     and (rr.get("gate") or {}).get("passed", 0) == 1, str(rr)[:250])

# ---------- V: renderers ----------
e2 = ctl.handle("what broke")
gate("V1 renderer green", "all green" in rebar_api.render(e2),
     rebar_api.render(e2)[:150])
e3 = ctl.handle("write tests for ops.py")
t3 = rebar_api.render(e3)
gate("V2 renderer tests",
     "test style" in t3 and "test_calc.py" in t3, t3[:200])
e4 = ctl.handle("docstring coverage")
gate("V3 renderer docs",
     "Docstring coverage" in rebar_api.render(e4),
     rebar_api.render(e4)[:150])
e5 = ctl.handle("review insecure.py for security")
gate("V4 renderer security",
     "Security review" in rebar_api.render(e5),
     rebar_api.render(e5)[:150])
e6 = ctl.handle("assemble mixed.py from ops.py and auth.py")
gate("V5 renderer assemble",
     "Assembled" in rebar_api.render(e6) and "mixed.py" in
     rebar_api.render(e6), rebar_api.render(e6)[:200])
e7 = ctl.handle("write tests for auth.py")
gate("V6 renderer smoke-only",
     "SIGNATURES" in rebar_api.render(e7), rebar_api.render(e7)[:200])

# ---------- NH: no hijacks ----------
gate("NH1 shopping-list test phrase",
     rebar_dev.handle("add a test to my shopping list", files, repo) is None,
     "")
gate("NH2 what broke no repo",
     rebar_dev.handle("what broke at work", None, None) is None, "")
gate("NH3 why no repo",
     rebar_dev.handle("why does my code fail", None, None) is None, "")
gate("NH4 shopping tool intact",
     ctl.handle("add milk to my shopping list").get("tool") != "tests",
     "")
gate("NH5 reminders intact",
     ctl.handle("remind me to call the dentist").get("tool") != "debug",
     "")
gate("NH6 merge without from-clause",
     rebar_dev.handle("merge the duplicate contacts", files, repo) is None,
     "")

print("rebardev: %d pass, %d fail" % (PASS, FAIL))
print("REBARDEV-DONE")
