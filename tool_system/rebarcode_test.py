"""rebar-code round 1 suite: shape, review layer, L5, CEGIS, LOO A/B.

Run (single call, self-contained - clones fastapi itself):
  REBAR_VERIFY_PYTHON=/tmp/rebarboot/bin/python <venv> rebarcode_test.py

REBAR_VERIFY_PYTHON must have: fastapi, uvicorn, pyflakes, pytest (the
boot venv built in the same call). ruff must be on PATH for the ruff gates.
Without it the suite uses the first interpreter that can import fastapi, and
says which one, so a missing fixture dependency is never reported as a broken
scaffold.
"""
import atexit
import os
import shutil
import subprocess
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _boot_python():
    """The interpreter the import smoke runs under, or None.

    The fixture tree is a FastAPI application, so the interpreter that imports
    it needs fastapi installed. The suite used to fall back to whichever
    interpreter ran it, which made four gates report a broken scaffold when the
    truth was that the service venv has no FastAPI (measured 08/12/26: system
    python3 has fastapi 0.141.1, the rebar venv has none). The documented
    variable wins and is never silently replaced; without it the first
    candidate that can import the fixture is used, and when none can the block
    says so instead of failing.
    """
    def can_import(cand):
        try:
            p = subprocess.run([cand, "-c", "import fastapi"], timeout=60,
                               stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            return False
        return p.returncode == 0

    explicit = os.environ.get("REBAR_VERIFY_PYTHON")
    if explicit:
        return explicit if can_import(explicit) else None
    for cand in (sys.executable, "python3"):
        if cand and can_import(cand):
            return cand
    return None

BOOT = _boot_python()

PASS = FAIL = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, str(detail)[:220]))


def w(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


_TEMP = []


def _temp(prefix):
    """A scratch directory removed when the suite ends.

    The fastapi clone alone is 59 MB and the suite made five scratch trees per
    invocation without removing one: fifty leftover lc_fa_* directories, about
    3 GB, had filled /tmp by round 92, and the next run's clone died with
    "Disk quota exceeded" in a way that read as a broken scaffold. A suite that
    fills the machine it measures on turns every later failure into a reviewable
    mystery.
    """
    d = tempfile.mkdtemp(prefix=prefix)
    _TEMP.append(d)
    return d


atexit.register(lambda: [shutil.rmtree(d, ignore_errors=True) for d in _TEMP])


# ---------- fixtures ----------
FA = _temp("lc_fa_")
r = subprocess.run(["git", "clone", "--depth", "1", "--quiet",
                    "https://github.com/fastapi/fastapi.git", FA],
                   capture_output=True, timeout=180)
if r.returncode != 0:
    print("CLONE FAILED", r.stderr.decode()[:200])
    sys.exit(1)
DOCS = os.path.join(FA, "docs_src")
DATA = _temp("lc_data_")

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_code  # noqa: E402
import rebar_api  # noqa: E402

# ---------- 1. shape fingerprint ----------
t1 = _temp("lc_shape_")
w(os.path.join(t1, "a.py"),
  "def total(items):\n    acc = 0\n    for it in items:\n"
  "        acc += it.price\n    return acc\n")
w(os.path.join(t1, "b.py"),
  "def sum_prices(orders):\n    out = 0\n    for o in orders:\n"
  "        out += o.cost\n    return out\n")
w(os.path.join(t1, "c.py"),
  "def total(items):\n    return sorted(items)\n")
fp_a = rebar_code.shape_fp(open(os.path.join(t1, "a.py")).read(), ".py")
fp_b = rebar_code.shape_fp(open(os.path.join(t1, "b.py")).read(), ".py")
fp_c = rebar_code.shape_fp(open(os.path.join(t1, "c.py")).read(), ".py")
gate("S1 rename-only twins share shape", fp_a == fp_b and fp_a)
gate("S2 different structure differs", fp_a != fp_c)
gate("S3 shape fp stable across calls", rebar_code.shape_fp(
    open(os.path.join(t1, "a.py")).read(), ".py") == fp_a)
js1 = "function greet(name) { return 'hi ' + name; }\n"
js2 = "function shout(word) { return \"HO \" + word; }\n"
gate("S4 js rename-only twins share shape",
     rebar_code.shape_fp(js1, ".js") == rebar_code.shape_fp(js2, ".js"))
gate("S5 js different structure differs",
     rebar_code.shape_fp(js1, ".js") != rebar_code.shape_fp(
         "function f(a, b) { return a + b; }\n", ".js"))
gate("S6 unparseable yields None",
     rebar_code.shape_fp("def broken(:", ".py") is None)

# ---------- 2. the review layer, end to end ----------
REV = _temp("lc_rev_")
BAD = """import os
import sys


def process(items=[]):
    return sorted(items)


def procezz(stuff=[]):
    return sorted(stuff)


def long_one(x):
    a = 1
    b = 2
    c = 3
    d = 4
    e = 5
    f = 6
    g = 7
    h = 8
    i = 9
    j = 10
    k = 11
    l = 12
    m = 13
    n = 14
    o = 15
    p = 16
    q = 17
    s = 18
    t = 19
    u = 20
    v = 21
    w2 = 22
    x2 = 23
    y = 24
    z = 25
    aa = a + b + c + d + e + f + g + h + i + j
    bb = k + l + m + n + o + p + q + s + t + u
    cc = v + w2 + x2 + y + z + aa + bb
    dd = [n for n in range(cc)]
    ee = {n: n for n in dd}
    ff = sorted(set(ee.values()))
    gg = sum(ff)
    hh = gg * 2
    ii = hh - gg
    jj = ii // 2
    kk = jj + x
    return kk


def ok_helper(a, b):
    return a + undefined_thing
"""
GOOD = '''"""A clean module."""


def add(a, b):
    return a + b


def scale(items, k):
    return [add(i, k) for i in items]
'''
w(os.path.join(REV, "bad_code.py"), BAD)
w(os.path.join(REV, "good_code.py"), GOOD)
w(os.path.join(REV, "broken.js"), "function f(a) { return a +\n")
w(os.path.join(REV, "clean.js"),
  "function add(a, b) {\n  return a + b;\n}\n")

ctl = tool_ctl.ToolCtl(user="alice", data=DATA)
r = ctl.handle("read the documents in " + REV)
gate("R0 archive loaded for review tests",
     r.get("status") == "done" and r.get("tool") == "docs", r)

r = ctl.handle("review bad_code.py")
fs = r.get("findings") if r.get("tool") == "review" else None
codes = [f.get("code") for f in (fs or [])]
engines = set(f.get("engine") for f in (fs or []))
gate("R1 review returns done", r.get("status") == "done"
     and r.get("tool") == "review", r)
gate("R2 ruff findings present with lines",
     any(f["engine"] == "ruff" and f["line"] for f in (fs or [])),
     fs)
gate("R3 undefined name caught (F821)", "F821" in codes, codes)
gate("R4 unused import caught (F401)", "F401" in codes, codes)
gate("R5 structural: duplicate shape", "duplicate-shape" in codes, codes)
gate("R6 structural: mutable default", "mutable-default" in codes, codes)
gate("R8 counts and totals coherent",
     r.get("total_findings", 0) >= len(fs or [])
     and isinstance(r.get("counts"), dict), r.get("counts"))

r = ctl.handle("review good_code.py")
gate("R9 clean file reviews clean",
     r.get("tool") == "review" and r.get("clean") is True
     and not r.get("findings"), r)

r = ctl.handle("review broken.js")
gate("R10 js parse failure flagged",
     r.get("tool") == "review" and any(
         f["engine"] == "node" and f["code"] == "parse"
         for f in r.get("findings", [])), r)
r = ctl.handle("review clean.js")
gate("R11 clean js parses clean",
     r.get("tool") == "review" and r.get("clean") is True, r)

r = ctl.handle("review missing_thing.py")
gate("R12 unresolvable file-shaped target abstains honestly",
     r.get("status") == "abstain" and r.get("reason") == "no_tool", r)
r = ctl.handle("review the dentist appointment")
gate("R13 non-file phrase falls through",
     r.get("tool") != "review", r)
r = ctl.handle("review the app")
gate("R14 whole-tree review runs",
     r.get("tool") == "review" and r.get("ext") == "tree"
     and r.get("total_findings", 0) >= 0
     and isinstance(r.get("counts"), dict), r)

# long-function threshold: a generated 70-line body must be flagged
LONG = _temp("lc_long_")
body = "\n".join("    v%d = v%d + %d" % (i, i - 1, i)
                 for i in range(1, 66))
w(os.path.join(LONG, "verylong.py"),
  "def very_long(x):\n    v0 = x\n%s\n    return v64\n" % body)
ctl3 = tool_ctl.ToolCtl(user="carol", data=DATA)
ctl3.handle("read the documents in " + LONG)
r = ctl3.handle("review verylong.py")
codes = [f.get("code") for f in (r.get("findings") or [])]
gate("R7 structural: long function", "long-function" in codes,
     codes)

rend = rebar_api.render(ctl.handle("review bad_code.py"))
gate("R15 renderer lists findings with lines",
     "findings" in rend and "line" in rend and "ruff" in rend, rend[:120])
rend = rebar_api.render(ctl.handle("review good_code.py"))
gate("R16 renderer clean message", "clean" in rend.lower(), rend[:120])

# ---------- 3. L5: run the tree's own tests ----------
ok_tree = {"app/x.py": "def add(a, b):\n    return a + b\n",
           "tests/test_x.py": "from app.x import add\n\n"
            "def test_add():\n    assert add(1, 2) == 3\n"}
bad_tree = {"app/x.py": "def add(a, b):\n    return a - b\n",
            "tests/test_x.py": "from app.x import add\n\n"
             "def test_add():\n    assert add(1, 2) == 3\n"}
notree = {"app/x.py": "x = 1\n"}
t5 = rebar_code.verify_tests(ok_tree)
gate("L1 passing suite -> ok", isinstance(t5, dict) and t5.get("ok") is True,
     t5)
t5 = rebar_code.verify_tests(bad_tree)
gate("L2 failing suite -> failed + excerpt",
     isinstance(t5, dict) and t5.get("ok") is False and t5.get("excerpt"),
     t5)
gate("L3 tree without tests -> na", rebar_code.verify_tests(notree) == "na")

# ---------- 4. CEGIS on the measured failure case ----------
# The fixture tree imports FastAPI, so the interpreter that runs the import
# smoke must have it; otherwise these gates report a broken scaffold for a
# missing package. BOOT is that interpreter, and when none can import the
# fixture the block says so rather than calling the code wrong.
if BOOT is None:
    print("SKIP C0-C5 cegis block: no interpreter here imports fastapi "
          "(set REBAR_VERIFY_PYTHON to one that does)")
else:
    print("cegis fixture interpreter: %s" % BOOT)
    os.environ["REBAR_VERIFY_PYTHON"] = BOOT
    ctl2 = tool_ctl.ToolCtl(user="bob", data=DATA)
    r = ctl2.handle("read the documents in " + DOCS)
    gate("C0 fastapi archive loaded",
         r.get("status") == "done" and r.get("tool") == "docs", r)

    r = ctl2.handle("scaffold myapp from docs_src/bigger_applications "
                    "renaming dependencies to dep2 everywhere")
    ceg = r.get("cegis")
    gate("C1 cegis fired on the gate-named segment",
         bool(ceg) and any("dependencies" in d["segment"]
                          for d in ceg.get("dropped", [])),
         ceg)
    gate("C2 cegis terminated with a clean import smoke",
         ceg and ceg.get("terminated_clean") is True
         and r.get("gate", {}).get("import_smoke") is True,
         {"cegis": ceg, "smoke": r.get("gate", {}).get("import_smoke")})
    gate("C3 ledger is honest (recorded drop, passes)",
         bool(ceg) and ceg.get("passes", 0) >= 1
         and ceg["dropped"][0]["gate_named"] == "dep2", ceg)

    r = ctl2.handle("scaffold myapp2 from docs_src/bigger_applications")
    gate("C4 clean scaffold carries no cegis key",
         r.get("status") == "done" and "cegis" not in r,
         {k: r.get(k) for k in ("status", "cegis")})
    rend = rebar_api.render(ctl2.handle(
        "scaffold myapp3 from docs_src/bigger_applications "
        "renaming dependencies to dep2 everywhere"))
    gate("C5 renderer shows the cegis ledger",
         "CEGIS" in rend and "dependencies" in rend, rend[-200:])

# ---------- 5. LOO template-ranking A/B (pre-registered) ----------
import collections  # noqa: E402

allf = []
for root, _dirs, files in os.walk(DOCS):
    for f in files:
        if f.endswith(".py"):
            allf.append(os.path.join(root, f).replace("\\", "/"))
by_base = collections.defaultdict(list)
for f in allf:
    by_base[os.path.basename(f)].append(f)
amb = {b: v for b, v in by_base.items() if len(v) > 1}
recA, recB, n = 0.0, 0.0, 0
for base, group in sorted(amb.items()):
    stem = base.rsplit(".", 1)[0]
    for tgt in group:
        pool = [f for f in group if f != tgt]
        if not pool:
            continue
        a_pick = sorted(pool)[0]
        b_pick = rebar_code.rank_templates(pool, base)[0]
        tgt_lines = [l.strip() for l in
                     open(tgt, encoding="utf-8").read().splitlines()
                     if l.strip()]
        if not tgt_lines:
            continue
        def recall(pick, tgt_lines=tgt_lines):
            out = set(l.strip() for l in
                      open(pick, encoding="utf-8").read().splitlines())
            return sum(1 for l in tgt_lines if l in out) / len(tgt_lines)
        recA += recall(a_pick)
        recB += recall(b_pick)
        n += 1
if n:
    print("LOO A/B: n=%d  first-sorted mean recall %.3f  "
          "rank_templates mean recall %.3f" % (n, recA / n, recB / n))
gate("T1 ranking measured on both arms", n >= 8, n)

print("REBARCODE-DONE %d pass, %d fail" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
