"""Plan suite: the reasoning layer - a plan block is pseudocode whose
lines are component declarations. Gates: header renames merge into
every rename-aware line, steps resolve deterministically or are honest
UNRESOLVED, cross-step conflicts keep the first writer, plain sentences
with 'plan' are not hijacked, caps and nesting refused."""
import os
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebar_api
import rebar_plan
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


# ---------- fixture repo ----------
root = tempfile.mkdtemp(prefix="plan_root_")


def w(rel, content):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(content)
    return p


# template tree for the scaffold step (users/items routers)
w("repo/tpl_app/__init__.py", "")
w("repo/tpl_app/main.py",
  "from .routers import items, users\n\n"
  "def app():\n"
  "    return items.router, users.router\n")
w("repo/tpl_app/routers/__init__.py", "")
w("repo/tpl_app/routers/items.py",
  "def read_items():\n    return [{'name': 'Foo'}]\n")
w("repo/tpl_app/routers/users.py",
  "def read_users():\n    return [{'username': 'Rick'}]\n")
# assemble sources (non-colliding)
w("repo/util_a.py",
  "\"\"\"Doc A.\"\"\"\nimport os\n\n\ndef helper(seed):\n    return os.getpid() + seed\n")
w("repo/util_b.py",
  "\"\"\"Doc B.\"\"\"\n\n\ndef second(seed):\n    return seed * 2\n")
# test-organ fixture
w("repo/shapes.py",
  "def area(w, h=2):\n    return w * h\n\n\ndef head(s):\n    return s[0]\n")
w("repo/test_partial.py",
  "from shapes import area\n\n\ndef test_area():\n    assert area(2) == 4\n")
# hunt fixture: bare open in the target, with-dominant corpus
w("repo/target_bugs.py",
  "def save(path, text):\n"
  "    handle = open(path, 'w')\n"
  "    handle.write(text)\n")
for i in range(16):
    w("repo/corpus/corpus_%02d.py" % i,
      "def save_%d(path, data):\n"
      "    with open(path, 'w') as handle:\n"
      "        handle.write(data)\n" % i)

ctl = tool_ctl.ToolCtl(user="planner",
                       data=tempfile.mkdtemp(prefix="plan_data_"))
r0 = ctl.handle("read the whole repo at %s" % os.path.join(root, "repo"))
gate("PL0 archive loaded", r0.get("status") == "done"
     and r0.get("files", 0) >= 20, r0.get("detail"))

# ---------- P1: a full plan compiles, one honest UNRESOLVED ----------
PLAN1 = """plan my_app renaming user to review and users to reviews everywhere
  # components: the app tree, a renamed router, merged helpers
  scaffold api from tpl_app
  generate tag_router from tpl_app/routers/items.py renaming items to tags
  assemble helpers.py from util_a.py and util_b.py
  write tests for shapes.py
  hunt bugs in target_bugs.py against %s
  generate ghost from no_such_template.py
end""" % os.path.join(root, "repo", "corpus")
r1 = ctl.handle(PLAN1)
gate("P1 plan compiles", r1.get("tool") == "plan"
     and r1.get("status") == "done", str(r1)[:200])
sc = r1.get("score") or {}
gate("P2 score 5/6 with fraction", sc.get("steps") == 6
     and sc.get("resolved") == 5 and sc.get("fraction") == 0.833, sc)
files = r1.get("files") or {}
gate("P3 header renames merged into scaffold",
     "api/routers/reviews.py" in files
     and "read_reviews" in files.get("api/routers/reviews.py", "")
     and "read_users" not in files.get("api/routers/reviews.py", ""),
     [k for k in files][:8])
gate("P4 scaffold main renamed coherently",
     "items, reviews" in files.get("api/main.py", ""), files.get("api/main.py"))
gate("P5 generate step produced the renamed router",
     any(k.startswith("tag_router") for k in files)
     and any("read_tags" in v for k, v in files.items()
             if k.startswith("tag_router")),
     [k for k in files if "tag" in k])
gate("P6 assemble step produced helpers.py",
     "helpers.py" in files and "def helper" in files.get("helpers.py", "")
     and "def second" in files.get("helpers.py", ""),
     files.get("helpers.py", "")[:120])
steps = {s.get("line"): s for s in r1.get("steps") or []}
tstep = [s for s in r1.get("steps") or []
         if s.get("line", "").startswith("write tests")]
gate("P7 tests step resolved with gate info",
     len(tstep) == 1 and tstep[0].get("status") == "done"
     and "gate" in (tstep[0].get("info") or {}),
     tstep[0] if tstep else None)
hstep = [s for s in r1.get("steps") or []
         if s.get("line", "").startswith("hunt bugs")]
gate("P8 hunt step resolved with flags",
     len(hstep) == 1 and hstep[0].get("status") == "done"
     and (hstep[0].get("info") or {}).get("flags", 0) >= 1,
     hstep[0] if hstep else None)
gstep = [s for s in r1.get("steps") or []
         if s.get("line", "").startswith("generate ghost")]
gate("P9 ghost step honestly UNRESOLVED",
     len(gstep) == 1 and gstep[0].get("status") == "unresolved"
     and "no_such_template" in (gstep[0].get("detail") or ""),
     gstep[0] if gstep else None)
gate("P10 unresolved list matches", r1.get("unresolved") == [
    "generate ghost from no_such_template.py"], r1.get("unresolved"))
gate("P11 header renames reported",
     r1.get("renames") == {"user": "review", "users": "reviews"}
     and r1.get("everywhere") is True, r1.get("renames"))

# ---------- P12: cross-step conflict keeps the first writer ----------
PLAN2 = """plan twice renaming user to review and users to reviews everywhere
  scaffold api from tpl_app
  scaffold api from tpl_app renaming items to thing
end"""
r2 = ctl.handle(PLAN2)
conf = r2.get("conflicts") or []
gate("P12 conflicts recorded, first writer kept",
     r2.get("status") == "done" and len(conf) >= 1
     and "api/routers/items.py" in (r2.get("files") or {}),
     conf[:3])
gate("P13 first writer's code kept",
     "read_items" in (r2.get("files") or {}).get("api/routers/items.py", ""),
     (r2.get("files") or {}).get("api/routers/items.py", "")[:120])

# ---------- refusals and edges ----------
r3 = ctl.handle("plan empty_app\nend")
gate("P14 empty plan abstains",
     r3.get("status") == "abstain" and "empty plan" in r3.get("detail", ""),
     r3)
r4 = ctl.handle("plan no_end_app renaming a to b\n  scaffold api from tpl_app")
gate("P15 plan without end abstains",
     r4.get("status") == "abstain" and "no 'end'" in r4.get("detail", ""),
     r4)
r5 = ctl.handle("plan outer_app\n  scaffold api from tpl_app\n"
                "  plan inner_app renaming a to b\n  generate x from y.py\nend")
gate("P16 nested plan line refused as UNRESOLVED",
     r5.get("status") == "done"
     and len([s for s in r5.get("steps") or []
              if "nest" in (s.get("detail") or "")]) == 1
     and [s.get("line") for s in r5.get("steps") or []
           if "nest" in (s.get("detail") or "")] == ["plan inner_app renaming a to b"],
     r5.get("steps"))
big = "\n".join("  generate g%d from util_a.py renaming seed to s%d" % (i, i)
                for i in range(26))
r6 = ctl.handle("plan big_app\n%s\nend" % big)
gate("P17 26-line plan refuses the cap",
     r6.get("status") == "abstain" and "exceeds" in r6.get("detail", ""),
     r6.get("detail"))
r7 = ctl.handle("PLAN up_app renaming USER to REVIEW and USERS to REVIEWS\n"
                "  SCAFFOLD api from tpl_app\nEND")
gate("P18 case-insensitive plan/end",
     r7.get("status") == "done" and r7.get("name") == "up_app"
     and "api/routers/reviews.py" in (r7.get("files") or {}),
     str(r7)[:200])
r8 = ctl.handle("plan my trip around Europe and tell me what you think")
gate("P19 plain sentence not hijacked",
     (r8.get("tool") or "") != "plan", str(r8)[:150])

# ---------- renderer ----------
txt = rebar_api.render(r1)
gate("P20 renderer shows steps and score",
     "Plan 'my_app' compiled" in txt and "UNRESOLVED" in txt
     and "5/6" in txt and "CONFLICT" not in txt, txt[:300])

# ---------- chaining: an earlier step's output is a later step's template ----------
CHAIN = ("plan chain_demo renaming helper to assist\n"
         "  generate assist_source.py from util_a.py\n"
         "  assemble combined.py from util_b.py and assist_source.py\n"
         "end")
rc = ctl.handle(CHAIN)
fc = rc.get("files") or {}
combined = fc.get("combined.py") or ""
gate("CH1 two-step chain compiles fully",
     rc.get("status") == "done" and rc.get("score", {}).get("fraction") == 1.0
     and "combined.py" in fc, str(rc.get("score")) + str(rc.get("unresolved")))
gate("CH2 chain consumed recorded",
     rc.get("chained", 0) >= 1
     and any(s.get("chained") for s in (rc.get("steps") or [])),
     str(rc.get("chained")))
gate("CH3 merged artifact coherent",
     "assist" in combined and "second" in combined, combined[:200])
sc_dir = rc.get("scratch") or ""
gate("CH4 scratch store on disk",
     sc_dir and os.path.isfile(os.path.join(sc_dir, "assist_source.py")),
     sc_dir)
gate("CH5 fit absent without issue lines", rc.get("fit") is None, str(rc.get("fit")))
r9 = ctl.handle("generate zzz.py from assist_source.py")
gate("CH6 injection is transient (archive untouched after the plan)",
     r9.get("status") == "abstain", str(r9)[:150])

# ---------- fit: the issue text as verification evidence ----------
rf = ctl.handle("plan fit_demo\n"
                "  issue: rate-limit all endpoints to 10 requests per "
                "minute per IP\n"
                "  generate limiter.py from util_a.py\n"
                "end")
fit = rf.get("fit") or {}
gate("F1 fit evidence computed",
     rf.get("status") == "done" and bool(fit), str(rf)[:200])
gate("F2 missing concepts reported",
     fit.get("flagged") is True and fit.get("coverage", 1.0) < 0.6
     and all(w in (fit.get("missing") or [])
             for w in ("rate", "limit", "minute", "ip")),
     str(fit.get("missing")))
gate("F3 keywords not in steps/score",
     rf.get("score", {}).get("steps") == 1, str(rf.get("score")))
rok = ctl.handle("plan fit_ok renaming helper to assist\n"
                 "  issue: use os and getpid with assist and seed\n"
                 "  generate helper2.py from util_a.py\n"
                 "end")
fit2 = rok.get("fit") or {}
gate("F4 full coverage unflagged",
     fit2.get("coverage") == 1.0 and fit2.get("flagged") is False,
     str(fit2))
txt2 = rebar_api.render(rf)
gate("F5 renderer shows fit warning",
     "Fit vs issue" in txt2 and "MISSING" in txt2
     and "FLAGGED" in txt2, txt2[:400])
txt3 = rebar_api.render(rc)
gate("F6 renderer shows chaining",
     "CHAINED" in txt3 and "removed from the archive" in txt3, txt3[:400])

print("PLAN-TEST-DONE %d pass, %d fail" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
