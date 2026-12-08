# issues_test.py - can the machine solve issues/tasks? A battery of real
# issue classes against the real fastapi archive, each translated (by the
# model, standing in for the small reasoner) into a plan, compiled by the
# deterministic machinery, and scored at TWO levels:
#   - mechanically: did the plan compile (score, files, markers, reasons)
#   - at issue level: does the artifact actually satisfy the issue text
# The battery deliberately includes issues that MUST fail; honest refusal
# and resolving-but-not-solving are scored, not punished.

import os
import sys
import ast
import shutil
import subprocess

ROOT = "/tmp/rebar_suites/issues"
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(ROOT, exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_LEARN"] = "0"
os.environ["REBAR_SCHEDULE"] = "0"
os.environ["REBAR_VERIFY_PYTHON"] = "/tmp/rebarboot/bin/python"

if not os.path.exists(os.environ["REBAR_VERIFY_PYTHON"]):
    # A suite that cannot start its verify interpreter has not failed, it could
    # not run: sweep.py reports this as SKIP, because an environment that is
    # absent is not evidence about the engine either way.
    print("SKIP %s: no verify interpreter at %s (set REBAR_VERIFY_PYTHON)"
          % (os.path.basename(__file__), os.environ["REBAR_VERIFY_PYTHON"]))
    sys.exit(0)
from rebartools.tool_ctl import ToolCtl  # noqa: E402

ctl = ToolCtl(user="u-issues", data=ROOT + "/data")
FASTAPI = "/tmp/fastapi"
BOOT = "/tmp/rebarboot/bin/python"

passed = failed = 0


def gate(name, cond, detail=None):
    global passed, failed
    if cond:
        passed += 1
    else:
        failed += 1
        print("FAIL %s: %s" % (name, detail))


def w(p, s):
    with open(p, "w") as fh:
        fh.write(s)


def parses(code):
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


# ---- B1: the real fastapi repo as the archive ----
r0 = ctl.handle("read the whole repo at %s" % FASTAPI)
gate("B1 archive loaded", r0.get("status") == "done"
     and r0.get("files", 0) >= 3000, str(r0)[:160])

# ---- I0: raw issue text does not solve by itself ----
# A plain issue sentence is not a plan; the translation step (the model's
# reasoning) is structurally required.
ri0 = ctl.handle("Add a DELETE endpoint for items to the items router.")
gate("I0 raw issue needs translation",
     (ri0.get("tool") or "") != "plan", str(ri0.get("tool")))

# ---- I1 (clone): add a reviews router shaped like users ----
P1 = ("plan reviews_router\n"
      "  generate reviews.py from bigger_applications/app/routers/users.py"
      " renaming user to review and users to reviews and username to"
      " reviewer everywhere\n"
      "end")
r1 = ctl.handle(P1)
f1 = r1.get("files") or {}
rev = f1.get("reviews.py") or ""
gate("I1a plan compiled fully",
     r1.get("status") == "done"
     and r1.get("score", {}).get("fraction") == 1.0,
     str(r1.get("score")))
gate("I1b clone produced", "reviews.py" in f1, ",".join(f1.keys()))
gate("I1c renames coherent", "read_reviews" in rev
     and "read_users" not in rev, rev[:150])
gate("I1d clone parses", parses(rev), "syntax")

# ---- I2 (app): a working app with items + reviews routers ----
P2 = ("plan reviews_app renaming user to review and users to reviews"
      " everywhere\n"
      "  scaffold reviews_app from docs_src/bigger_applications\n"
      "end")
r2 = ctl.handle(P2)
f2 = r2.get("files") or {}
main2 = f2.get("reviews_app/app/main.py") or ""
gate("I2a app tree produced",
     "reviews_app/app/main.py" in f2
     and "reviews_app/app/routers/reviews.py" in f2,
     ",".join(sorted(f2.keys()))[:300])
gate("I2b main coherent", "reviews" in main2 and "users" not in main2,
     main2[:150])
gate("I2c all app files parse",
     all(parses(c) for c in f2.values()), "syntax")
td = ROOT + "/app2"
for rel, code in f2.items():
    p = os.path.join(td, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    w(p, code)
sm = subprocess.run(
    [BOOT, "-c", "import sys; sys.path.insert(0, %r);"
     " import reviews_app.app.main" % td],
    capture_output=True, text=True)
gate("I2d app imports under real fastapi", sm.returncode == 0,
     (sm.stderr or "")[-220:])

# ---- I3a (insert, direct): add DELETE to the items router ----
# Naive translation: merge the items router with the archive's delete
# example. The merge layer refuses on cross-source name collisions -
# an honest refusal with a reason, not a hybrid.
P3a = ("plan items_delete_direct\n"
       "  assemble items_v2.py from"
       " bigger_applications/app/routers/items.py and"
       " sql_databases/tutorial001.py renaming hero to item and heroes"
       " to items everywhere\n"
       "end")
r3a = ctl.handle(P3a)
det3a = " ".join((s.get("detail") or "") for s in (r3a.get("steps") or []))
gate("I3a direct merge refused honestly",
     r3a.get("status") == "done" and (r3a.get("unresolved") or [])
     and "duplicate top-level names" in det3a, det3a[:250])

# ---- I3b (insert, smart renames): dodge the collisions ----
# Whole-token renames dodge every collision, so the merge resolves - but
# the delete endpoint attaches to the merged file's app object, not the
# router: resolving is not solving. The issue stays unsolved.
P3b = ("plan items_delete_smart\n"
       "  assemble items_v2.py from"
       " bigger_applications/app/routers/items.py and"
       " sql_databases/tutorial001.py renaming hero to item and heroes"
       " to items and read_hero to fetch_item and read_heroes to"
       " fetch_items everywhere\n"
       "end")
r3b = ctl.handle(P3b)
f3b = r3b.get("files") or {}
v2 = f3b.get("items_v2.py") or ""
gate("I3b merge resolves with smart renames",
     r3b.get("score", {}).get("fraction") == 1.0
     and "items_v2.py" in f3b, str(r3b.get("score")))
gate("I3b delete present but app-bound",
     "@app.delete" in v2 and "delete_item" in v2
     and "@router.delete" not in v2, "attachment check")
gate("I3b hybrid shape visible",
     "router = APIRouter(" in v2 and "FastAPI()" in v2, "both idioms")
gate("I3b output parses", parses(v2), "syntax")

# ---- I3c (insertion, chained two-step): the multi-step recovery ----
# Artifact chaining now exists: step 1 pre-renames the collision away,
# step 2 merges the CHAINED artifact. The mechanics close; the attach-
# ment boundary (app-bound delete, hybrid idioms) should still stand.
P3c = ("plan items_delete_chained renaming hero to item and heroes to "
       "items and read_hero to fetch_item and read_heroes to fetch_items"
       " everywhere\n"
       "  generate delete_source.py from sql_databases/tutorial001.py\n"
       "  assemble items_v2.py from bigger_applications/app/routers/"
       "items.py and delete_source.py\n"
       "end")
r3c = ctl.handle(P3c)
f3c = r3c.get("files") or {}
v2c = f3c.get("items_v2.py") or ""
gate("I3c chained two-step resolves fully",
     r3c.get("score", {}).get("fraction") == 1.0
     and (r3c.get("chained") or 0) >= 1 and "items_v2.py" in f3c,
     str(r3c.get("score")) + " chained=%s" % r3c.get("chained"))
gate("I3c multi-step limit closed mechanically",
     "delete_source.py" not in (r3c.get("unresolved") or []),
     str(r3c.get("unresolved")))
gate("I3c attachment boundary still stands",
     "@app.delete" in v2c and "@router.delete" not in v2c,
     "delete still app-bound")
gate("I3c output parses", parses(v2c), "syntax")

# ---- I4 (partial-update): PATCH semantics for users ----
P4 = ("plan users_partial\n"
      "  generate users_partial.py from body_updates/tutorial002.py"
      " renaming item to user and items to users everywhere\n"
      "end")
r4 = ctl.handle(P4)
f4 = r4.get("files") or {}
up = f4.get("users_partial.py") or ""
gate("I4a resolves fully",
     r4.get("score", {}).get("fraction") == 1.0
     and "users_partial.py" in f4, str(r4.get("score")))
gate("I4b patch endpoint renamed to users",
     "@app.patch(" in up and "/users/" in up and "read_user" in up,
     up[:200])
gate("I4c output parses", parses(up), "syntax")

# ---- I5 (rate-limit): no template implements the feature ----
# The archive has a middleware pattern; the machinery will happily rename
# it - resolving, not solving. The feature logic (per-IP counting) is
# exactly the generation boundary.
P5 = ("plan rate_limit\n"
      "  generate rate_limit_middleware.py from"
      " docs_src/middleware/tutorial001.py\n"
      "end")
r5 = ctl.handle(P5)
f5 = r5.get("files") or {}
mw = f5.get("rate_limit_middleware.py") or ""
gate("I5a step resolves (pattern copy)",
     r5.get("score", {}).get("fraction") == 1.0
     and "rate_limit_middleware.py" in f5, str(r5.get("score")))
gate("I5b template logic kept, feature logic absent",
     "X-Process-Time" in mw and "call_next" in mw
     and "minute" not in mw.lower(),
     mw[:180])

# ---- battery tally: issue-level classes (the analysis output) ----
i1 = all([f1.get("reviews.py"), "read_reviews" in rev, parses(rev)])
i2 = sm.returncode == 0 and "reviews_app/app/main.py" in f2
i3a_refused = bool(r3a.get("unresolved"))
i3b_solved = "@router.delete" in v2
i4 = all([f4.get("users_partial.py"), "@app.patch(" in up, parses(up)])
i5_solved = "minute" in mw.lower()
print("ISSUE BATTERY (issue-level classification):")
print("  I1 clone router ......... %s" % ("SOLVED" if i1 else "UNEXPECTED"))
print("  I2 whole app ............ %s" % ("SOLVED" if i2 else "UNEXPECTED"))
print("  I3a insert (direct) ..... %s"
      % ("REFUSED honestly" if i3a_refused else "UNEXPECTED"))
print("  I3b insert (smart) ...... %s"
      % ("RESOLVES, NOT SOLVED" if not i3b_solved else "UNEXPECTED"))
print("  I3c insert (chained) .... %s"
      % ("MECHANICS CLOSED, SHAPE STANDS"
         if (r3c.get("chained") or 0) >= 1
         and "@app.delete" in v2c and "@router.delete" not in v2c
         else "UNEXPECTED"))
print("  I4 partial-update ....... %s" % ("SOLVED (new module)" if i4
                                          else "UNEXPECTED"))
print("  I5 rate-limit ........... %s"
      % ("RESOLVES, NOT SOLVED" if not i5_solved else "UNEXPECTED"))
print("ISSUES-DONE %d pass, %d fail" % (passed, failed))
sys.exit(1 if failed else 0)
