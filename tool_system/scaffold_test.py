# scaffold_test.py - full-app boilerplate gates (backend + frontend)
# requires: /tmp/fastapi and /tmp/vite clones (see clone commands in megaplan)
import ast
import json
import os
import shutil
import sys

os.environ["REBAR_TOTEM"] = "0"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rebartools.tool_ctl as tool_ctl

FASTAPI = "/tmp/fastapi"
VITE = "/tmp/vite/packages/create-vite"
if not (os.path.isdir(FASTAPI) and os.path.isdir(VITE)):
    print("SKIP scaffold fixtures absent (/tmp/fastapi, /tmp/vite) - "
          "clone them there to run")
    sys.exit(0)
PASSED = FAILED = 0


def gate(label, cond, detail=""):
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print("PASS  %s" % label)
    else:
        FAILED += 1
        print("FAIL  %s  %s" % (label, detail))


DATA = "/tmp/rebar_scaffold_test/data"
shutil.rmtree("/tmp/rebar_scaffold_test", ignore_errors=True)
os.makedirs(DATA, exist_ok=True)
ctl = tool_ctl.ToolCtl(user="scaffold", data=DATA)

# ---- backend: whole-repo ingest includes the .py sources ----
r = ctl.handle("read the whole repo at %s" % FASTAPI)
gate("B1 whole-repo ingest reads 3000+ files",
     r.get("status") == "done" and r.get("files", 0) >= 3000,
     json.dumps(r)[:200])

# ---- backend: scaffold the tutorial app as reviews_app ----
r = ctl.handle("scaffold reviews_app from docs_src/bigger_applications "
               "renaming user to review and users to reviews "
               "and username to reviewer everywhere")
out = r.get("output") or {}
files = r.get("files") or []
gate("B2 scaffold done",
     r.get("status") == "done" and r.get("action") == "scaffold"
     and len(files) == 9, json.dumps(r)[:300])
gate("B2a users.py renamed to reviews.py",
     "reviews_app/app/routers/reviews.py" in out, str(sorted(out))[:300])
gate("B2b main.py present", "reviews_app/app/main.py" in out, None)
main_code = out.get("reviews_app/app/main.py", "")
gate("B2c main import renamed coherently",
     "from .routers import items, reviews" in main_code, main_code[:200])
gate("B2d include_router renamed",
     "app.include_router(reviews.router)" in main_code, main_code[:200])
rev_code = out.get("reviews_app/app/routers/reviews.py", "")
gate("B2e router paths renamed",
     "/reviews/" in rev_code and 'tags=["reviews"]' in rev_code,
     rev_code[:200])
gate("B2f no user segment survives in the router",
     "read_users" not in rev_code and "username" not in rev_code, None)
gate("B2g all py files parse",
     r.get("validated_bad", 1) == 0 and r.get("validated_ok", 0) >= 7,
     "ok=%s bad=%s" % (r.get("validated_ok"), r.get("validated_bad")))
gate("B2h every emitted py file ast-parses",
     all(ast.parse(c) for p, c in out.items() if p.endswith(".py")), None)
gate("B2i py count matches tree",
     sum(1 for p in out if p.endswith(".py")) == 9, None)

# ---- frontend: ingest create-vite, scaffold template-react as my_todo ----
r2 = ctl.handle("read the documents in %s" % VITE)
gate("F1 create-vite ingest",
     r2.get("status") == "done" and r2.get("files", 0) >= 200,
     json.dumps(r2)[:200])
r3 = ctl.handle("scaffold my_todo from template-react renaming app to todo")
out3 = r3.get("output") or {}
files3 = r3.get("files") or {}
gate("F2 frontend scaffold done",
     r3.get("status") == "done" and len(files3) >= 12,
     json.dumps(r3)[:300])
gate("F2a App.jsx renamed to Todo.jsx",
     "my_todo/src/Todo.jsx" in out3, str(sorted(out3))[:300])
gate("F2b _gitignore becomes .gitignore",
     "my_todo/.gitignore" in out3, None)
main_jsx = out3.get("my_todo/src/main.jsx", "")
gate("F2c main.jsx import coherent with renamed file",
     "import Todo from './Todo.jsx'" in main_jsx, main_jsx[:200])
gate("F2d jsx tag renamed", "<Todo />" in main_jsx, main_jsx[:200])
gate("F2e react dep untouched",
     '"react"' in out3.get("my_todo/package.json", ""), None)
gate("F2f vite.config.js node-validated",
     any(x.get("out") == "my_todo/vite.config.js"
         and x.get("validated") is True for x in files3), None)
gate("F2g jsx marked not-checkable",
     any(x.get("out") == "my_todo/src/Todo.jsx"
         and x.get("validated") is None for x in files3), None)
gate("F2h binary carried byte-identical",
     "my_todo/src/assets/hero.png" in (r3.get("output_b64") or {})
     and r3.get("binaries", 0) >= 1, str(r3.get("binaries")))
import base64 as _b64
_h = r3.get("output_b64", {}).get("my_todo/src/assets/hero.png", "")
gate("F2h2 binary bytes identical to template",
     _h != "" and _b64.b64decode(_h) ==
     open(VITE + "/template-react/src/assets/hero.png", "rb").read(), None)
gate("F2i index.html keeps entry path",
     "/src/main.jsx" in out3.get("my_todo/index.html", ""), None)

# ---- F3: literal value substitution (colors) ----
ctl.handle("read the documents in %s" % VITE)
r6 = ctl.handle("scaffold my_todo from template-react "
                "renaming app to todo and #aa3bff to #0066ff")
out6 = r6.get("output") or {}
css = out6.get("my_todo/src/index.css", "")
gate("F3a color substituted in css",
     "#0066ff" in css and "#aa3bff" not in css, css[:150])
gate("F3b values ledgered separately",
     r6.get("values") == {"#aa3bff": "#0066ff"}
     and "#aa3bff" not in (r6.get("renames") or {}),
     str(r6.get("values")) + " / " + str(r6.get("renames")))
gate("F3c identifier renames still applied",
     "my_todo/src/Todo.jsx" in out6, None)

# ---- refusals ----
r4 = ctl.handle("scaffold x_app from nosuch_fragment_xyz")
gate("R1 missing template abstains",
     r4.get("status") == "abstain" and "nosuch_fragment" in
     str(r4.get("detail", "")), json.dumps(r4)[:200])
ctl2 = tool_ctl.ToolCtl(user="scaffold2", data=DATA)
r5 = ctl2.handle("scaffold x from template-react renaming app to todo")
gate("R2 no archive -> guidance",
     r5.get("status") == "abstain" and "archive" in
     str(r5.get("detail", "")), json.dumps(r5)[:200])

# ---- renderer: the scaffold must render as a manifest, not as generate ----
import rebar_api
txt = rebar_api.render(r3)
gate("V1 renderer shows the scaffold manifest",
     "Boilerplated" in txt and "my_todo/src/Todo.jsx" in txt
     and "Todo.jsx" in txt, txt[:200])
gate("V2 generate render unaffected",
     ctl.handle("read the whole repo at %s" % FASTAPI) is not None
     and "Generated" in rebar_api.render(ctl.handle(
         "generate items2 from bigger_applications/app/routers/items.py "
         "renaming items to items2"))[:60], None)

# ---- MF: multi-fragment scaffold (two template trees, one command) ----
ctl.handle("read the documents in %s" % VITE)
r7 = ctl.handle("scaffold kit from template-react and template-vue "
                "renaming app to kit")
out7 = r7.get("output") or {}
react7 = [o for o in out7 if o.startswith("kit/template-react/")]
vue7 = [o for o in out7 if o.startswith("kit/template-vue/")]
gate("MF1 both trees scaffolded",
     r7.get("status") == "done" and len(react7) >= 8
     and len(vue7) >= 8, "%d + %d" % (len(react7), len(vue7)))
gate("MF2 per-fragment prefixes (no collisions)",
     all(o.count("kit/template-") == 1 for o in out7)
     and "kit/package.json" not in out7, str(sorted(out7)[:4]))
gate("MF3 renames still coherent",
     "kit/template-react/src/Kit.jsx" in out7
     and "kit/template-vue/src/Kit.vue" in out7,
     str([o for o in out7 if "Kit" in o]))
r8 = ctl.handle("scaffold half from template-react and nosuch_dir_xyz")
gate("MF4 missing fragment abstains",
     r8.get("status") == "abstain" and "nosuch_dir_xyz" in
     str(r8.get("detail", "")), json.dumps(r8)[:150])

# ---- W: whole-token renames for ANY case shape (lever 2.1) ----
ctl.handle("read the documents in %s" % VITE)
rW1 = ctl.handle("generate counter2 from template-react/src/App.jsx "
                 "renaming setCount to updateCount")
codeW = rW1.get("code") or ""
gate("W1 camelCase whole-token rename applies",
     rW1.get("status") == "done" and "updateCount" in codeW
     and "setCount" not in codeW, codeW[:120])
gate("W2 the co-identifiers stay coherent (count untouched)",
     "count" in codeW and "useState" in codeW, codeW[:120])
rW3 = ctl.handle("read the whole repo at %s" % FASTAPI)
rW3 = ctl.handle("generate users2 from docs_src/bigger_applications/app/"
                 "routers/users.py renaming read_users to list_reviewers")
codeW3 = rW3.get("code") or ""
gate("W3 underscore whole-token rename still exact",
     rW3.get("status") == "done" and "list_reviewers" in codeW3
     and "read_users" not in codeW3, codeW3[:120])
gate("W4 neighboring tokens untouched by the exact pair",
     "read_user_me" in codeW3 and "username" in codeW3, codeW3[:160])

print("scaffold_test: %d pass, %d fail" % (PASSED, FAILED))
sys.exit(1 if FAILED else 0)
