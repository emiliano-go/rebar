"""corpus_flask_test - lever 1.2: a THIRD real corpus (flask repo).

The machine's claim: capability = ingested templates, any corpus. This
suite measures it on the flask repository: whole-repo ingest, scaffold
the official flaskr tutorial app with a coherent rename map, then prove
the renamed app by EXECUTION - the app factory builds and the renamed
TEST SUITE passes against the renamed app.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

from rebartools.tool_ctl import ToolCtl  # noqa: E402

FLASK = "/tmp/flask"
BOOT = "/tmp/rebarboot/bin/python"   # has flask + pytest installed

if not os.path.exists(BOOT):
    # A corpus suite that cannot start its verify interpreter has not failed,
    # it could not run: sweep.py reports this as SKIP, because an environment
    # that is absent is not evidence about the engine either way.
    print("SKIP %s: no verify interpreter at %s (set REBAR_VERIFY_PYTHON)"
          % (os.path.basename(__file__), BOOT))
    sys.exit(0)
ROOT = tempfile.mkdtemp(prefix="rebar_flask_")

passed, failed = 0, 0


def gate(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print("PASS %s" % name)
    else:
        failed += 1
        print("FAIL %s | %s" % (name, detail))


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


# ---- F0: whole-repo ingest of the flask repository ----
ctl = ToolCtl(user="u-flask", data=os.path.join(ROOT, "data"))
r0 = ctl.handle("read the whole repo at %s" % FLASK)
gate("F0a flask repo ingested whole",
     r0.get("status") == "done" and r0.get("files", 0) >= 200,
     "%s files=%s" % (r0.get("status"), r0.get("files")))

# ---- F1: scaffold the flaskr tutorial app, renamed ----
r1 = ctl.handle("scaffold reviews_app from examples/tutorial renaming "
                "blog to reviews everywhere")
files = r1.get("output") or {}
gate("F1a scaffold done", r1.get("status") == "done"
     and r1.get("action") == "scaffold", r1.get("detail", "")[:200])
gate("F1b every python file parses",
     r1.get("validated_bad", 1) == 0,
     "ok=%s bad=%s" % (r1.get("validated_ok"), r1.get("validated_bad")))
gate("F1c blog.py renamed to reviews.py",
     "reviews_app/flaskr/reviews.py" in files,
     str([k for k in files if "reviews" in k])[:200])
gate("F1d template dir renamed",
     "reviews_app/flaskr/templates/reviews/index.html" in files
     and not any("/templates/blog/" in k for k in files),
     str([k for k in files if "templates" in k])[:250])
gate("F1e tests renamed",
     "reviews_app/tests/test_reviews.py" in files
     and not any("test_blog" in k for k in files),
     str([k for k in files if "tests/" in k])[:200])
gate("F1f sql carried and coherent (post table not renamed here)",
     "reviews_app/flaskr/schema.sql" in files
     and "CREATE TABLE post" in files["reviews_app/flaskr/schema.sql"],
     files.get("reviews_app/flaskr/schema.sql", "")[:150])
gate("F1g map reported",
     r1.get("renames") == {"blog": "reviews"},
     str(r1.get("renames")))

# ---- F2: coherence inside the generated code ----
init = files.get("reviews_app/flaskr/__init__.py", "")
rev = files.get("reviews_app/flaskr/reviews.py", "")
gate("F2a __init__ imports the renamed blueprint module",
     "from . import reviews" in init and "register_blueprint(reviews.bp)" in init,
     init[:300])
gate("F2b blueprint renamed including its string",
     'Blueprint("reviews"' in rev and 'Blueprint("blog"' not in rev,
     rev[:300])
gate("F2c template paths renamed coherently",
     '"reviews/index.html"' in rev and '"blog/index.html"' not in rev,
     rev[:400])
gate("F2d sql coherent: code and schema agree on the post table",
     "FROM post p" in rev
     and "CREATE TABLE post" in files.get("reviews_app/flaskr/schema.sql", ""),
     [l for l in rev.splitlines() if "FROM" in l][:3])
gate("F2e functions renamed",
     "def get_post(" in rev and 'Blueprint("reviews"' in rev,
     [l for l in rev.splitlines() if l.startswith("def ")][:8])

# ---- F3: extract and EXECUTE - the app factory must build ----
for out_path, code in files.items():
    dest = os.path.join(ROOT, out_path)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w", encoding="utf-8") as fh:
        fh.write(code)
for out_path, b64 in (r1.get("output_b64") or {}).items():
    import base64
    dest = os.path.join(ROOT, out_path)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as fh:
        fh.write(base64.b64decode(b64))

probe = ("import sys; sys.path.insert(0, %r); "
         "import flaskr; app = flaskr.create_app(); "
         "print('APP-OK %%s %%s' %% (app.name, sorted(app.blueprints)))"
         % os.path.join(ROOT, "reviews_app"))
rr = run([BOOT, "-c", probe])
gate("F3a the renamed app factory EXECUTES",
     rr.returncode == 0 and "APP-OK" in rr.stdout,
     "rc=%s out=%s err=%s" % (rr.returncode, rr.stdout[:200],
                               rr.stderr[-300:]))
gate("F3b the renamed blueprint is registered as 'reviews'",
     "APP-OK" in rr.stdout and "reviews" in rr.stdout,
     rr.stdout[:200])

# ---- F4: the renamed TEST SUITE passes against the renamed app ----
rr = run([BOOT, "-m", "pytest", "-x", "-q", "tests/test_reviews.py"],
         cwd=os.path.join(ROOT, "reviews_app"), timeout=120)
gate("F4a renamed tests pass against the renamed app",
     rr.returncode == 0 and "passed" in rr.stdout,
     "rc=%s tail=%s" % (rr.returncode, (rr.stdout or rr.stderr)[-400:]))
rr = run([BOOT, "-m", "pytest", "-x", "-q", "tests/test_auth.py"],
         cwd=os.path.join(ROOT, "reviews_app"), timeout=120)
gate("F4b unrenamed auth tests still pass",
     rr.returncode == 0 and "passed" in rr.stdout,
     "rc=%s tail=%s" % (rr.returncode, (rr.stdout or rr.stderr)[-300:]))

# ---- F5: the collision hazard, measured - 'post' is BOTH the domain
# noun and the test client's HTTP verb; a map renaming it breaks the
# verb call. The machine renames as instructed (the ledger says so);
# this gate records the exact failure mode instead of hiding it. ----
r5 = ctl.handle("scaffold reviews2_app from examples/tutorial "
                "renaming post to review everywhere")
files5 = r5.get("output") or {}
conftest = files5.get("reviews2_app/tests/conftest.py", "")
gate("F5a the colliding map is applied as instructed",
     r5.get("status") == "done" and r5.get("renames") == {"post": "review"}
     and "client.review(" in conftest and "client.post(" not in conftest,
     "%s renames=%s" % (r5.get("status"), r5.get("renames")))
for out_path, code in files5.items():
    dest = os.path.join(ROOT, out_path)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w", encoding="utf-8") as fh:
        fh.write(code)
probe5 = ("import sys; sys.path.insert(0, %r); "
         "import flaskr; app = flaskr.create_app(); print('APP2-OK')"
         % os.path.join(ROOT, "reviews2_app"))
rr = run([BOOT, "-c", probe5])
gate("F5b the app factory still executes under the colliding map",
     rr.returncode == 0 and "APP2-OK" in rr.stdout,
     "rc=%s err=%s" % (rr.returncode, rr.stderr[-200:]))
rr = run([BOOT, "-m", "pytest", "-x", "-q", "tests/test_blog.py"],
         cwd=os.path.join(ROOT, "reviews2_app"), timeout=120)
gate("F5c the collision breaks exactly at the HTTP verb (measured)",
     rr.returncode != 0 and "no attribute 'review'" in rr.stdout,
     "rc=%s tail=%s" % (rr.returncode, rr.stdout[-200:]))

shutil.rmtree(ROOT, ignore_errors=True)
print("FLASK-DONE %d pass, %d fail" % (passed, failed))
sys.exit(1 if failed else 0)
