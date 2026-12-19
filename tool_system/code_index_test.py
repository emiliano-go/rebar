#!/usr/bin/env python3
"""Pinning suite: the code structure index and the turns it answers.

Builds a small repository on disk (symbols, imports, calls, a failing test,
a config file), indexes it, and checks each code-understanding turn against
what the source actually says - never against a canned answer. The last
block indexes this checkout's own core_py and asks a question whose ground
truth is the file it is running from.

Exit 0 iff every gate passes. Run: .venv/bin/python tool_system/code_index_test.py
"""
import glob
import os
import shutil
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from core_py.code_index import CodeIndex  # noqa: E402
from core_py import mermaid  # noqa: E402

PASS = FAIL = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, str(detail)[:240]))


def ans(idx, q):
    got = idx.answer(q)
    return got[1] if got else ""


# ---------------------------------------------------------------- fixture
REPO = tempfile.mkdtemp(prefix="code_index_repo_")


def W(rel, text):
    path = os.path.join(REPO, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


W("pkg/db.py", '''"""A tiny database wrapper."""
import sqlite3


class Store:
    """Keeps one sqlite handle."""

    def __init__(self, path):
        self.path = path
        self.conn = None

    def connect(self):
        """Open the connection lazily."""
        if self.conn is None:
            self.conn = sqlite3.connect(self.path)
        return self.conn

    def query(self, sql, args=()):
        """Run one statement and return every row."""
        return self.connect().execute(sql, args).fetchall()


def open_store(path):
    """Build a Store for a database file."""
    return Store(path)
''')
W("pkg/auth.py", '''"""Password hashing and sessions."""
import hashlib

from .db import open_store


def hash_password(raw, salt=None):
    """Return (salt, hex digest) for a password."""
    salt = salt or "s"
    return salt, hashlib.sha256((salt + raw).encode()).hexdigest()


class Session:
    """A logged-in session."""

    def __init__(self, store, user):
        self.store = store
        self.user = user

    def login(self, raw):
        """Check a password against the stored hash."""
        row = self.store.query("select salt, digest from users", ())
        if not row:
            return False
        salt, digest = row[0]
        return hash_password(raw, salt)[1] == digest

    def logout(self):
        """Forget the session."""
        self.user = None


def make_session(db_path, user):
    """Open the store and return a Session."""
    return Session(open_store(db_path), user)
''')
W("pkg/app.py", '''"""Command line entry point."""
import sys

from .auth import make_session


def run(argv):
    """Dispatch a login command line."""
    session = make_session(argv[1], argv[2])
    if not session.login(argv[3]):
        print("bad password")
        return 1
    return 0


def main():
    """Run with the process arguments."""
    return run(sys.argv)
''')
W("pkg/config.yaml", "worker:\n  pool: 4\nqueue:\n  backend: memory\n")
W("tests/test_auth.py", '''from pkg.auth import Session


def test_bad_password():
    s = Session(None, "u")
    assert s.login("x") is False
''')

FILES = sorted(glob.glob(os.path.join(REPO, "**", "*"), recursive=True))
FILES = [f for f in FILES if os.path.isfile(f)]
IDX = CodeIndex(FILES, root=REPO)

# ------------------------------------------------------------- structure
gate("S1 modules indexed",
     {"pkg/db.py", "pkg/auth.py", "pkg/app.py", "pkg/config.yaml"} <= set(IDX.modules),
     sorted(IDX.modules))
gate("S2 nested symbols",
     {"Session", "Session.login", "Session.logout", "hash_password",
      "make_session"} <= set(IDX.symbols), sorted(IDX.symbols)[:20])
gate("S3 call resolves across files",
     any(c.endswith("Store.query") for c in IDX.symbols["Session.login"].callees),
     IDX.symbols["Session.login"].callees)
gate("S4 callers are recorded",
     any(c.endswith("run") for c in IDX.symbols["make_session"].callers),
     IDX.symbols["make_session"].callers)

# ---------------------------------------------------------------- turns
t = ans(IDX, "what does hash_password do")
gate("Q1 function explain cites the body",
     "pkg/auth.py" in t and "sha256" in t and "salt" in t, t)
t = ans(IDX, "where is login handled")
gate("Q2 where names the method and its class",
     "pkg/auth.py" in t and "Session.login" in t and ":20" in t, t)
t = ans(IDX, "what imports open_store")
gate("Q3 importers", "pkg/auth.py" in t and "pkg/db.py" in t, t)
t = ans(IDX, "what calls make_session")
gate("Q4 callers", "run" in t and "pkg/app.py" in t, t)
t = ans(IDX, "how do the modules interact")
gate("Q5 module edges",
     all(f in t for f in ("pkg/app.py", "pkg/auth.py", "pkg/db.py")), t)
t = ans(IDX, "walk me through pkg/app.py")
gate("Q6 walkthrough is ordered",
     "reading order" in t and "run" in t and "main" in t
     and t.index("run") < t.index("main"), t)
t = ans(IDX, "why would login fail")
gate("Q7 failure paths",
     "row" in t and "returns False" in t, t)
t = ans(IDX, "how does a password reach the database")
gate("Q8 data flow goes through calls",
     "hash_password" in t and "login" in t and "query" in t, t)
t = ans(IDX, "what does config.yaml configure")
gate("Q9 config keys", "worker.pool" in t and "queue.backend" in t, t)
t = ans(IDX, "where is frobnicate handled")
gate("Q10 missing is said, not invented",
     "not in the ingested code" in t and "frobnicate" in t, t)
t = ans(IDX, "show me the code in pkg/db.py")
gate("Q11 show me the code quotes the file",
     "```python" in t and "def open_store" in t and "From pkg/db.py" in t, t)

# -------------------------------------------------------------- diagrams
m = IDX.diagram("modules")
gate("G1 module diagram validates", bool(m) and mermaid.validate(m).get("ok"),
     m)
gate("G2 module diagram has every edge",
     all(x in m for x in ("pkg_app_py", "pkg_auth_py", "pkg_db_py")), m)
c = IDX.diagram("flow", "Session.login")
gate("G3 call diagram validates", bool(c) and mermaid.validate(c).get("ok"),
     c)
gate("G4 call diagram has the callee", "Store_query" in c or "hash_password" in c,
     c)

# ------------------------------------------------------- this checkout
own = sorted(glob.glob(os.path.join(ROOT, "core_py", "*.py")))
SELF = CodeIndex(own, root=ROOT)
t = ans(SELF, "where is CodeIndex.answer defined")
gate("R1 self-location names this file",
     "core_py/code_index.py" in t and "answer" in t, t)
t = ans(SELF, "what calls CodeIndex.find")
gate("R2 self-callers",
     "core_py/code_index.py" in t and "symbol" in t, t)
t = SELF.render_modules()
gate("R3 self import graph is not empty", "core_py/" in t, t[:300])

shutil.rmtree(REPO, ignore_errors=True)
print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
