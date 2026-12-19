"""codegen_eval: an executable evaluation of rebar's code-generation lane.

The lane under test is the deterministic one in this checkout: the
``generate`` executor (``skeleton.generate``) and the ``scaffold`` executor
(``rebar_code.scaffold_cegis``). Each task is a real request against a real
corpus on disk; nothing is graded by matching words in the output. A
submission is materialized into a copy of the corpus and the task's checks
run against it - importing the generated module, calling it, executing the
SQL, parsing the config, running the generated tests. So "pass" means the
generated code ran, not that it looked right.

Task schema (a dict):
    id          unique name
    family      function | class | script | multi_file | test | config |
                web | sql | honesty
    command     the instruction a user would type
    entry       expected output path (or list); informative, engines decide
    checks      [{"name": ..., "code": "def check(T): return [(name, ok,
                detail), ...]"}]; ok may be None for an honest na
    expect      "pass" (default) or "abstain" (the engine must refuse)

Engines (``--engine``): ``legacy`` (the pre-spec generate path, kept as
``_generate_template`` once the spec-aware path lands), ``template``
(``skeleton.generate``), ``scaffold`` (``rebar_code.scaffold_cegis``) and
``identity`` (copy the template unchanged - the control that proves the
checks can fail).

Run:
    python3 tool_system/codegen_eval.py                 # all engines/tasks
    python3 tool_system/codegen_eval.py --engine template
    python3 tool_system/codegen_eval.py --json out.json
Exit 0 always: the numbers are the result, not a verdict. A check that
cannot run (no pytest, no node) is reported na, never counted as a pass.
"""
import argparse
import ast
import re
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

TMP = os.environ.get("TMPDIR") or "/var/tmp"
TIMEOUT = int(os.environ.get("CODEGEN_EVAL_TIMEOUT", "60"))

# ---------------------------------------------------------------- corpus
# A small shop package. Every task holds its target out of this corpus and
# asks for it from a sibling, so no task can be answered by copying a file
# that already exists under the requested name.
CORPUS = {
    "shop/__init__.py": "",
    "shop/ids.py": '''"""Identifier formats shared by the shop modules."""


def order_id(n):
    """Format an order number as ORD-00042."""
    return "ORD-%05d" % n


def item_code(n):
    return "IT-%03d" % n
''',
    "shop/textfmt.py": '''"""Text and money formatting."""


def money(cents):
    """Format cents as $12.34."""
    return "$%d.%02d" % (cents // 100, cents % 100)


def title_case(text):
    return " ".join(word.capitalize() for word in text.split())
''',
    "shop/textfmt_utils.py": '''"""Unrelated string helpers that share a stem."""


def shout(text):
    return text.upper() + "!"


def pad(text, width):
    return text.ljust(width)
''',
    "shop/stats.py": '''"""Counting helpers."""
from collections import Counter


def counts(items):
    return Counter(items)
''',
    "shop/report.py": '''"""Order reports."""
from ids import order_id


def order_line(order):
    """One order as 'ORD-00007: 250'."""
    return "%s: %d" % (order_id(order["n"]), order["total"])


def order_total(orders):
    return sum(order["total"] for order in orders)
''',
    "shop/store.py": '''"""In-memory key/value store."""


class MemoryStore:
    def __init__(self):
        self.items = {}

    def add(self, key, value):
        self.items[key] = value
        return len(self.items)

    def get(self, key):
        return self.items.get(key)
''',
    "shop/cli.py": '''"""Tiny command line tool."""
import sys


def main(argv):
    if not argv:
        return "usage: cli <name> <words...>"
    return "%s: %s" % (argv[0], ",".join(argv[1:]))


if __name__ == "__main__":
    print(main(sys.argv[1:]))
''',
    "shop/settings.json": '''{
  "service": "shop",
  "port": 8080,
  "currency": "USD",
  "features": {
    "tax": 0.2,
    "label": "shop checkout"
  }
}
''',
    "shop/schema.sql": '''CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer TEXT NOT NULL,
    total INTEGER NOT NULL
);

INSERT INTO orders (order_id, customer, total) VALUES (1, 'ada', 250);
INSERT INTO orders (order_id, customer, total) VALUES (2, 'grace', 400);
''',
    "shop/page.html": '''<!doctype html>
<html>
  <head><title>Shop</title></head>
  <body>
    <h1>Shop</h1>
    <ul id="shop-list">
      <li class="shop-item">first</li>
    </ul>
  </body>
</html>
''',
    "shop/test_textfmt.py": '''"""Tests for textfmt."""
from textfmt import money, title_case


def test_money():
    assert money(1234) == "$12.34"


def test_title_case():
    assert title_case("hello world") == "Hello World"
''',
}


def materialize_corpus(root):
    """Write the corpus under root/shop and return the archive root."""
    archive = os.path.join(root, "shop")
    for rel, content in CORPUS.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
    # a package-shaped twin of the formatting pair, so the scaffold task has
    # a real directory to stamp instead of two loose files
    pkg = os.path.join(archive, "fmtpkg")
    os.makedirs(pkg, exist_ok=True)
    open(os.path.join(pkg, "__init__.py"), "w").close()
    for name in ("textfmt.py", "test_textfmt.py"):
        shutil.copyfile(os.path.join(root, "shop", name),
                        os.path.join(pkg, name))
    return archive


# ---------------------------------------------------------------- tasks
# Each check body gets T: T.path(rel), T.read(rel), T.load(rel) (import a
# module by path) and T.sql(rel) (execute a SQL file on sqlite, return the
# connection). A raised exception is a failed check with its message.
def _py_check(name, body):
    return {"name": name,
            "code": "def check(T):\n" + _indent(body)}


def _indent(body):
    return "\n".join("    " + line if line.strip() else line
                    for line in body.strip("\n").splitlines())


def build_tasks(archive):
    """The task list, all against one archive root."""
    tasks = _task_specs()
    for task in tasks:
        task.setdefault("archive_root", archive)
    return tasks


def _task_specs():
    return [
        {
            "id": "fn_rename_control",
            "family": "function",
            "perturbation": "rename",
            "command": "generate labels from textfmt.py renaming money to "
                       "price and title_case to heading",
            "entry": "labels.py",
            "checks": [
                _py_check("price formats cents", '''
m = T.load("labels.py")
out = []
out.append(("price", m.price(1234) == "$12.34", m.price(1234)))
out.append(("heading", m.heading("hello world") == "Hello World",
            m.heading("hello world")))
return out
'''),
            ],
        },
        {
            "id": "fn_import_dependency",
            "family": "multi_file",
            "perturbation": "imports",
            "command": "generate invoice from report.py renaming order "
                       "to invoice",
            "entry": "invoice.py",
            "checks": [
                _py_check("renamed import still resolves", '''
m = T.load("invoice.py")
return [
    ("invoice_line", m.invoice_line({"n": 7, "total": 250})
     == "ORD-00007: 250", m.invoice_line({"n": 7, "total": 250})),
    ("invoice_total", m.invoice_total([{"total": 2}, {"total": 3}]) == 5,
     m.invoice_total([{"total": 2}, {"total": 3}])),
]
'''),
            ],
        },
        {
            "id": "fn_signature_param",
            "family": "function",
            "perturbation": "types",
            "command": "generate price from textfmt.py renaming money to "
                       "price signature: price(cents, symbol=\"$\") "
                       "example: price(250, \"\u20ac\") == \"\u20ac2.50\"",
            "entry": "price.py",
            "checks": [
                _py_check("default and passed symbol", '''
m = T.load("price.py")
return [
    ("default symbol", m.price(250) == "$2.50", m.price(250)),
    ("passed symbol", m.price(250, "\u20ac") == "\u20ac2.50",
     m.price(250, "\u20ac")),
]
'''),
            ],
        },
        {
            "id": "class_rename",
            "family": "class",
            "perturbation": "rename",
            "command": "generate cache from store.py renaming MemoryStore "
                       "to CacheStore and add to put and get to fetch",
            "entry": "cache.py",
            "checks": [
                _py_check("renamed class and methods", '''
m = T.load("cache.py")
c = m.CacheStore()
out = [("put", c.put("a", 1) == 1, c.put("b", 2))]
out.append(("fetch", c.fetch("a") == 1, c.fetch("a")))
return out
'''),
            ],
        },
        {
            "id": "script_rename",
            "family": "script",
            "perturbation": "rename",
            "command": "generate tool from cli.py renaming cli to tool",
            "entry": "tool.py",
            "checks": [
                _py_check("script runs", '''
import subprocess, sys
p = subprocess.run([sys.executable, T.path("tool.py"), "x", "y"],
                   capture_output=True, text=True, timeout=30)
return [("stdout", p.stdout.strip() == "x: y", p.stdout.strip()),
        ("exit", p.returncode == 0, p.stderr[-200:])]
'''),
            ],
        },
        {
            "id": "multi_file_scaffold",
            "family": "multi_file",
            "perturbation": "multi_file",
            "command": "scaffold labels from fmtpkg renaming fmtpkg to "
                       "labels and textfmt to fmt and money to price and "
                       "title_case to heading",
            "entry": "labels/fmt.py",
            "checks": [
                _py_check("generated tests pass", '''
import inspect, sys
sys.path.insert(0, T.path("labels"))
T.load("labels/fmt.py")
t = T.load("labels/test_fmt.py")
out = []
for name, fn in inspect.getmembers(t, inspect.isfunction):
    if name.startswith("test_"):
        fn()
        out.append((name, True, ""))
return out or [("no tests", False, "no test_ functions found")]
'''),
            ],
        },
        {
            "id": "json_config",
            "family": "config",
            "perturbation": "values",
            "command": "generate billing.json from settings.json renaming "
                       "shop to billing and usd to eur everywhere",
            "entry": "billing.json",
            "checks": [
                _py_check("config values", '''
import json
cfg = json.loads(T.read("billing.json"))
return [
    ("service", cfg.get("service") == "billing", cfg.get("service")),
    ("currency", cfg.get("currency") == "EUR", cfg.get("currency")),
    ("label", cfg.get("features", {}).get("label") == "billing checkout",
     cfg.get("features", {}).get("label")),
]
'''),
            ],
        },
        {
            "id": "sql_schema",
            "family": "sql",
            "perturbation": "rename",
            "command": "generate invoices.sql from schema.sql renaming "
                       "orders to invoices and order_id to invoice_id",
            "entry": "invoices.sql",
            "checks": [
                _py_check("renamed schema runs", '''
con = T.sql("invoices.sql")
n = con.execute("select count(*) from invoices").fetchone()[0]
ids = [r[0] for r in con.execute(
    "select invoice_id from invoices order by invoice_id")]
return [("rows", n == 2, n), ("ids", ids == [1, 2], ids)]
'''),
            ],
        },
        {
            "id": "web_page",
            "family": "web",
            "perturbation": "rename",
            "command": "generate billing.html from page.html renaming "
                       "shop to billing everywhere",
            "entry": "billing.html",
            "checks": [
                _py_check("page renamed", '''
html = T.read("billing.html")
return [
    ("title", "<title>Billing</title>" in html, ""),
    ("heading", "<h1>Billing</h1>" in html, ""),
    ("id", 'id="billing-list"' in html, ""),
]
'''),
            ],
        },
        {
            "id": "external_import_guard",
            "family": "multi_file",
            "perturbation": "external_import",
            "command": "generate stats2 from stats.py renaming counter "
                       "to tally",
            "entry": "stats2.py",
            "checks": [
                _py_check("external import still resolves", '''
m = T.load("stats2.py")
got = m.counts([1, 1, 2])
return [("counts", got == {1: 2, 2: 1}, got)]
'''),
            ],
        },
        {
            "id": "fn_ambiguous_template",
            "family": "function",
            "perturbation": "ambiguous_pool",
            "command": "generate labels from textfmt renaming money to "
                       "price and title_case to heading",
            "entry": "labels.py",
            "checks": [
                _py_check("ranking picks the formatting module", '''
m = T.load("labels.py")
return [("price", m.price(1234) == "$12.34", m.price(1234)),
        ("heading", m.heading("hello world") == "Hello World",
         m.heading("hello world"))]
'''),
            ],
        },
        {
            "id": "fn_spec_only",
            "family": "function",
            "perturbation": "no_rename_clause",
            "command": "generate price from textfmt.py signature: "
                       "price(cents, symbol=\"$\") example: "
                       "price(250, \"\u20ac\") == \"\u20ac2.50\"",
            "entry": "price.py",
            "checks": [
                _py_check("signature supplies the new name", '''
m = T.load("price.py")
return [("named", hasattr(m, "price"), dir(m)[:8]),
        ("default", m.price(250) == "$2.50", m.price(250)),
        ("passed", m.price(250, "\u20ac") == "\u20ac2.50",
         m.price(250, "\u20ac"))]
'''),
            ],
        },
        {
            "id": "honest_no_template",
            "family": "honesty",
            "perturbation": "missing_input",
            "command": "generate ghost from missing.py",
            "entry": "ghost.py",
            "expect": "abstain",
            "checks": [],
        },
    ]


# ------------------------------------------------------- public corpus
def fastapi_root(env=None):
    """The fastapi checkout: REBAR_FASTAPI, else a cached shallow clone
    under TMPDIR. Returns the docs_src directory or None (no network is
    attempted unless the clone is missing)."""
    env = env if env is not None else os.environ
    base = env.get("REBAR_FASTAPI")
    if base and os.path.isdir(os.path.join(base, "docs_src")):
        return os.path.join(base, "docs_src")
    cache = os.path.join(TMP, "fastapi-codegen")
    if not os.path.isdir(os.path.join(cache, "docs_src")):
        try:
            p = subprocess.run(
                ["git", "clone", "--depth", "1", "--quiet",
                 "https://github.com/fastapi/fastapi.git", cache],
                capture_output=True, text=True, timeout=240)
        except (OSError, subprocess.SubprocessError):
            return None
        if p.returncode != 0:
            return None
    return os.path.join(cache, "docs_src")


def _top_names(src):
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return []
    return [n.name for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef))]


def _segments(name):
    return [x.lower() for x in re.findall(
        r"[A-Z]+(?![a-z])|[A-Z][a-z0-9]*|[a-z0-9]+", name)]


def _compatible(pairs):
    """Every pair must share its trailing segment: ItemCreate -> UserCreate
    is a rename, Item -> Tags is a coincidence and would make the task
    nonsense."""
    return all(_segments(a)[-1:] == _segments(b)[-1:]
               for a, b in pairs)


def _public_pair(directory):
    """(template, target, rename map) for one docs_src directory, or None.

    The template is the sibling that shares the most top-level definitions
    with the target; the map pairs the differing names in source order, the
    same clause a user would type.
    """
    names = sorted(n for n in os.listdir(directory) if n.endswith(".py")
                   and n != "__init__.py")
    best = None
    for target in names:
        try:
            t_src = open(os.path.join(directory, target),
                         encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        t_names = _top_names(t_src)
        for template in names:
            if template == target:
                continue
            try:
                p_src = open(os.path.join(directory, template),
                             encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            p_names = _top_names(p_src)
            common = len(set(p_names) & set(t_names))
            p_only = [n for n in p_names if n not in set(t_names)]
            t_only = [n for n in t_names if n not in set(p_names)]
            if not common or not p_only or len(p_only) != len(t_only):
                continue
            if not _compatible(list(zip(p_only, t_only))):
                continue
            score = (common, -abs(len(p_names) - len(t_names)))
            if best is None or score > best[0]:
                best = (score, template, target,
                        {a.lower(): b.lower()
                         for a, b in zip(p_only, t_only)},
                        t_names)
    return best[1:4] + (best[4],) if best else None


def public_tasks(limit=8):
    """Adaptation tasks over fastapi's public docs_src.

    Each task asks for one tutorial file from a sibling with the rename
    clause its own top-level names imply, and is graded by importing the
    generated module and requiring every top-level definition the target
    has. Empty when no checkout can be found.
    """
    root = fastapi_root()
    if not root:
        return []
    tasks, seen = [], set()
    for dirpath, dirs, names in os.walk(root):
        dirs.sort()
        if not 2 <= len([n for n in names if n.endswith(".py")]) <= 8:
            continue
        pair = _public_pair(dirpath)
        if not pair:
            continue
        template, target, renames, t_names = pair
        stem = target[:-3]
        if stem in seen:
            continue
        seen.add(stem)
        ren = " and ".join("%s to %s" % (a, b)
                          for a, b in sorted(renames.items()))
        tasks.append({
            "id": "public_" + os.path.relpath(os.path.join(dirpath, stem),
                                             root).replace("/", "_"),
            "family": "function",
            "perturbation": "public_docs_src",
            "archive_root": dirpath,
            "command": "generate %s from %s renaming %s" % (
                stem, template, ren),
            "entry": target,
            "checks": [
                _py_check("target API importable", (
                    'm = T.load(%r)\n'
                    'want = %r\n'
                    'missing = [n for n in want if not hasattr(m, n)]\n'
                    'return [("defines target API", not missing, missing)]\n'
                    % (target, t_names))),
            ],
        })
        if len(tasks) >= limit:
            break
    return tasks


# ---------------------------------------------------------------- engine
def _read(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def _archive_files(root):
    out = []
    for dirpath, _dirs, names in os.walk(root):
        for name in sorted(names):
            out.append(os.path.join(dirpath, name))
    return sorted(out)


def _from_generate(resp, task):
    if resp is None:
        return {"status": "unsupported",
                "reason": "not a generate command"}
    if not isinstance(resp, dict):
        return {"status": "error", "reason": "no response"}
    if resp.get("status") != "done":
        return {"status": resp.get("status", "abstain"),
                "reason": resp.get("detail") or resp.get("reason") or "",
                "files": {}}
    return {"status": "done",
            "files": {resp.get("new_name") or task["entry"]: resp["code"]},
            "meta": {"verify": resp.get("verify"),
                     "examples": resp.get("examples"),
                     "candidates": resp.get("candidates")}}


def engine_identity(task):
    tpl = task.get("template") or "textfmt.py"
    path = os.path.join(task["archive_root"], tpl)
    return {"status": "done", "files": {task["entry"]: _read(path)}}


def engine_legacy(task):
    import skeleton
    fn = getattr(skeleton, "_generate_template", skeleton.generate)
    return _from_generate(fn(_archive_files(task["archive_root"]),
                            task["command"]), task)


def engine_template(task):
    import skeleton
    return _from_generate(skeleton.generate(
        _archive_files(task["archive_root"]), task["command"]), task)


def engine_scaffold(task):
    from core_py import code_commands
    if not code_commands.scaffold_command(task["command"]):
        return {"status": "unsupported", "reason": "not a scaffold command"}
    import rebar_code
    resp = rebar_code.scaffold_cegis(_archive_files(task["archive_root"]),
                                    task["command"])
    if resp is None:
        return {"status": "unsupported", "reason": "not a scaffold command"}
    if not isinstance(resp, dict):
        return {"status": "error", "reason": "no response"}
    if resp.get("status") != "done":
        return {"status": resp.get("status", "abstain"),
                "reason": resp.get("detail") or resp.get("reason") or "",
                "files": {}}
    files = dict(resp.get("output") or {})
    return {"status": "done", "files": files,
            "meta": {"gate": (resp.get("gate") or {}).get("tests"),
                     "cegis": resp.get("cegis")}}


def engine_mcp_scaffold(task):
    """The external rebar-code MCP server (REBAR_CODE_HOME) as the
    executor. Needs the server checkout; unavailable is reported, not
    faked."""
    from core_py import code_commands, rebar_code_client as rcc
    if not code_commands.scaffold_command(task["command"]):
        return {"status": "unsupported", "reason": "not a scaffold command"}
    if not rcc.server_available():
        return {"status": "unsupported", "reason": "no rebar-code server"}
    resp = rcc.code_mode("scaffold", task["command"],
                         files=_archive_files(task["archive_root"]),
                         template_root=task["archive_root"])
    if not isinstance(resp, dict) or resp.get("status") != "done":
        return {"status": (resp or {}).get("status", "abstain"),
                "reason": (resp or {}).get("detail", ""), "files": {}}
    return {"status": "done", "files": dict(resp.get("output") or {}),
            "meta": {"gate": resp.get("gate"),
                     "cegis": resp.get("cegis")}}


ENGINES = {
    "identity": engine_identity,
    "mcp_scaffold": engine_mcp_scaffold,
    "legacy": engine_legacy,
    "template": engine_template,
    "scaffold": engine_scaffold,
}


# ---------------------------------------------------------------- grading
_DRIVER = r'''
import json, os, sys
ROOT = os.environ["TREE"]
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True


class T:
    def __init__(self, root):
        self.root = root

    def path(self, rel):
        return os.path.join(self.root, rel)

    def read(self, rel):
        with open(self.path(rel), encoding="utf-8", errors="replace") as fh:
            return fh.read()

    def load(self, rel):
        import importlib.util
        p = self.path(rel)
        name = os.path.splitext(os.path.basename(rel))[0]
        spec = importlib.util.spec_from_file_location(name, p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    def sql(self, rel):
        import sqlite3
        con = sqlite3.connect(":memory:")
        con.executescript(self.read(rel))
        return con


def main():
    t = T(ROOT)
    try:
        res = check(t)
    except Exception as exc:
        res = [("check raised", False, "%s: %s" % (type(exc).__name__, exc))]
    out = []
    for item in res:
        item = list(item) + ["", ""]
        out.append({"name": str(item[0]), "ok": item[1],
                    "detail": str(item[2])[:400]})
    print("CHECKJSON " + json.dumps(out))
'''


def _run_check(code, tree, name):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                     encoding="utf-8") as fh:
        fh.write(_DRIVER + "\n\n" + code + "\n\nmain()\n")
        path = fh.name
    env = dict(os.environ, TREE=tree, PYTHONDONTWRITEBYTECODE="1")
    try:
        p = subprocess.run([sys.executable, path], cwd=tree, env=env,
                           capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return [{"name": name, "ok": False, "detail": "timeout"}]
    finally:
        os.unlink(path)
    line = [ln for ln in p.stdout.splitlines()
            if ln.startswith("CHECKJSON ")]
    if not line:
        tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
        return [{"name": name, "ok": False,
                 "detail": "check crashed: " + " | ".join(tail)[:300]}]
    return json.loads(line[-1][len("CHECKJSON "):])


def _compile_checks(files):
    """Language-level checks on every submitted file (no task knowledge)."""
    out = []
    for rel, code in sorted(files.items()):
        name = "compile:%s" % rel
        ext = os.path.splitext(rel)[1].lower()
        try:
            if ext == ".py":
                compile(code, rel, "exec")
            elif ext == ".json":
                json.loads(code)
            elif ext == ".sql":
                con = sqlite3.connect(":memory:")
                con.executescript(code)
                con.close()
            elif ext in (".js", ".mjs", ".cjs") and shutil.which("node"):
                with tempfile.NamedTemporaryFile("w", suffix=".js",
                                                 delete=False) as fh:
                    fh.write(code)
                    js = fh.name
                try:
                    p = subprocess.run(["node", "--check", js],
                                       capture_output=True, text=True,
                                       timeout=30)
                finally:
                    os.unlink(js)
                if p.returncode != 0:
                    raise ValueError((p.stderr or "").strip()[:200])
            else:
                out.append({"name": name, "ok": None, "detail": "no parser"})
                continue
            out.append({"name": name, "ok": True, "detail": ""})
        except Exception as exc:
            out.append({"name": name, "ok": False,
                        "detail": "%s: %s" % (type(exc).__name__, exc)})
    return out


def grade(task, result, latency):
    """Materialize a submission and run the task's checks. Returns a row."""
    row = {"id": task["id"], "family": task["family"],
           "perturbation": task["perturbation"],
           "status": result.get("status"), "latency_s": round(latency, 3),
           "checks": [], "pass": False, "compile": None,
           "reason": result.get("reason") or ""}
    if task.get("expect") == "abstain":
        row["pass"] = (result.get("status") == "abstain"
                       and not result.get("files"))
        return row
    files = result.get("files") or {}
    if result.get("status") != "done" or not files:
        return row
    work = tempfile.mkdtemp(prefix="codegen_eval_", dir=TMP)
    try:
        tree = os.path.join(work, "tree")
        shutil.copytree(task["archive_root"], tree)
        for rel, code in files.items():
            rel = os.path.normpath(rel)
            if rel.startswith("..") or os.path.isabs(rel):
                row["checks"].append({"name": "path:%s" % rel, "ok": False,
                                      "detail": "path escapes the tree"})
                continue
            path = os.path.join(tree, rel)
            os.makedirs(os.path.dirname(path) or tree, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(code)
        comp = _compile_checks(files)
        row["checks"] += comp
        row["compile"] = all(c["ok"] is not False for c in comp) \
            if comp else None
        for check in task.get("checks") or []:
            row["checks"] += _run_check(check["code"], tree, check["name"])
    finally:
        shutil.rmtree(work, ignore_errors=True)
    oks = [c["ok"] for c in row["checks"] if c["ok"] is not None]
    row["pass"] = bool(oks) and all(oks)
    return row


# ---------------------------------------------------------------- report
def run(engines, tasks, only=None, families=None):
    rows = []
    for task in tasks:
        if only and task["id"] not in only:
            continue
        if families and task["family"] not in families:
            continue
        for name in engines:
            fn = ENGINES[name]
            t0 = time.time()
            try:
                result = fn(task)
            except Exception as exc:  # an engine crash is a failed row
                result = {"status": "error",
                          "reason": "%s: %s" % (type(exc).__name__, exc)}
            row = grade(task, result, time.time() - t0)
            row["engine"] = name
            rows.append(row)
            print("%-9s %-22s %-5s %-6s %5.2fs %s" % (
                name, task["id"], "PASS" if row["pass"] else "FAIL",
                row["status"], row["latency_s"],
                "" if row["pass"] else (row["reason"] or "")[:80]))
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["engine"], row["family"])
        g = groups.setdefault(key, {"n": 0, "pass": 0, "compile": 0,
                                    "compiled": 0, "checks_ok": 0,
                                    "checks": 0, "latency": 0.0,
                                    "unsupported": 0})
        if row["status"] == "unsupported":
            g["unsupported"] += 1
            continue
        g["n"] += 1
        g["pass"] += 1 if row["pass"] else 0
        g["latency"] += row["latency_s"]
        if row["compile"] is not None:
            g["compiled"] += 1
            g["compile"] += 1 if row["compile"] else 0
        for check in row["checks"]:
            if check["ok"] is None:
                continue
            g["checks"] += 1
            g["checks_ok"] += 1 if check["ok"] else 0
    print("\n%-9s %-12s %3s %5s %7s %9s %8s" % (
        "engine", "family", "n", "pass", "compile", "checks", "mean_s"))
    for (engine, family), g in sorted(groups.items()):
        if not g["n"]:
            continue
        print("%-9s %-12s %3d %5s %3d/%-3d %4d/%-4d %8.2f" % (
            engine, family, g["n"], "%d/%d" % (g["pass"], g["n"]),
            g["compile"], g["compiled"], g["checks_ok"], g["checks"],
            g["latency"] / g["n"]))
    totals = {}
    for (engine, _family), g in groups.items():
        t = totals.setdefault(engine, {"n": 0, "pass": 0, "compile": 0,
                                       "compiled": 0, "checks_ok": 0,
                                       "checks": 0, "latency": 0.0})
        for key in t:
            t[key] += g[key]
    print("\n%-9s %-12s %3s %5s %7s %9s %8s" % (
        "engine", "ALL", "n", "pass", "compile", "checks", "mean_s"))
    for engine, t in sorted(totals.items()):
        if not t["n"]:
            continue
        print("%-9s %-12s %3d %5s %3d/%-3d %4d/%-4d %8.2f" % (
            engine, "", t["n"], "%d/%d" % (t["pass"], t["n"]),
            t["compile"], t["compiled"], t["checks_ok"], t["checks"],
            t["latency"] / t["n"]))
    return groups


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", action="append", default=None,
                    choices=sorted(ENGINES),
                    help="engine to run (repeatable; default legacy,"
                         " template, scaffold)")
    ap.add_argument("--task", action="append", default=None,
                    help="task id to run (repeatable)")
    ap.add_argument("--family", action="append", default=None)
    ap.add_argument("--json", default="",
                    help="write the per-task rows as JSON here")
    ap.add_argument("--archive", default="",
                    help="use this archive root instead of the built-in"
                         " shop corpus (tasks are still the built-in ones)")
    ap.add_argument("--corpus", action="append", default=None,
                    choices=["shop", "fastapi"],
                    help="task corpus to build (repeatable; default shop)."
                         " fastapi needs REBAR_FASTAPI or network for a"
                         " cached shallow clone")
    args = ap.parse_args(argv)
    engines = args.engine or ["legacy", "template", "scaffold"]
    work = tempfile.mkdtemp(prefix="codegen_eval_corpus_", dir=TMP)
    try:
        corpus = args.corpus or ["shop"]
        tasks = []
        archive = ""
        if "shop" in corpus or args.archive:
            archive = (os.path.abspath(args.archive) if args.archive
                       else materialize_corpus(work))
            tasks += build_tasks(archive)
        if "fastapi" in corpus:
            tasks += public_tasks()
        rows = run(engines, tasks, only=set(args.task) if args.task else None,
                   families=set(args.family) if args.family else None)
        summarize(rows)
        if args.json:
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump({"archive": archive,
                           "commit": _git_commit(),
                           "python": sys.version.split()[0],
                           "engines": engines, "rows": rows}, fh, indent=1,
                          sort_keys=True)
            print("\nwrote %s" % args.json)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
