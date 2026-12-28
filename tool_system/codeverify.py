"""codeverify: generate, run and judge tests for a code answer or an edit.

The question this module answers is not "does the code look right" but "what
does it do, and did the edit change it". Tests are synthesized from structure -
signatures, annotations, defaults, docstring examples - and from the behaviour
observed by running the code in a subprocess. Nothing is invented by a model:
every assertion is a recorded call, an exception type, or a doctest line the
author already wrote.

The pieces, each usable alone:

  discover_units   functions and methods with their signatures, docstrings,
                   doctest examples and the external calls their bodies make.
  generate_tests   characterization tests: calls with seeded inputs, pinned
                   results or exception types, doctest runners, stateful
                   sequences and mocked I/O. Flaky calls are reported, never
                   pinned to a random value.
  run_tests        materialize a tree in a scratch directory, run pytest with
                   a JUnit XML report, parse it into per-case outcomes.
  classify         failure interpretation: assertion, exception, collection,
                   timeout, flaky - with the test and source lines.
  measure_coverage line coverage with the stdlib only (sys.settrace around
                   pytest), so it works where the coverage package is absent.
  mutation_testing flip comparisons, boolean operators and constants in the
                   code under test and count how many mutants the generated
                   suite kills. A suite that passes on every mutant proves
                   little; the surviving mutants name what it missed.
  regression_tests keep only the generated tests that fail on the old code
                   and pass on the new one - tests for a fix, not for a copy.
  verify_patch     judge a patch: its own tests pass, the old tests say whether
                   behaviour changed, and caller-supplied hidden-style tests
                   say whether the patch is accepted or rejected.
  verify_code      one entry point over the above, bounded and timed.

Honesty rules: a phase whose tool is missing returns "na" with the reason;
a call that was not reproducible is marked flaky instead of pinned; a
timeout is a timeout, not a pass; coverage and mutation scores are None
when nothing was measured rather than 0.

All execution happens in subprocesses under a scratch directory with the
given timeout. Paths escaping the scratch root are refused before writing.
"""
from core_py.loud import fell_back as _fell_back
import ast
import copy
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from xml.etree import ElementTree

MAX_FILES = 64
MAX_BYTES = 512 * 1024
MAX_UNITS = 24
MAX_CALLS_PER_UNIT = 8
MAX_TESTS = 120
MAX_MUTANTS = 8
DEFAULT_TIMEOUT = 60
MUTANT_TIMEOUT = 20
PROBE_CALL_TIMEOUT = 2.0
MAX_SOURCE_CHARS = 400

_BUILTIN_EXC = {
    "ArithmeticError", "AssertionError", "AttributeError", "EOFError",
    "Exception", "FileNotFoundError", "FloatingPointError", "ImportError",
    "IndexError", "KeyError", "LookupError", "MemoryError", "NameError",
    "NotImplementedError", "OSError", "OverflowError", "PermissionError",
    "RecursionError", "RuntimeError", "StopIteration", "SyntaxError",
    "TimeoutError", "TypeError", "UnicodeError", "ValueError",
    "ZeroDivisionError",
}

_TYPE_POOLS = {
    "int": ["2", "1", "0"],
    "str": ["'abc'", "'Hello, World!'", "''"],
    "float": ["1.5", "0.0", "-2.5"],
    "bool": ["True", "False"],
    "list": ["[1, 2, 3]", "[2, 4]", "[]"],
    "dict": ["{'a': 1}", "{}"],
    "tuple": ["(1, 2)", "()"],
    "set": ["{1, 2}", "set()"],
    "bytes": ["b'abc'", "b''"],
    "None": ["None"],
}

_NAME_POOLS = [
    (r"(?:^|_)(?:n|num|count|size|age|qty|amount|total|limit|width|height|"
     r"index|idx|i|k|sides|depth|retries)$", "int"),
    (r"(?:^|_)(?:text|name|title|msg|message|word|line|label|slug|key|"
     r"prefix|suffix|path|file|filename|s)$", "str"),
    (r"(?:^|_)(?:items|values|rows|list|nums|numbers|args|elements|seq)$",
     "list"),
    (r"(?:^|_)(?:data|mapping|opts|options|config|params|record|row|d)$",
     "dict"),
    (r"(?:^|_)(?:ok|flag|enabled|verbose|debug|strict)$", "bool"),
]


class VerifyError(ValueError):
    """The request is malformed (bad path, too large, not text)."""


# ---------- input normalization ----------

def _norm_files(files, default_name="target.py"):
    """{relpath: text} checked for path escapes, text-ness and total size."""
    if files is None:
        return {}
    if isinstance(files, str):
        files = {default_name: files}
    if not isinstance(files, dict):
        raise VerifyError("files must be an object of relative path -> text")
    out = {}
    total = 0
    for rel, code in files.items():
        if not isinstance(rel, str) or not isinstance(code, str):
            raise VerifyError("files must map strings to strings")
        norm = os.path.normpath(rel)
        if (os.path.isabs(norm) or norm == ".."
                or norm.startswith(".." + os.sep) or norm == "."):
            raise VerifyError("%r escapes the scratch root" % rel)
        total += len(code.encode("utf-8"))
        if total > MAX_BYTES:
            raise VerifyError("files exceed %d bytes" % MAX_BYTES)
        out[norm.replace("\\", "/")] = code
    if len(out) > MAX_FILES:
        raise VerifyError("more than %d files" % MAX_FILES)
    return out


def _write_tree(root, files):
    for rel, code in files.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path) or root, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(code)


def _module_name(rel):
    p = rel[:-3] if rel.endswith(".py") else rel
    parts = [x for x in p.split("/") if x and x != "."]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _is_test_file(rel):
    base = os.path.basename(rel)
    return (base.startswith("test_") or base.endswith("_test.py")
            or "/tests/" in "/" + rel or base == "conftest.py")


def pick_module(files):
    """The python file most worth testing: most top-level definitions."""
    best, best_score = None, None
    for rel in sorted(files):
        if not rel.endswith(".py") or _is_test_file(rel):
            continue
        try:
            tree = ast.parse(files[rel])
        except (SyntaxError, ValueError):
            continue
        defs = sum(1 for n in tree.body
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.ClassDef)))
        score = (defs, -rel.count("/"), -len(rel))
        if best_score is None or score > best_score:
            best, best_score = rel, score
    return best


# ---------- unit discovery ----------

def _ann(node):
    if node is None:
        return ""
    try:
        text = ast.unparse(node)
    except Exception:
        _fell_back()
        return ""
    return text[:40]


def _base_type(ann):
    head = re.split(r"[\[]", ann or "", 1)[0].strip().lower()
    return {"integer": "int", "string": "str", "boolean": "bool",
            "number": "float"}.get(head, head)


def _doctest_examples(doc):
    if not doc:
        return 0
    try:
        import doctest
        return len(doctest.DocTestParser().get_examples(doc))
    except Exception:
        _fell_back()
        return 0


def _param_units(fn_args):
    params = []
    pos = list(fn_args.posonlyargs) + list(fn_args.args)
    defaults = [None] * (len(pos) - len(fn_args.defaults)) + \
        list(fn_args.defaults)
    for a, d in zip(pos, defaults):
        params.append({"name": a.arg, "ann": _ann(a.annotation),
                       "default": ast.unparse(d) if d is not None else None,
                       "kind": "pos"})
    for a, d in zip(fn_args.kwonlyargs, fn_args.kw_defaults):
        params.append({"name": a.arg, "ann": _ann(a.annotation),
                       "default": ast.unparse(d) if d is not None else None,
                       "kind": "kw"})
    if fn_args.vararg is not None:
        params.append({"name": fn_args.vararg.arg, "ann": "", "default": None,
                       "kind": "vararg"})
    if fn_args.kwarg is not None:
        params.append({"name": fn_args.kwarg.arg, "ann": "", "default": None,
                       "kind": "kwarg"})
    return params


_EXTERNAL_CALLS = [
    (("open",), "builtins.open",
     "mock.mock_open(read_data='a=1\\nb = 2\\n')"),
    (("subprocess.run", "subprocess.check_output", "subprocess.call",
      "subprocess.Popen"),
     "subprocess.run", "mock.Mock(returncode=0, stdout=b'', stderr=b'')"),
    (("requests.get", "requests.post", "requests.request"),
     "requests.get", "mock.Mock(status_code=200, text='', "
     "json=lambda: {})"),
    (("socket.socket",), "socket.socket", "mock.Mock()"),
    (("time.sleep",), "time.sleep", "mock.Mock()"),
    (("time.time",), "time.time", "mock.Mock(return_value=0.0)"),
    (("input",), "builtins.input", "mock.Mock(return_value='')"),
    (("os.system",), "os.system", "mock.Mock(return_value=0)"),
    (("urllib.request.urlopen",), "urllib.request.urlopen", "mock.Mock()"),
    (("sqlite3.connect",), "sqlite3.connect", "mock.Mock()"),
]


def _external_calls(node):
    """Patch expressions for the I/O a function's body can reach."""
    called = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            try:
                called.add(ast.unparse(sub.func))
            except Exception:
                _fell_back()
                pass
    out = []
    for names, patch_target, mock_expr in _EXTERNAL_CALLS:
        if any(c in called or c.split(".")[-1] in called for c in names):
            expr = "mock.patch(%r, %s)" % (patch_target, mock_expr)
            if expr not in out:
                out.append(expr)
    return out


_NONDET_RE = re.compile(
    r"\b(?:random\.\w+|time\.(?:time|monotonic|perf_counter|process_time|"
    r"localtime|gmtime|strftime)|uuid\.\w+|secrets\.\w+|urandom)\b")


def _nondet(node):
    """Whether a body draws from a source that changes between calls."""
    src = ast.unparse(node) if hasattr(ast, "unparse") else ""
    return bool(_NONDET_RE.search(src))


def _top_imports(code):
    """Top-level module names a file imports, for the missing-import stubs."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return []
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and \
                node.level == 0:
            names.append(node.module.split(".")[0])
    return sorted(set(names))


def discover_units(code):
    """Functions and methods with signature, docstring and doctest counts."""
    tree = ast.parse(code)
    units = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node) or ""
            units.append({
                "name": node.name, "kind": "function",
                "line": node.lineno, "async": isinstance(
                    node, ast.AsyncFunctionDef),
                "params": _param_units(node.args),
                "returns": _ann(node.returns), "doc": doc,
                "doctests": _doctest_examples(doc),
                "external": _external_calls(node),
                "nondet": _nondet(node),
                "decorators": [ast.unparse(d)[:40] for d in node.decorator_list],
                "private": node.name.startswith("_"),
            })
        elif isinstance(node, ast.ClassDef):
            methods = [n for n in node.body
                       if isinstance(n, (ast.FunctionDef,
                                         ast.AsyncFunctionDef))]
            public = [m for m in methods if not m.name.startswith("_")]
            init = next((m for m in methods if m.name == "__init__"), None)
            units.append({
                "name": node.name, "kind": "class", "line": node.lineno,
                "async": False,
                "params": _param_units(init.args) if init else [],
                "methods": [{
                    "name": m.name, "line": m.lineno,
                    "params": _param_units(m.args),
                    "external": _external_calls(m),
                    "nondet": _nondet(m),
                    "async": isinstance(m, ast.AsyncFunctionDef),
                } for m in public[:8]],
                "doc": ast.get_docstring(node) or "",
                "doctests": _doctest_examples(ast.get_docstring(node) or ""),
                "external": _external_calls(node),
                "nondet": _nondet(node),
                "decorators": [], "private": node.name.startswith("_"),
            })
    units.sort(key=lambda u: (u["private"], u["line"]))
    return units[:MAX_UNITS]


# ---------- call synthesis ----------

def _pool_for(param):
    ann = _base_type(param.get("ann"))
    pool = list(_TYPE_POOLS.get(ann, []))
    if not pool:
        for pat, tname in _NAME_POOLS:
            if re.search(pat, param.get("name") or "", re.I):
                pool = list(_TYPE_POOLS[tname])
                break
    if param.get("default") is not None:
        pool.append(param["default"])
    for fallback in ("1", "'abc'", "[]", "None"):
        if fallback not in pool:
            pool.append(fallback)
    return pool


def _calls_for(unit, rng, cls=None):
    """Call descriptors: setup lines, call expression, patch expressions."""
    setup = []
    target = "target.%s" % unit["name"]
    if unit["kind"] == "class":
        ctor_params = [p for p in unit["params"] if p["name"] not in
                       ("self", "cls")]
        ctor_pos, ctor_kw = _args_for(ctor_params, rng, base=True)[0]
        ctor_args = ", ".join([x for x in (ctor_pos, ctor_kw) if x])
        setup = ["obj = %s(%s)" % (target, ctor_args)]
        calls = []
        for method in unit["methods"]:
            params = [p for p in method["params"]
                      if p["name"] not in ("self", "cls")]
            variants = _args_for(params, rng, base=False)
            for vi, (args, kwargs) in enumerate(variants[:2]):
                calls.append({
                    "label": "%s.%s#%d" % (unit["name"], method["name"], vi),
                    "setup": setup,
                    "call": "obj.%s(%s)" % (method["name"], args),
                    "patches": method["external"],
                    "stateful": False,
                    "nondet": bool(method.get("nondet")),
                })
        return calls
    params = [p for p in unit["params"]
              if p["kind"] in ("pos", "kw") and p["name"] not in
              ("self", "cls")]
    calls = []
    for vi, (args, kwargs) in enumerate(_args_for(params, rng, base=False)):
        call = "%s(%s)" % (target, args)
        if kwargs:
            call = "%s(%s)" % (target, ", ".join(
                [a for a in (args,) if a] + [kwargs]))
        calls.append({"label": "%s#%d" % (unit["name"], vi),
                      "setup": setup, "call": call,
                      "patches": unit["external"], "stateful": False,
                      "nondet": bool(unit.get("nondet"))})
    return calls[:MAX_CALLS_PER_UNIT]


def _boundary(param):
    """The value a branch most often tests: 0, '', [] or None."""
    kind = _base_type(param.get("ann"))
    if not kind:
        for pat, tname in _NAME_POOLS:
            if re.search(pat, param.get("name") or "", re.I):
                kind = tname
                break
    return {"int": "0", "float": "0.0", "str": "''", "list": "[]",
            "dict": "{}", "tuple": "()", "set": "set()", "bytes": "b''",
            "bool": "False"}.get(kind, "0")


def _args_for(params, rng, base=True):
    """[(positional text, keyword text)] variants, most plausible first."""
    required = [p for p in params if p["default"] is None
                and p["kind"] in ("pos", "kw")]
    chosen = {}
    for p in params:
        pool = _pool_for(p)
        chosen[p["name"]] = pool[0] if p in required else (
            p["default"] if p["default"] is not None else pool[0])

    def render(values):
        pos, kw = [], []
        for p in params:
            val = values[p["name"]]
            if p["kind"] == "pos":
                pos.append(val)
            else:
                kw.append("%s=%s" % (p["name"], val))
        return ", ".join(pos), ", ".join(kw)

    variants = [render(chosen)]
    if base:
        return variants
    varied = 0
    for alt_kind in ("pool", "boundary"):
        for p in params:
            if varied >= 4:
                break
            pool = _pool_for(p)
            alt = (pool[1] if len(pool) > 1 else None) if alt_kind == "pool" \
                else _boundary(p)
            if alt is None or alt == chosen[p["name"]]:
                continue
            vals = dict(chosen)
            vals[p["name"]] = alt
            variants.append(render(vals))
            varied += 1
    pos_params = [p for p in params if p["kind"] == "pos"]
    if len(pos_params) >= 2:
        # swapped arguments are how bounds/order bugs show up without a spec
        first, second = pos_params[0]["name"], pos_params[1]["name"]
        if chosen[first] != chosen[second]:
            vals = dict(chosen)
            vals[first], vals[second] = vals[second], vals[first]
            variants.append(render(vals))
    pairs = 0
    for i in range(len(params)):
        for j in range(i + 1, len(params)):
            if pairs >= 3:
                break
            vals = dict(chosen)
            vals[params[i]["name"]] = _boundary(params[i])
            vals[params[j]["name"]] = _boundary(params[j])
            variants.append(render(vals))
            pairs += 1
    rand_vals = {}
    for p in params:
        pool = _pool_for(p)
        rand_vals[p["name"]] = pool[rng.randrange(len(pool))]
    variants.append(render(rand_vals))
    seen, out = set(), []
    for v in variants:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


# ---------- probe: observe behaviour in a subprocess ----------

_PROBE_HEAD = '''\
import contextlib
import json
import os
import re
import signal
import sys
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import random
random.seed(%(seed)d)


def _stub_missing(names):
    import types

    class _Stub:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return _Stub()

        def __call__(self, *a, **k):
            return _Stub()

        def __getitem__(self, key):
            return _Stub()

        def __iter__(self):
            return iter(())

    for name in names:
        if name in sys.modules:
            continue
        try:
            __import__(name)
        except BaseException:
            mod = types.ModuleType(name)
            mod.__getattr__ = lambda attr: _Stub
            sys.modules[name] = mod


_stub_missing(%(stubs)r)

try:
    import %(module)s as target
    IMPORT_ERROR = None
except BaseException as _exc:
    target = None
    IMPORT_ERROR = "%%s: %%s" %% (type(_exc).__name__, _exc)

OBS = []
HAVE_ALARM = hasattr(signal, "setitimer")
_DEAD = set()


def _timeout(signum, frame):
    raise TimeoutError("call exceeded %(call_timeout)s s")


def _ctx(patches):
    stack = contextlib.ExitStack()
    for p in patches:
        stack.enter_context(eval(p, {"mock": mock}))
    return stack


def observe(label, setup, call, patches, twice, nondet):
    key = label.split("#")[0]
    if key in _DEAD:
        OBS.append({"label": label, "setup": setup, "call": call,
                    "patches": patches, "ok": False, "r1": None,
                    "r2": None, "stable": False, "exc": "TimeoutError",
                    "msg": "skipped after an earlier timeout",
                    "nondet": nondet})
        return
    rec = {"label": label, "setup": setup, "call": call,
           "patches": patches, "ok": False, "r1": None, "r2": None,
           "stable": True, "exc": None, "msg": "", "nondet": nondet}
    try:
        if HAVE_ALARM:
            signal.signal(signal.SIGALRM, _timeout)
            signal.setitimer(signal.ITIMER_REAL, %(call_timeout)s)
        with _ctx(patches):
            ns = {"target": target, "mock": mock}
            for line in setup:
                exec(line, ns)
            r1 = eval(call, ns)
            rec["r1"] = repr(r1)[:%(max_chars)d]
            if twice:
                r2 = eval(call, ns)
                rec["r2"] = repr(r2)[:%(max_chars)d]
                norm = lambda s: re.sub(r"0x[0-9a-fA-F]+", "0xADDR", s)
                rec["stable"] = norm(rec["r1"]) == norm(rec["r2"])
        rec["ok"] = True
    except BaseException as exc:
        rec["exc"] = type(exc).__name__
        rec["msg"] = str(exc)[:%(max_chars)d]
        if rec["exc"] == "TimeoutError":
            _DEAD.add(key)
    finally:
        if HAVE_ALARM:
            signal.setitimer(signal.ITIMER_REAL, 0)
    OBS.append(rec)


if target is None:
    OBS.append({"label": "__import__", "ok": False, "exc": "ImportError",
                "msg": IMPORT_ERROR, "setup": [], "call": "", "patches": [],
                "stable": False, "r1": None, "r2": None})
'''


def _probe_source(module, units, calls, seed, stubs):
    body = []
    for call in calls:
        body.append("observe(%r, %r, %r, %r, %r, %r)" % (
            call["label"], call["setup"], call["call"], call["patches"],
            not call["label"].startswith(tuple(
                u["name"] + "." for u in units if u["kind"] == "class")),
            bool(call.get("nondet"))))
    return (_PROBE_HEAD % {"seed": seed, "stubs": stubs, "module": module,
                           "call_timeout": PROBE_CALL_TIMEOUT,
                           "max_chars": MAX_SOURCE_CHARS}
            + "\n".join(body)
            + "\njson.dump(OBS, open(sys.argv[1], 'w'))\n")


def _run_probe(files, module, source, timeout):
    files = dict(files)
    files["_cv_probe.py"] = source
    with tempfile.TemporaryDirectory(prefix="codeverify-probe-") as td:
        _write_tree(td, files)
        out = os.path.join(td, "obs.json")
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run([sys.executable, "_cv_probe.py", out],
                                  cwd=td, capture_output=True, text=True,
                                  timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "observations": [],
                    "detail": "the probe exceeded %ss" % timeout}
        obs = []
        if os.path.exists(out):
            try:
                with open(out, encoding="utf-8") as fh:
                    obs = json.load(fh) or []
            except (OSError, ValueError):
                obs = []
        return {"status": "ok" if proc.returncode == 0 or obs else "error",
                "returncode": proc.returncode,
                "observations": obs,
                "stderr": (proc.stderr or "")[-500:]}


# ---------- test emission ----------

_TEST_HEAD = '''\
"""Generated by codeverify - characterization tests, not a specification.

Every assertion below is a call that was made and a result that was seen,
a doctest the author wrote, or an explicit case from the spec. A call that
was not reproducible is skipped with that reason instead of being pinned
to one of its values.
"""
import os
import random
import sys

import pytest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _stub_missing(names):
    import types

    class _Stub:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return _Stub()

        def __call__(self, *a, **k):
            return _Stub()

        def __getitem__(self, key):
            return _Stub()

        def __iter__(self):
            return iter(())

    for name in names:
        if name in sys.modules:
            continue
        try:
            __import__(name)
        except BaseException:
            mod = types.ModuleType(name)
            mod.__getattr__ = lambda attr: _Stub
            sys.modules[name] = mod


_stub_missing(%(stubs)r)

try:
    import %(module)s as target
    IMPORT_ERROR = None
except BaseException as _exc:
    target = None
    IMPORT_ERROR = "%%s: %%s" %% (type(_exc).__name__, _exc)


@pytest.fixture(autouse=True)
def _codeverify_seed():
    random.seed(%(seed)d)


def _need_target():
    if target is None:
        pytest.skip(IMPORT_ERROR)

'''

_DOCTEST_TEST = '''

def test_%(name)s_doctest():
    _need_target()
    import doctest
    parser = doctest.DocTestParser()
    doc = getattr(target, %(attr)r)
    test = parser.get_doctest(getattr(doc, "__doc__", "") or "",
                             {doc.__name__: doc}, %(attr)r, None, 0)
    runner = doctest.DocTestRunner(verbose=False,
                                  optionflags=doctest.ELLIPSIS)
    result = runner.run(test)
    assert result.failed == 0, "%%d doctest example(s) failed" %% result.failed

'''


def _safe_name(label):
    name = re.sub(r"[^0-9A-Za-z_]+", "_", label).strip("_").lower()
    return name or "case"


def _literal(repr_text):
    try:
        ast.literal_eval(repr_text)
        return True
    except (ValueError, SyntaxError, TypeError, MemoryError,
            RecursionError):
        return False




def _emit_case(obs, index):
    """One test function from one observation, or (None, skip reason)."""
    label = _safe_name(obs.get("label") or "case")
    name = "test_%s_%d" % (label, index)
    if obs.get("label") == "__import__":
        return None, "import failed: %s" % obs.get("msg")
    lines = ["def %s():" % name, "    _need_target()"]
    lines += ["    %s" % s for s in (obs.get("setup") or [])]
    withs = ["with %s:" % p for p in (obs.get("patches") or [])]
    indent = "    "
    if withs:
        lines.append("    with " + ", ".join(
            p[len("with "):-1] for p in withs) + ":")
        indent = "        "
    exc = obs.get("exc")
    call = obs.get("call") or ""
    if exc == "TimeoutError":
        return None, "call timed out - not pinned"
    if exc and exc not in _BUILTIN_EXC and exc not in (
            "ImportError", "NameError", "AttributeError"):
        return None, "raised %s - not a builtin exception" % exc
    if exc:
        lines.append("%swith pytest.raises(Exception) as _exc:" % indent)
        lines.append("%s    %s" % (indent, call))
        lines.append("%sassert type(_exc.value).__name__ == %r"
                     % (indent, exc))
        return "\n".join(lines) + "\n", None
    r1 = obs.get("r1")
    stable = bool(obs.get("stable"))
    if not stable or obs.get("nondet"):
        # Never pin one of the values. Assert the property a random or
        # stateful function still owes: the same seed gives the same answer.
        lines.append("%simport random" % indent)
        lines.append("%srandom.seed(0)" % indent)
        lines.append("%s_first = %s" % (indent, call))
        lines.append("%srandom.seed(0)" % indent)
        lines.append("%s_second = %s" % (indent, call))
        lines.append("%sassert _first == _second, (" % indent)
        lines.append("%s    'same seed, different result: the call depends '"
                     % indent)
        lines.append("%s    'on hidden state')" % indent)
        return "\n".join(lines) + "\n", "not reproducible: emitted a " \
                                       "seeded-reproducibility test"
    if r1 is None:
        return None, "no result recorded"
    if _literal(r1):
        lines.append("%sassert %s == %s" % (indent, call, r1))
    elif ("0x" not in r1 and " at " not in r1
          and len(r1) <= MAX_SOURCE_CHARS):
        lines.append("%sassert repr(%s) == %r" % (indent, call, r1))
    else:
        return None, "result has no stable literal form"
    return "\n".join(lines) + "\n", None


def _spec_cases(spec, module):
    """Explicit cases: dict {fn: [case]}, list of {call, expect/raises}."""
    out = []
    if isinstance(spec, dict):
        for fn, cases in spec.items():
            for case in cases if isinstance(cases, list) else [cases]:
                out.append((fn, case))
    elif isinstance(spec, list):
        for case in spec:
            if isinstance(case, dict) and case.get("call"):
                out.append((None, case))
    return out


def _emit_spec(fn, case, index):
    call = str(case.get("call") or "")
    if not call:
        if fn is None:
            return None
        args = case.get("args") or []
        kwargs = case.get("kwargs") or {}
        call = "target.%s(%s)" % (fn, ", ".join(
            [repr(a) for a in args] +
            ["%s=%r" % (k, v) for k, v in kwargs.items()]))
    elif not call.startswith("target."):
        call = "target." + call
    name = "test_spec_%s_%d" % (_safe_name(fn or "case"), index)
    lines = ["def %s():" % name, "    _need_target()"]
    if case.get("raises"):
        lines.append("    with pytest.raises(%s):" % case["raises"])
        lines.append("        %s" % call)
    else:
        expect = case.get("expect")
        lines.append("    assert %s == %r" % (call, expect))
    return "\n".join(lines) + "\n"


def _stateful_tests(module, units, observations):
    """A sequence of method calls on a fresh object, run twice, same state."""
    out = []
    by_class = {}
    for obs in observations:
        if obs.get("label", "").startswith(("__",)):
            continue
        parts = obs["label"].split(".")
        if len(parts) != 2:
            continue
        cls = parts[0]
        if not obs.get("ok") or not obs.get("setup"):
            continue
        by_class.setdefault(cls, []).append(obs)
    for cls, obs_list in sorted(by_class.items()):
        if len(obs_list) < 2:
            continue
        steps = []
        for obs in obs_list[:3]:
            steps.append("    _r = %s" % obs["call"])
        body = ["def test_%s_stateful():" % _safe_name(cls)]
        body.append("    _need_target()")
        body.append("    obj = target.%s()" % cls)
        body += steps
        body.append("    _state1 = repr(sorted(vars(obj).items()))")
        body.append("    obj = target.%s()" % cls)
        body += steps
        body.append("    _state2 = repr(sorted(vars(obj).items()))")
        body.append("    assert _state1 == _state2")
        out.append("\n".join(body) + "\n")
    return out


def generate_tests(files, spec=None, seed=0, max_tests=MAX_TESTS,
                   timeout=30):
    """Synthesize a pytest file for the most testable module in `files`.

    Returns {"module", "tests", "units", "counts", "skipped", "flaky",
    "probe"} where `tests` is {relpath: source}.
    """
    files = _norm_files(files)
    module_rel = pick_module(files)
    if module_rel is None:
        return {"module": None, "tests": {}, "units": [], "counts": {},
                "skipped": [], "flaky": [],
                "probe": {"status": "na", "detail": "no python module"}}
    module = _module_name(module_rel)
    code = files[module_rel]
    try:
        units = discover_units(code)
    except (SyntaxError, ValueError) as exc:
        return {"module": module, "tests": {}, "units": [], "counts": {},
                "skipped": [], "flaky": [],
                "probe": {"status": "na",
                          "detail": "does not parse: %s" % exc}}
    rng = random.Random(seed)
    calls = []
    for unit in units:
        calls += _calls_for(unit, rng)
    stubs = sorted({n for rel, text in files.items()
                    for n in _top_imports(text)
                    if n not in sys.stdlib_module_names
                    and n not in {_module_name(r).split(".")[0]
                                  for r in files if r.endswith(".py")}})
    probe = _run_probe(files, module, _probe_source(
        module, units, calls, seed, stubs), timeout=timeout)
    observations = probe.get("observations") or []

    chunks = [_TEST_HEAD % {"stubs": stubs, "module": module, "seed": seed}]
    counts = {"cases": 0, "pinned": 0, "raises": 0, "doctest": 0,
              "spec": 0, "stateful": 0, "repro": 0}
    skipped, flaky = [], []
    for unit in units:
        if unit["doctests"]:
            attr = unit["name"]
            chunks.append(_DOCTEST_TEST % {"name": _safe_name(attr),
                                           "attr": attr})
            counts["doctest"] += 1
    index = 0
    for obs in observations:
        if counts["cases"] >= max_tests:
            break
        if obs.get("label") == "__import__":
            skipped.append({"label": "__import__", "reason": obs.get("msg")})
            continue
        text, reason = _emit_case(obs, index)
        index += 1
        if text is None:
            if reason and "not reproducible" in reason:
                flaky.append({"label": obs.get("label"), "reason": reason})
            elif reason:
                skipped.append({"label": obs.get("label"), "reason": reason})
            continue
        chunks.append("\n" + text)
        counts["cases"] += 1
        if obs.get("exc"):
            counts["raises"] += 1
        elif not obs.get("stable") or obs.get("nondet"):
            counts["repro"] += 1
            flaky.append({"label": obs.get("label"),
                          "reason": "not pinned; a seeded-reproducibility "
                                    "test was emitted instead"})
        else:
            counts["pinned"] += 1
    for i, (fn, case) in enumerate(_spec_cases(spec, module)):
        text = _emit_spec(fn, case, i)
        if text:
            chunks.append("\n" + text)
            counts["spec"] += 1
    for text in _stateful_tests(module, units, observations):
        chunks.append("\n" + text)
        counts["stateful"] += 1
    tests = {"test_codeverify_generated.py": "".join(chunks)}
    return {"module": module, "tests": tests, "units": units,
            "counts": counts, "skipped": skipped, "flaky": flaky,
            "probe": {"status": probe.get("status"),
                      "observations": len(observations),
                      "stderr": probe.get("stderr", "")}}


# ---------- pytest runner and result parsing ----------

def run_tests(files, tests, timeout=DEFAULT_TIMEOUT, env=None, quiet=True):
    """Materialize the tree, run pytest with JUnit XML, parse the cases."""
    files = _norm_files(files)
    tests = _norm_files(tests, default_name="test_generated.py")
    with tempfile.TemporaryDirectory(prefix="codeverify-run-") as td:
        _write_tree(td, files)
        _write_tree(td, tests)
        xml = os.path.join(td, "junit.xml")
        cmd = [sys.executable, "-m", "pytest", "-q",
               "--junitxml=" + xml, "-p", "no:cacheprovider"]
        cmd += sorted(tests)
        e = dict(os.environ)
        e["PYTHONDONTWRITEBYTECODE"] = "1"
        if quiet:
            e["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        if env:
            e.update(env)
        started = time.perf_counter()
        try:
            proc = subprocess.run(cmd, cwd=td, capture_output=True, text=True,
                                  timeout=timeout, env=e)
        except subprocess.TimeoutExpired as exc:
            return {"status": "timeout", "ok": False, "returncode": None,
                    "duration_s": round(time.perf_counter() - started, 3),
                    "cases": [], "total": 0, "passed": 0, "failed": 0,
                    "errors": 0, "skipped": 0,
                    "detail": "pytest exceeded %ss" % timeout,
                    "stdout_tail": (exc.stdout or "")[-400:]
                    if isinstance(exc.stdout, str) else ""}
        duration = round(time.perf_counter() - started, 3)
        out = _parse_junit(xml)
        out.update(status="ok", returncode=proc.returncode,
                   duration_s=duration,
                   stdout_tail=(proc.stdout or "")[-800:],
                   stderr_tail=(proc.stderr or "")[-400:])
        out["ok"] = bool(proc.returncode == 0 and out["failed"] == 0
                         and out["errors"] == 0 and out["total"] > 0)
        return out


def _parse_junit(path):
    out = {"cases": [], "total": 0, "passed": 0, "failed": 0,
           "errors": 0, "skipped": 0}
    if not os.path.exists(path):
        return out
    try:
        root = ElementTree.parse(path).getroot()
    except (ElementTree.ParseError, OSError):
        return out
    for case in root.iter("testcase"):
        name = case.get("name") or ""
        klass = case.get("classname") or ""
        rec = {"name": name, "classname": klass,
               "time": float(case.get("time") or 0.0), "outcome": "passed",
               "message": "", "text": ""}
        fail = case.find("failure")
        err = case.find("error")
        skip = case.find("skipped")
        if fail is not None:
            rec["outcome"] = "failed"
            rec["message"] = (fail.get("message") or "")[:400]
            rec["text"] = (fail.text or "")[:2000]
        elif err is not None:
            rec["outcome"] = "error"
            rec["message"] = (err.get("message") or "")[:400]
            rec["text"] = (err.text or "")[:2000]
        elif skip is not None:
            rec["outcome"] = "skipped"
            rec["message"] = (skip.get("message") or "")[:200]
        out["cases"].append(rec)
        out["total"] += 1
        out[{"passed": "passed", "failed": "failed", "error": "errors",
             "skipped": "skipped"}[rec["outcome"]]] += 1
    return out


def classify(result):
    """Turn failed cases into diagnoses with a kind, a place and a hint."""
    out = []
    for case in (result or {}).get("cases") or []:
        if case.get("outcome") not in ("failed", "error"):
            continue
        blob = (case.get("message") or "") + "\n" + (case.get("text") or "")
        kind = "error"
        exc = ""
        m = re.search(r"^E\s+([A-Za-z_][\w.]*?)(?::|\()", blob, re.M)
        if m:
            exc = m.group(1).split(".")[-1]
        if not exc:
            m = re.search(r"([A-Za-z_][\w.]*(?:Error|Exception|Exit|"
                          r"Interrupt))(?::|$)", blob, re.M)
            if m:
                exc = m.group(1).split(".")[-1]
        if "DID NOT RAISE" in blob:
            kind = "no_raise"
        elif "AssertionError" in blob or re.search(r"^E\s+assert", blob,
                                                  re.M):
            kind = "assertion"
        elif exc in ("ImportError", "ModuleNotFoundError"):
            kind = "import"
        elif exc in ("SyntaxError", "IndentationError"):
            kind = "syntax"
        elif exc:
            kind = "exception"
        elif case.get("outcome") == "error":
            kind = "collection"
        test_line = None
        m = re.search(r"test_codeverify_generated\.py:(\d+)", blob)
        if m:
            test_line = int(m.group(1))
        src_line = None
        m = re.search(r"([\w./-]+\.py):(\d+): in ", blob)
        if m and not m.group(1).endswith("test_codeverify_generated.py"):
            src_line = {"file": m.group(1), "line": int(m.group(2))}
        detail = ""
        m = re.search(r"^E\s+(.+)$", blob, re.M)
        if m:
            detail = m.group(1)[:300]
        out.append({
            "test": case.get("name"), "kind": kind, "exception": exc,
            "test_line": test_line, "source": src_line, "detail": detail,
            "hint": _HINTS.get(kind, "") if exc not in _HINTS else _HINTS[exc],
        })
    return out


_HINTS = {
    "assertion": "the observed behaviour differs from the recorded one: "
                 "either the code changed or the recorded call was "
                 "environment-dependent",
    "exception": "the call raised where the recorded call returned",
    "no_raise": "the call returned where a refusal was recorded",
    "import": "the module or a dependency could not be imported; this is "
              "an environment fact before it is a code fact",
    "syntax": "the code does not parse under this interpreter",
    "collection": "pytest could not collect the test file; read the error "
                  "text for the import that failed",
    "timeout": "the run exceeded its timeout: a loop, a wait or a network "
               "call that the mocks did not cover",
    "flaky": "the same call returned different values in one process - do "
             "not pin it, investigate the source of the difference",
    "TypeError": "argument shape or type changed; check the signature the "
                 "call was generated from",
    "AttributeError": "an attribute the recorded call used no longer exists",
    "IndexError": "an input the code accepted before is now out of range",
    "KeyError": "a key the code accepted before is now missing",
    "ZeroDivisionError": "a boundary input (usually 0) reached a division",
}


# ---------- coverage, stdlib only ----------

_COV_RUNNER = '''\
import json
import os
import sys

sys.path.insert(0, os.getcwd())
hits = {}


def tracer(frame, event, arg):
    if event == "line":
        hits.setdefault(frame.f_code.co_filename, set()).add(frame.f_lineno)
    return tracer


import pytest
sys.settrace(tracer)
try:
    rc = pytest.main(["-q", "-p", "no:cacheprovider"] + sys.argv[2:])
finally:
    sys.settrace(None)
with open(sys.argv[1], "w") as fh:
    json.dump({k: sorted(v) for k, v in hits.items()}, fh)
raise SystemExit(rc)
'''


def _executable_lines(code):
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return set()
    lines = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        if (isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            continue
        lines.add(node.lineno)
    return lines


def measure_coverage(files, tests, timeout=DEFAULT_TIMEOUT):
    """Line coverage of the tree's own modules by the tests, via settrace."""
    files = _norm_files(files)
    tests = _norm_files(tests, default_name="test_generated.py")
    with tempfile.TemporaryDirectory(prefix="codeverify-cov-") as td:
        _write_tree(td, files)
        _write_tree(td, tests)
        runner = os.path.join(td, "_cv_cov.py")
        with open(runner, "w", encoding="utf-8") as fh:
            fh.write(_COV_RUNNER)
        hits_path = os.path.join(td, "hits.json")
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        try:
            proc = subprocess.run(
                [sys.executable, "_cv_cov.py", hits_path] + sorted(tests),
                cwd=td, capture_output=True, text=True, timeout=timeout,
                env=env)
        except subprocess.TimeoutExpired:
            return {"ok": False, "status": "timeout", "percent": None,
                    "detail": "coverage run exceeded %ss" % timeout}
        if not os.path.exists(hits_path):
            return {"ok": False, "status": "na", "percent": None,
                    "detail": "coverage runner wrote no hits: %s"
                              % (proc.stderr or "")[-300:]}
        try:
            with open(hits_path, encoding="utf-8") as fh:
                hits = json.load(fh)
        except (OSError, ValueError) as exc:
            return {"ok": False, "status": "na", "percent": None,
                    "detail": "unreadable hits: %s" % exc}
        real_td = os.path.realpath(td)
        modules, covered_all, total_all = {}, 0, 0
        for rel, code in sorted(files.items()):
            if not rel.endswith(".py"):
                continue
            abs_path = os.path.realpath(os.path.join(td, rel))
            executed = set()
            for name, lines in hits.items():
                try:
                    same = os.path.realpath(name) == abs_path
                except OSError:
                    same = False
                if same:
                    executed |= set(lines)
            executable = _executable_lines(code)
            covered = len(executable & executed)
            total = len(executable)
            modules[rel] = {
                "covered": covered, "executable": total,
                "percent": (round(100.0 * covered / total, 1)
                            if total else None),
                "missed_lines": sorted(executable - executed)[:40],
            }
            covered_all += covered
            total_all += total
        return {"ok": bool(total_all), "status": "ok",
                "percent": (round(100.0 * covered_all / total_all, 1)
                            if total_all else None),
                "covered": covered_all, "executable": total_all,
                "modules": modules, "root": real_td}


# ---------- mutation testing ----------

def _mutate(node):
    """Apply one mutation in place; return a label or None."""
    if isinstance(node, ast.Compare) and node.ops:
        swap = {ast.Lt: ast.LtE(), ast.LtE: ast.Lt(), ast.Gt: ast.GtE(),
                ast.GtE: ast.Gt(), ast.Eq: ast.NotEq(),
                ast.NotEq: ast.Eq(), ast.In: ast.NotIn(),
                ast.NotIn: ast.In(), ast.Is: ast.IsNot(),
                ast.IsNot: ast.Is}
        op = node.ops[0]
        for old, new in swap.items():
            if isinstance(op, old):
                node.ops[0] = new
                return "compare:%s->%s" % (type(op).__name__,
                                          type(new).__name__)
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            node.op = ast.Or()
            return "bool:and->or"
        if isinstance(node.op, ast.Or):
            node.op = ast.And()
            return "bool:or->and"
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            node.op = ast.Sub()
            return "binop:+->-"
        if isinstance(node.op, ast.Sub):
            node.op = ast.Add()
            return "binop:-->+"
        if isinstance(node.op, ast.Mult):
            node.op = ast.Div()
            return "binop:*->/"
    if isinstance(node, ast.Constant):
        val = node.value
        if isinstance(val, bool):
            node.value = not val
            return "const:bool"
        if isinstance(val, int):
            node.value = val + 1
            return "const:int+1"
        if isinstance(val, float):
            node.value = val + 1.0
            return "const:float+1"
        if isinstance(val, str) and val:
            node.value = val + "X"
            return "const:str+X"
    return None


def _mutant_candidates(code):
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return []
    out = []
    for i, node in enumerate(ast.walk(tree)):
        trial = copy.deepcopy(node)
        label = _mutate(trial)
        if label:
            out.append({"index": i, "line": getattr(node, "lineno", 0),
                        "kind": label})
    return out


def generate_mutants(code, limit=MAX_MUTANTS):
    """Apply up to `limit` single-point mutations, one per source region."""
    candidates = _mutant_candidates(code)
    picked, seen_lines = [], set()
    for cand in candidates:
        if cand["line"] in seen_lines and len(picked) < limit:
            continue
        picked.append(cand)
        seen_lines.add(cand["line"])
        if len(picked) >= limit:
            break
    mutants = []
    for n, cand in enumerate(picked):
        tree = ast.parse(code)
        nodes = list(ast.walk(tree))
        label = _mutate(nodes[cand["index"]])
        if not label:
            continue
        try:
            source = ast.unparse(tree) + "\n"
        except Exception:
            _fell_back()
            continue
        if source == code:
            continue
        mutants.append({"id": "m%d" % n, "line": cand["line"],
                        "kind": label, "code": source})
    return mutants


def mutation_testing(files, tests, limit=MAX_MUTANTS, timeout=MUTANT_TIMEOUT):
    """Kill count of the suite over single-point mutants of the module."""
    files = _norm_files(files)
    tests = _norm_files(tests, default_name="test_generated.py")
    module_rel = pick_module(files)
    if module_rel is None:
        return {"ok": False, "status": "na", "score": None,
                "detail": "no module to mutate"}
    mutants = generate_mutants(files[module_rel], limit=limit)
    if not mutants:
        return {"ok": False, "status": "na", "score": None,
                "detail": "no mutants could be generated"}
    killed, survived, timed_out, errored, rows = 0, 0, 0, 0, []
    for mutant in mutants:
        tree = dict(files)
        tree[module_rel] = mutant["code"]
        res = run_tests(tree, tests, timeout=timeout)
        if res.get("status") == "timeout":
            outcome = "timeout"
            timed_out += 1
        elif res.get("ok"):
            outcome = "survived"
            survived += 1
        elif res.get("returncode") is None:
            outcome = "error"
            errored += 1
        else:
            outcome = "killed"
            killed += 1
        rows.append({"id": mutant["id"], "line": mutant["line"],
                     "kind": mutant["kind"], "outcome": outcome})
    denom = killed + survived
    return {"ok": denom > 0,
            "status": "ok" if denom else "na",
            "score": round(killed / denom, 3) if denom else None,
            "killed": killed, "survived": survived,
            "timeout": timed_out, "error": errored,
            "mutants": rows,
            "surviving": [r for r in rows if r["outcome"] == "survived"]}


# ---------- regression tests and patch verification ----------

def _filter_tests(tests, keep):
    """Keep only named test functions (plus imports, fixtures, helpers)."""
    out = {}
    for rel, source in tests.items():
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            out[rel] = source
            continue
        body = []
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                body.append(node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                body.append(node)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decorated = any(
                    "fixture" in ast.unparse(d) for d in node.decorator_list)
                if node.name in keep or decorated or \
                        node.name.startswith("_"):
                    body.append(node)
        new = ast.Module(body=body, type_ignores=[])
        try:
            text = ast.unparse(new) + "\n"
        except Exception:
            _fell_back()
            text = source
        out[rel] = text
    return out


def _case_names(result):
    return {c["name"] for c in (result or {}).get("cases") or []
            if c.get("outcome") == "passed"}


def _case_failures(result):
    return {c["name"] for c in (result or {}).get("cases") or []
            if c.get("outcome") in ("failed", "error")}


def regression_tests(old_files, new_files, seed=0, timeout=DEFAULT_TIMEOUT):
    """Generated tests that fail on the old code and pass on the new code."""
    old_files = _norm_files(old_files)
    new_files = _norm_files(new_files)
    gen = generate_tests(new_files, seed=seed, timeout=timeout)
    tests = gen.get("tests") or {}
    if not tests:
        return {"ok": False, "status": "na", "kept": [], "dropped": [],
                "detail": "no tests generated for the new code"}
    old_run = run_tests(old_files, tests, timeout=timeout)
    new_run = run_tests(new_files, tests, timeout=timeout)
    failing_old = _case_failures(old_run)
    passing_new = _case_names(new_run)
    kept = sorted(failing_old & passing_new)
    dropped = sorted(set(_case_names(old_run) | failing_old) - set(kept))
    filtered = _filter_tests(tests, set(kept)) if kept else {}
    return {"ok": bool(kept), "status": "ok" if kept else "weak",
            "kept": kept, "dropped": dropped, "tests": filtered,
            "old_run": {"ok": old_run.get("ok"),
                        "failed": old_run.get("failed"),
                        "total": old_run.get("total")},
            "new_run": {"ok": new_run.get("ok"),
                        "failed": new_run.get("failed"),
                        "total": new_run.get("total")},
            "detail": "" if kept else "the generated tests do not tell the "
                                     "old code from the new one"}


def verify_patch(old_files, new_files, hidden_tests=None, seed=0,
                 timeout=DEFAULT_TIMEOUT):
    """Judge an edit: self-consistent, behaviour change, hidden-style tests.

    `hidden_tests` is a test tree (the same shape as `tests` in run_tests)
    held outside the code under test. Verdict:
      accept  the patch passes its own characterization tests and the hidden
              tests pass on it
      reject  the hidden tests fail on the patch (or the patch cannot even
              pass tests generated from itself)
      weak    the hidden tests pass on the OLD code too, so they do not
              distinguish the patch from what it replaced
      na      nothing could be measured
    """
    old_files = _norm_files(old_files)
    new_files = _norm_files(new_files)
    hidden = _norm_files(hidden_tests) if hidden_tests else {}
    gen_new = generate_tests(new_files, seed=seed, timeout=timeout)
    gen_old = generate_tests(old_files, seed=seed, timeout=timeout)
    tests_new = gen_new.get("tests") or {}
    tests_old = gen_old.get("tests") or {}
    self_run = run_tests(new_files, tests_new, timeout=timeout) \
        if tests_new else {}
    old_suite_on_new = run_tests(new_files, tests_old, timeout=timeout) \
        if tests_old else {}
    hidden_new = run_tests(new_files, hidden, timeout=timeout) if hidden \
        else {}
    hidden_old = run_tests(old_files, hidden, timeout=timeout) if hidden \
        else {}
    changed = sorted(_case_failures(old_suite_on_new))
    if hidden:
        if not hidden_new.get("ok"):
            verdict = "reject"
        elif hidden_old.get("ok"):
            verdict = "weak"
        else:
            verdict = "accept"
    elif tests_new:
        verdict = "accept" if self_run.get("ok") else "reject"
    else:
        verdict = "na"
    return {
        "ok": verdict == "accept",
        "verdict": verdict,
        "behavior_changed": bool(changed),
        "changed_tests": changed[:20],
        "self": _brief(self_run),
        "hidden_on_new": _brief(hidden_new),
        "hidden_on_old": _brief(hidden_old),
        "old_suite_on_new": _brief(old_suite_on_new),
        "generated": {"new": gen_new.get("counts"),
                      "old": gen_old.get("counts")},
    }


def _brief(run):
    if not run:
        return "na"
    if run.get("status") == "timeout":
        return {"ok": False, "status": "timeout"}
    return {"ok": run.get("ok"), "total": run.get("total"),
            "passed": run.get("passed"), "failed": run.get("failed"),
            "errors": run.get("errors"),
            "duration_s": run.get("duration_s")}


# ---------- high-level verification ----------

def verify_code(files, spec=None, tests=None, seed=0, coverage=True,
                mutation=0, timeout=DEFAULT_TIMEOUT, repeat=1):
    """Generate (or take) tests, run them, and measure what they establish.

    `mutation` is the number of mutants to try (0 = skip); a full run costs
    one pytest process per mutant, so the caller chooses the budget.
    `repeat` > 1 reruns the suite and marks cases whose outcome changed as
    flaky. Returns a JSON-ready dict with a verdict and per-phase latency.
    """
    started = time.perf_counter()
    deadline = started + max(1.0, float(timeout))

    def left():
        return max(1.0, deadline - time.perf_counter())

    files = _norm_files(files)
    out = {"ok": False, "verdict": "na", "module": None,
           "generated": None, "run": None, "coverage": "na",
           "mutation": "na", "diagnoses": [], "flaky": [],
           "latency_ms": {}}
    if tests is None:
        t0 = time.perf_counter()
        gen = generate_tests(files, spec=spec, seed=seed, timeout=timeout)
        out["latency_ms"]["generate"] = int(
            (time.perf_counter() - t0) * 1000)
        out["generated"] = {"module": gen.get("module"),
                            "counts": gen.get("counts"),
                            "skipped": gen.get("skipped", [])[:10],
                            "flaky": gen.get("flaky", [])[:10],
                            "probe": gen.get("probe")}
        out["module"] = gen.get("module")
        tests = gen.get("tests") or {}
        if not tests:
            out["detail"] = "no tests could be generated"
            out["latency_ms"]["total"] = int(
                (time.perf_counter() - started) * 1000)
            return out
    else:
        tests = _norm_files(tests, default_name="test_generated.py")
    t0 = time.perf_counter()
    run = run_tests(files, tests, timeout=left())
    out["latency_ms"]["run"] = int((time.perf_counter() - t0) * 1000)
    out["run"] = _brief(run)
    out["run"]["cases"] = [
        {"name": c["name"], "outcome": c["outcome"]}
        for c in (run.get("cases") or [])[:40]]
    out["diagnoses"] = classify(run)
    if repeat > 1:
        again = run_tests(files, tests, timeout=left())
        first = {c["name"]: c["outcome"] for c in run.get("cases") or []}
        second = {c["name"]: c["outcome"] for c in again.get("cases") or []}
        out["flaky"] = sorted(
            n for n in set(first) & set(second) if first[n] != second[n])
    if coverage:
        t0 = time.perf_counter()
        cov = measure_coverage(files, tests, timeout=left())
        out["latency_ms"]["coverage"] = int(
            (time.perf_counter() - t0) * 1000)
        out["coverage"] = ({"status": cov.get("status"),
                            "percent": cov.get("percent"),
                            "covered": cov.get("covered"),
                            "executable": cov.get("executable")}
                           if cov.get("status") == "ok" else
                           {"status": cov.get("status"), "percent": None,
                            "detail": cov.get("detail")})
    if mutation and int(mutation) > 0:
        t0 = time.perf_counter()
        budget = left()
        want = min(int(mutation), MAX_MUTANTS)
        # the whole call stays inside the timeout the caller named: with
        # little budget left, fewer mutants run, each with a smaller slice
        want = max(1, min(want, int(budget // 5)))
        per_mutant = max(5.0, min(MUTANT_TIMEOUT, budget / want))
        mut = mutation_testing(files, tests, limit=want,
                               timeout=per_mutant)
        out["latency_ms"]["mutation"] = int(
            (time.perf_counter() - t0) * 1000)
        out["mutation"] = {k: mut.get(k) for k in
                           ("status", "score", "killed", "survived",
                            "timeout", "error")}
        out["mutation"]["surviving"] = mut.get("surviving", [])[:10]
    ok = bool(run.get("ok"))
    weak = False
    if isinstance(out["mutation"], dict) and out["mutation"].get("score") \
            is not None and out["mutation"]["score"] < 0.5:
        weak = True
    if isinstance(out["coverage"], dict) and \
            out["coverage"].get("percent") is not None and \
            out["coverage"]["percent"] < 50:
        weak = True
    out["ok"] = ok
    out["verdict"] = ("pass" if ok and not weak else
                      "weak" if ok else "fail")
    out["latency_ms"]["total"] = int(
        (time.perf_counter() - started) * 1000)
    return out
