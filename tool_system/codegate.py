"""codegate: the deterministic verification ladder for generated code.

The rustc analogy: rustc never improves your code, it *refuses what it
cannot prove* and names the error with a line number. This gate is the
same contract for the copy+rename layers:

  L1 parse      ast.parse (python) / node --check (plain js). Syntax only.
  L2 undefined  pyflakes: undefined names, unused imports, redefinitions.
                na when pyflakes is not available - never faked.
  L3 import     tree-level import smoke: subprocess python imports the
                entry module (module-level execution catches missing
                siblings, broken rename maps, ImportError, top NameError).
                Meaningful only for the unit you will actually run (the
                'crate'), not for isolated component files.
  L4 entry      from <pkg>.<main> import <app>: the app object exists.

Design rules:
  - diagnosis, not repair: the gate never edits code and never invents
    imports; failing layers are reported with the tool's own message.
  - display-only doctrine unchanged: the model still emits the output, but
    marks it gate-failed instead of gate-clean so nothing broken is
    silently trusted.
  - every layer degrades to 'na' honestly when its tool is missing.

Environment:
  REBAR_VERIFY_PYTHON  interpreter that has the target's dependencies
                      installed (used for L2/L3/L4). Unset -> those
                      layers are 'na'.
  REBAR_ENTRY          'app.main:app' style entry for L4 (default none).
"""
from core_py.loud import fell_back as _fell_back
import ast
import re
import os
import shutil
import subprocess
import tempfile

_CACHE = {}


def _interp():
    return os.environ.get("REBAR_VERIFY_PYTHON") or ""


def _pyflakes_cmd():
    """[cmd, ...] that runs pyflakes on a file, or None."""
    if "pf" in _CACHE:
        return _CACHE["pf"]
    cmd = None
    interp = _interp()
    if interp:
        try:
            r = subprocess.run([interp, "-c", "import pyflakes"],
                               capture_output=True, timeout=20)
            if r.returncode == 0:
                cmd = [interp, "-m", "pyflakes"]
        except Exception:
            _fell_back()
            cmd = None
    if cmd is None:
        for exe in ("pyflakes", "python3 -m pyflakes"):
            parts = exe.split()
            if shutil.which(parts[0]):
                rc, _ = _run(parts + ["--help"], timeout=20)
                if rc == 0:
                    cmd = parts
                    break
    _CACHE["pf"] = cmd
    return cmd


def _run(cmd, cwd=None, timeout=60):
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).decode("utf-8",
                                                          "replace").strip()
    except Exception as e:
        _fell_back()
        return 127, str(e)[:200]


def verify_python(code):
    """L1+L2 for one python source. Returns {'parse','undefined','errors'}."""
    out = {"parse": None, "undefined": None, "errors": []}
    try:
        ast.parse(code)
        out["parse"] = True
    except SyntaxError as e:
        out["parse"] = False
        out["errors"].append("parse: line %s: %s" % (e.lineno, e.msg))
        return out
    pf = _pyflakes_cmd()
    if pf is None:
        out["undefined"] = "na"
        return out
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                     encoding="utf-8") as fh:
        fh.write(code)
        path = fh.name
    try:
        rc, txt = _run(pf + [path])
        out["undefined"] = (rc == 0)
        if rc != 0:
            out["errors"] += ["pyflakes: " + l_
                              for l_ in txt.splitlines()[:8]]
    finally:
        os.unlink(path)
    return out


def verify_js(code):
    """L1 for plain js via node --check; na when node is missing."""
    if not shutil.which("node"):
        return {"parse": "na", "errors": []}
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False,
                                     encoding="utf-8") as fh:
        fh.write(code)
        path = fh.name
    try:
        rc, txt = _run(["node", "--check", path])
        return {"parse": (rc == 0),
                "errors": [] if rc == 0 else [txt.splitlines()[0]][:1]}
    except Exception as e:
        _fell_back()
        return {"parse": None, "errors": [str(e)[:120]]}
    finally:
        os.unlink(path)


def verify_code(code, target="", timeout=60):
    """L1 for any language code_lang knows; na when no engine exists.

    Returns {'lang', 'parse' (True/False/'na'), 'errors': [text], 'engine'}.
    The messages carry the tool's own line numbers.
    """
    import code_lang
    res = code_lang.check(code, target, timeout=timeout)
    errors = []
    for e in res["errors"]:
        where = "line %s: " % e["line"] if e["line"] else ""
        errors.append("%s: %s%s" % (res["lang"], where, e["message"]))
    return {"lang": res["lang"], "parse": res["parse"],
            "errors": errors[:8], "engine": res["engine"]}


def verify_tree(files, entry=None):
    """L2 per python file + L3/L4 for the whole tree (the runnable unit).

    files: {relpath: code}. Returns {'undefined_ok', 'undefined_bad',
    'import_smoke', 'entry', 'errors'} with 'na' wherever the tool or the
    unit does not apply.
    """
    res = {"undefined_ok": 0, "undefined_bad": 0, "import_smoke": "na",
           "entry": "na", "errors": []}
    with tempfile.TemporaryDirectory() as td:
        for rel, code in files.items():
            norm = os.path.normpath(rel)
            if os.path.isabs(norm) or norm == ".." \
                    or norm.startswith(".." + os.sep):
                res["errors"].append("%s: path escapes the sandbox" % rel)
                continue
            p = os.path.join(td, norm)
            if os.path.commonpath([td, p]) != td:
                res["errors"].append("%s: path escapes the sandbox" % rel)
                continue
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(code)
        multi = {}
        for rel in sorted(files):
            if rel.endswith(".py"):
                continue
            if len(multi) >= 200:
                break
            v = verify_code(files[rel], rel)
            multi[rel] = v["parse"]
        res["multi_ok"] = sum(1 for v in multi.values() if v is True)
        res["multi_bad"] = sorted(r for r, v in multi.items() if v is False)
        res["multi_na"] = sum(1 for v in multi.values() if v == "na")
        for rel in sorted(files):
            if not rel.endswith(".py"):
                continue
            v = verify_python(files[rel])
            if v["undefined"] is True:
                res["undefined_ok"] += 1
            elif v["undefined"] is False:
                res["undefined_bad"] += 1
                res["errors"] += ["%s: %s" % (rel, e)
                                  for e in v["errors"][:2]]
        interp = _interp()
        if interp and entry:
            # sys.path[0] is '' for -c, so cwd=td makes the tree importable
            rc, txt = _run([interp, "-c",
                            "import importlib; importlib.import_module(%r)"
                            % entry.split(":")[0].replace("/", ".")],
                           cwd=td, timeout=90)
            res["import_smoke"] = (rc == 0)
            if rc != 0:
                res["errors"].append("import smoke: " + txt[-300:])
            mod, _, attr = entry.partition(":")
            mod = mod.replace("/", ".")
            attr = attr or "app"
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", mod) \
                    or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", attr):
                res["errors"].append("entry: malformed module/attr %r" % entry)
                return res
            rc2, txt2 = _run([interp, "-c",
                              "import importlib; m = importlib.import_module(%r); getattr(m, %r)"
                              % (mod, attr)],
                             cwd=td, timeout=90)
            res["entry"] = (rc2 == 0)
            if rc2 != 0:
                res["errors"].append("entry: " + txt2[-300:])
    return res
