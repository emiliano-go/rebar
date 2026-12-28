"""rebar_code: deterministic code handlers built on copy and substitute.

Four additions, all deterministic, all doctrine-compliant (copy+substitute
only; findings are engine-emitted, never model prose; every layer degrades
to 'na' honestly):

1. shape_fp      canonical structural fingerprint: two files match when
                 their ASTs agree modulo identifiers/strings/constants
                 (the adaptation-threshold doctrine, operationalized).
                 Python via ast (stdlib); js/ts/tsx/jsx via a token-kind
                 sequence (comby's structural idea without a parser).
2. rank_templates deterministic template ranking for ambiguous template
                 pools: exact-name > stem > derivation coherence with the
                 requested new name > shape-family size (clone families are
                 the idiomatic pick) > path proximity. Measured A/B before
                 wiring: adopt only if it beats sorted(pool)[0] on the
                 leave-one-out bench.
3. review         the review handler: 'review <file>' runs the stdlib-only
                 static engine (code_review: security, correctness,
                 resources, concurrency, dead code, style and test rules)
                 plus ruff + pyflakes + node --check + structural AST checks
                 (long functions, deep nesting, duplicate function shapes,
                 mutable defaults) and returns grounded findings with line
                 numbers. A .diff/.patch target is reviewed only on its
                 added lines, and an inline snippet that parses is reviewed
                 too. Ranking is deterministic severity; no comment is ever
                 generated - the engine's message is the whole message.
4. verify_tests   L5 for the gate ladder: run the tree's own pytest suite
                 in a materialized copy. 'na' when pytest or the tests are
                 missing; bounded timeout.

scaffold_cegis wraps skeleton.scaffold with the CEGIS loop: when the tree
gate fails and its error names a renamed token, the offending segment is
dropped and the scaffold re-verified - each iteration removes at least one
segment, so the loop terminates (finite segment space, CEGIS 1407.5397).
Every drop is recorded in the ledger; nothing is repaired silently.
"""
from core_py.loud import fell_back as _fell_back
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

# The command grammar lives in the system layer, shared with the gates:
# recognition must never depend on this compatibility copy.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from core_py.code_commands import (OUTLINE_RE, REVIEW_RE,  # noqa: E402
                                   REVIEW_WHOLE, CODE_PAYLOAD_RE)

REVIEW_MAX_FINDINGS = 25
TESTS_TIMEOUT = 120
#: Files a diff review may open before it stops and says how much it read.
REVIEW_DIFF_MAX_FILES = 400

# ---------- 1. canonical shape ----------

def shape_fp(code, ext):
    """Canonical structural fingerprint, or None when unparseable.

    One implementation for every language lives in code_lang: Python keeps
    the exact AST normalisation, the others use a token-kind sequence over
    masked source (keywords stay, names/strings/numbers collapse).
    """
    import code_lang
    return code_lang.shape_fp(code, ext)


def file_shape(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return shape_fp(f.read(), os.path.splitext(path)[1])
    except OSError:
        return None


def family_sizes(files):
    """{shape_fp: family size} over the archive - the deterministic analog
    of structure-based clustering: a shape many files share is an idiom."""
    fam = {}
    for f in files:
        fp = file_shape(f)
        if fp:
            fam[fp] = fam.get(fp, 0) + 1
    return fam


def _near_clone_findings(path, files, threshold=0.75, min_tokens=30,
                         limit=3):
    """Advisory cross-file near-clone findings from structural 3-grams.

    Shape tokens collapse identifiers, strings and numeric constants, so a
    renamed or constant-mutated copy keeps the same token sequence.  The
    report is advisory: it never blocks a review or rewrites code.
    """
    if not files:
        return []
    import code_lang

    lang = code_lang.lang_of(path)
    if lang == "unknown":
        return []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            kinds = code_lang._shape_tokens(fh.read(), lang)
    except OSError:
        return []
    if len(kinds) < min_tokens:
        return []

    def grams(seq):
        return {tuple(seq[i:i + 3]) for i in range(len(seq) - 2)}

    mine = grams(kinds)
    if not mine:
        return []
    target = os.path.abspath(path)
    matches = []
    for other in files[:500]:
        try:
            if os.path.abspath(other) == target:
                continue
            if code_lang.lang_of(other) != lang:
                continue
            with open(other, "r", encoding="utf-8", errors="replace") as fh:
                theirs_seq = code_lang._shape_tokens(fh.read(), lang)
        except OSError:
            continue
        if len(theirs_seq) < min_tokens:
            continue
        theirs = grams(theirs_seq)
        if not theirs:
            continue
        inter = len(mine & theirs)
        union = len(mine | theirs) or 1
        score = inter / union
        if score >= threshold:
            matches.append((score, other))
    matches.sort(key=lambda item: (-item[0], item[1]))
    return [{
        "engine": "structure",
        "file": os.path.basename(path),
        "line": 0,
        "code": "near-clone",
        "message": "structural near-clone (%.0f%% 3-gram overlap) of %s"
                   % (score * 100, os.path.basename(other)),
    } for score, other in matches[:limit]]


# ---------- 2. deterministic template ranking ----------

def rank_templates(pool, want, new_name=None):
    """Sort an ambiguous template pool best-first. Deterministic scores:
    (exact basename, stem equal, derivation coherence, shape family size,
    shallower path); ties break alphabetically - stable and explainable.
    Measured on the docs_src leave-one-out bench (n=364): 0.179 vs 0.174
    mean line recall for plain alphabetical order."""
    want_base = os.path.basename(want)
    want_stem = want_base.rsplit(".", 1)[0]
    fam = family_sizes(pool)
    import skeleton

    def score(f):
        base = os.path.basename(f).replace("\\", "/")
        stem = base.rsplit(".", 1)[0]
        exact = base == want_base
        st = stem == want_stem
        deriv = 0
        if new_name:
            deriv = 1 if skeleton.derive_map(new_name, base) else 0
        famsz = fam.get(file_shape(f), 0)
        return (1 if exact else 0, 1 if st else 0, deriv, famsz,
                -f.count("/"))
    return sorted(pool, key=lambda f: (score(f), f))


# ---------- 3. the review handler ----------

def _run(cmd, cwd=None, timeout=60, env=None):
    try:
        r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True,
                           timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")
    except Exception as e:
        _fell_back()
        return 127, str(e)[:200]


def _ruff_findings(path, select=None):
    """ruff check --output-format json. None = ruff unavailable.
    select overrides the default rule set (e.g. 'S' = flake8-bandit
    security rules: assert-in-auth, md5, eval, ...)."""
    exe = shutil.which("ruff")
    if not exe:
        return None
    args = [exe, "check", path, "--output-format", "json", "--exit-zero"]
    if select:
        args += ["--select", select]
    rc, txt = _run(args, timeout=60)
    try:
        rows = json.loads(txt)
    except (ValueError, TypeError):
        return None
    out = []
    for r in rows if isinstance(rows, list) else []:
        loc = (r.get("location") or {})
        out.append({"engine": "ruff", "file": os.path.basename(path),
                    "line": loc.get("row", 0),
                    "code": r.get("code") or r.get("rule") or "",
                    "message": r.get("message", "")[:160]})
    return out


def _pyflakes_findings(path):
    """pyflakes through the verify interpreter. None = unavailable."""
    try:
        import codegate
        cmd = codegate._pyflakes_cmd()
    except Exception:
        _fell_back()
        cmd = None
    if not cmd:
        return None
    rc, txt = _run(cmd + [path], timeout=60)
    out = []
    for line in txt.splitlines():
        m = re.match(r"^(.*?):(\d+):\s*(.*)$", line)
        if m and "unable to detect undefined" not in m.group(3):
            out.append({"engine": "pyflakes", "file": os.path.basename(path),
                        "line": int(m.group(2)),
                        "code": _pyflakes_code(m.group(3)),
                        "message": m.group(3)[:160]})
    return out


#: pyflakes prints prose, not codes. Mapping the common messages onto the
#: pyflakes codes makes the finding rankable, dedupable against ruff and
#: recognisable to a reader who knows F821 means "undefined name".
_PYFLAKES_CODES = [
    (r"undefined name", "F821"),
    (r"imported but unused|imported from line \d+ unused", "F401"),
    (r"assigned to but never used", "F841"),
    (r"redefinition of unused", "F811"),
    (r"unable to detect undefined names", "F403"),
    (r"syntax error", "E999"),
    (r"f-string is missing placeholders", "F541"),
    (r"duplicate argument", "F831"),
    (r"assigned to before global declaration", "F824"),
    (r"list comprehension redefines", "F812"),
]


def _pyflakes_code(message):
    for pattern, code in _PYFLAKES_CODES:
        if re.search(pattern, message or "", re.I):
            return code
    return ""


def _structural_findings(code):
    """Pure-AST review facts: long functions, deep nesting, duplicate
    function shapes, mutable default arguments. Grounded by construction."""
    out = []
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    shapes = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            span = (getattr(node, "end_lineno", 0) or 0) - node.lineno + 1
            if span > 60:
                out.append({"engine": "structure", "file": "",
                            "line": node.lineno, "code": "long-function",
                            "message": "%s spans %d lines" % (node.name, span)})
            fp = shape_fp(ast.get_source_segment(code, node) or "", ".py")
            if fp:
                if fp in shapes:
                    out.append({
                        "engine": "structure", "file": "", "line":
                            node.lineno, "code": "duplicate-shape",
                        "message": "%s duplicates the shape of %s (line %s)"
                                   % (node.name, shapes[fp][0], shapes[fp][1])})
                else:
                    shapes[fp] = (node.name, node.lineno)
            for d in node.args.defaults:
                if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                    out.append({"engine": "structure", "file": "",
                                "line": node.lineno,
                                "code": "mutable-default",
                                "message": "%s has a mutable default argument"
                                           % node.name})
            depth = _nesting_depth(node)
            if depth > 5:
                out.append({"engine": "structure", "file": "",
                            "line": node.lineno, "code": "deep-nesting",
                            "message": "%s nests control blocks %d deep"
                                       % (node.name, depth)})
    return out


_CONTROL = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar,
            ast.With, ast.AsyncWith, ast.Match)
_NESTED_SCOPE = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                 ast.ClassDef)


def _nesting_depth(node, depth=0):
    """The deepest control-flow nesting under node, not the count of every
    control node: eleven flat `if`s are not eleven levels of nesting."""
    best = depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _NESTED_SCOPE):
            continue
        d = depth + 1 if isinstance(child, _CONTROL) else depth
        best = max(best, _nesting_depth(child, d))
    return best


# ---------- 3b. static analysis: the stdlib-only engine ----------

#: Seconds a whole-tree static pass may spend before it stops and says how
#: much it read. A review tool call must return, and one traversal per file
#: costs real time on a large tree.
STATIC_TREE_BUDGET = 5.0

_SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


def _static_engine():
    """The code_review module, or None when this checkout lacks it."""
    try:
        import code_review
        return code_review
    except Exception:
        _fell_back()
        return None


def _static_findings(code, path, security_only=False):
    """Findings from the stdlib-only engine. None = engine unavailable."""
    engine = _static_engine()
    if engine is None:
        return None
    return engine.analyze_source(code, path=path,
                                 security_only=security_only)


def _static_tree(paths, security_only=False, budget=STATIC_TREE_BUDGET):
    """(findings, report) for a tree; report says how much was scanned."""
    engine = _static_engine()
    if engine is None:
        return None, {"scanned": 0, "skipped": len(paths)}
    rep = engine.analyze_tree_report(paths, security_only=security_only,
                                    budget=budget)
    return rep["findings"], rep


def _finding_severity(f):
    """A severity for every finding, including the linters' own codes."""
    sev = f.get("severity")
    if sev:
        return sev
    code = f.get("code") or ""
    if code.startswith("S") or code in ("F821", "parse", "F811"):
        return "high"
    if code in ("F401", "F841"):
        return "low"
    return "medium"


def _repo_root(start):
    """Walk up to the repository root; None when there is none."""
    d = os.path.abspath(start or ".")
    while True:
        if os.path.exists(os.path.join(d, ".git")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent


def _parses_python(text):
    try:
        ast.parse(text)
        return True
    except (SyntaxError, ValueError):
        return False


def _severity_counts(findings):
    out = {}
    for f in findings:
        sev = _finding_severity(f)
        out[sev] = out.get(sev, 0) + 1
    return dict(sorted(out.items(),
                       key=lambda kv: _SEVERITY_RANK.get(kv[0], 9)))


_CONFIDENCE_RANK = {"high": 0, "medium": 1, "low": 2}


def _confidence_counts(findings):
    """How sure the engines said they were: a review's own error bar."""
    out = {}
    for f in findings:
        c = f.get("confidence") or "unknown"
        out[c] = out.get(c, 0) + 1
    return dict(sorted(out.items(),
                       key=lambda kv: _CONFIDENCE_RANK.get(kv[0], 9)))


def _display_path(path):
    """A path relative to the working directory when it is inside it, so a
    whole-tree review keeps subdirectories instead of collapsing to
    basenames that collide."""
    p = (path or "").replace("\\", "/")
    if not p:
        return p
    rel = os.path.relpath(p).replace("\\", "/")
    return p if rel.startswith("../") else rel


def _counts_by(findings, key):
    out = {}
    for f in findings:
        k = f.get(key) or "?"
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def review(files, text):
    """'review <target>' over the loaded archive or a disk path. Returns a
    response dict, or None when the text is not a review command."""
    m = REVIEW_RE.search(text)
    if not m:
        return None
    target = m.group(1).strip().strip("'\"").rstrip(".!?")
    # strip trailing scope modifiers so 'review x.py for security'
    # resolves x.py and sets the mode, instead of looking for a file
    # literally named 'x.py for security'
    target = re.sub(r"\s+(?:for|with|about)\s+(?:the\s+)?"
                    r"(?:security|security\s+issues?|vulnerab\w*|"
                    r"unsafe\s+code|lint|errors?|bugs?)\s*$", "",
                    target, flags=re.I)
    # security mode (usage rank 8, 34.6% use / +37.9% growth): bandit
    # rules replace the lint defaults - the ask was security, not style
    security = bool(re.search(r"\b(?:secur\w*|vulnerab\w*|unsafe|\bcve\b)",
                              text, re.I))
    # whole-tree review: every python file of the loaded archive, through
    # the static engine always and ruff when it is installed
    if target.lower() in REVIEW_WHOLE:
        pys = sorted(f for f in (files or [])
                     if f.endswith(".py"))
        if not pys:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "no python files in the loaded archive"}
        findings, na = [], []
        static, report = _static_tree(pys, security)
        if static is None:
            na.append("static")
        else:
            for f in static:
                f["file"] = _display_path(f.get("file") or "")
            findings += static
        exe = shutil.which("ruff")
        if not exe:
            na.append("ruff")
        else:
            _args = [exe, "check"] + pys[:400] + \
                ["--output-format", "json", "--exit-zero"]
            if security:
                _args += ["--select", "S"]
            rc, txt = _run(_args, timeout=120)
            try:
                rows = json.loads(txt)
            except (ValueError, TypeError):
                rows = []
            for r in rows if isinstance(rows, list) else []:
                loc = (r.get("location") or {})
                findings.append({
                    "engine": "ruff",
                    "file": _display_path(r.get("filename") or "?"),
                    "line": loc.get("row", 0),
                    "code": r.get("code") or r.get("rule") or "",
                    "message": r.get("message", "")[:160]})
        if static is None and exe is None:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "no review engine is available"}
        counts = {}
        for f in findings:
            counts[f["file"]] = counts.get(f["file"], 0) + 1
        findings.sort(key=lambda x: (_SEVERITY_RANK.get(
            _finding_severity(x), 9), x["file"], x["line"] or 0))
        return {"status": "done", "tool": "review", "action": "review",
                "file": "whole archive", "lines": len(pys), "ext": "tree",
                "mode": "security" if security else "lint",
                "findings": findings[:REVIEW_MAX_FINDINGS],
                "total_findings": len(findings),
                "counts": dict(sorted(counts.items(),
                                      key=lambda kv: -kv[1])[:8]),
                "severity_counts": _severity_counts(findings),
                "confidence_counts": _confidence_counts(findings),
                "scanned": report["scanned"], "skipped": report["skipped"],
                "engines_na": sorted(set(na)), "clean": not findings}
    # single target: archive suffix match (find_template), then disk path
    path = None
    if files:
        import skeleton
        path = skeleton.find_template(files, target)
    if path is None:
        cand = os.path.expanduser(target)
        if os.path.isfile(cand):
            path = cand
    if path is None:
        if not ("." in target or "/" in target):
            # an inline snippet is reviewable when it parses as python;
            # anything else falls through as before, so a phrase like
            # "review the dentist appointment" is not mistaken for code
            sm = CODE_PAYLOAD_RE.match(target)
            snippet = (sm.group(1) if sm else target).strip()
            if snippet and _parses_python(snippet):
                findings, na = [], []
                st = _static_findings(snippet, "", security)
                if st is None:
                    na.append("static")
                else:
                    findings += st
                for f in (_structural_findings(snippet) or []):
                    f["file"] = ""
                    findings.append(f)
                return {"status": "done", "tool": "review",
                        "action": "review", "file": "inline snippet",
                        "lines": len(snippet.splitlines()), "ext": ".py",
                        "mode": "security" if security else "lint",
                        "findings": findings[:REVIEW_MAX_FINDINGS],
                        "total_findings": len(findings),
                        "counts": _counts_by(findings, "engine"),
                        "severity_counts": _severity_counts(findings),
                        "engines_na": sorted(set(na)),
                        "clean": not findings}
        return {"status": "abstain", "reason": "no_tool",
                "detail": "cannot resolve '%s' - not in the loaded archive "
                          "and not a file on disk" % target}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            code = f.read()
    except OSError as e:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "unreadable: %s" % e}
    ext = os.path.splitext(path)[1].lower()
    if ext in (".diff", ".patch"):
        engine = _static_engine()
        if engine is None:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "the static engine is not available"}
        root = _repo_root(os.path.dirname(os.path.abspath(path))) or \
            os.path.dirname(os.path.abspath(path))
        rep = engine.review_diff_report(
            code, root=root, security_only=security,
            limit=REVIEW_DIFF_MAX_FILES, budget=STATIC_TREE_BUDGET)
        fs = rep["findings"]
        return {"status": "done", "tool": "review", "action": "review",
                "file": path.replace("\\", "/"),
                "lines": len(code.splitlines()), "ext": "diff",
                "mode": "security" if security else "lint",
                "findings": fs[:REVIEW_MAX_FINDINGS],
                "total_findings": len(fs),
                "counts": _counts_by(fs, "engine"),
                "severity_counts": _severity_counts(fs),
                "confidence_counts": _confidence_counts(fs),
                "inline": engine.inline_comments(fs[:REVIEW_MAX_FINDINGS],
                                                 "github"),
                "scanned": rep["scanned"], "skipped": rep["skipped"],
                "elapsed": rep["elapsed"],
                "engines_na": [], "clean": not fs}
    findings, na = [], []
    st = _static_findings(code, os.path.basename(path), security)
    if st is None:
        na.append("static")
    else:
        findings += st
    if ext == ".py":
        if security:
            # bandit rules REPLACE the lint defaults: the ask was
            # security, so F401-style lint noise must not dilute it
            sec = _ruff_findings(path, select="S")
            if sec is None:
                na.append("ruff-security")
            else:
                for f in sec:
                    f["engine"] = "ruff-security"
                findings += sec
        else:
            for fn in (_ruff_findings, _pyflakes_findings):
                r = fn(path)
                if r is None:
                    na.append(fn.__name__.strip("_"))
                else:
                    findings += r
        s = None if security else _structural_findings(code)
        if s is None:
            na.append("structure")
        else:
            for f in s:
                f["file"] = os.path.basename(path)
            findings += s
        for f in _near_clone_findings(path, files):
            findings.append(f)
    elif ext in (".js", ".mjs", ".cjs"):
        import codegate
        v = codegate.verify_js(code)
        if v["parse"] is None:
            na.append("node")
        elif v["parse"] is False:
            findings.append({"engine": "node", "file":
                             os.path.basename(path), "line": 0,
                             "code": "parse", "message":
                             (v["errors"] or ["syntax error"])[0][:160]})
        else:
            findings.append({"engine": "node", "file":
                             os.path.basename(path), "line": 0,
                             "code": "ok", "message": "parses clean"})
    else:
        import code_lang
        chk = code_lang.check(code, path)
        if chk["parse"] == "na":
            na.append("no-engine")
        elif chk["parse"] is False:
            for e in chk["errors"]:
                findings.append({"engine": chk["engine"],
                                 "file": os.path.basename(path),
                                 "line": e["line"],
                                 "code": e["code"] or "parse",
                                 "message": e["message"][:160]})
        else:
            findings.append({"engine": chk["engine"],
                             "file": os.path.basename(path), "line": 0,
                             "code": "ok", "message": "parses clean"})
    order = {"static": 0, "ruff": 1, "ruff-security": 1, "pyflakes": 2,
             "node": 3, "structure": 4}
    findings.sort(key=lambda x: (_SEVERITY_RANK.get(
        _finding_severity(x), 9), order.get(x["engine"], 9),
        x["line"] or 0))
    counts = {}
    for f in findings:
        counts[f["engine"]] = counts.get(f["engine"], 0) + 1
    # per-engine fairness: one noisy engine must not flood the list and
    # crowd out the others (measured: 25 ruff F841s hid the structural
    # long-function finding)
    per_engine, shown = {}, []
    for f in findings:
        e = f["engine"]
        if per_engine.get(e, 0) < 12:
            shown.append(f)
            per_engine[e] = per_engine.get(e, 0) + 1
    findings = shown
    return {"status": "done", "tool": "review", "action": "review",
            "file": path.replace("\\", "/"), "lines":
                len(code.splitlines()), "ext": ext,
            "mode": "security" if security else "lint",
            "findings": findings[:REVIEW_MAX_FINDINGS],
            "total_findings": len(findings), "counts": counts,
            "severity_counts": _severity_counts(findings),
            "confidence_counts": _confidence_counts(findings),
            "engines_na": sorted(set(na)),
            "clean": (len(findings) == 0 or
                      all(f["code"] == "ok" for f in findings))}


# ---------- 4. L5: run the tree's own tests ----------

def _pytest_interp():
    for interp in (os.environ.get("REBAR_VERIFY_PYTHON"), "python3"):
        if not interp:
            continue
        rc, _ = _run([interp, "-c", "import pytest"], timeout=20)
        if rc == 0:
            return interp
    return None


def verify_tests(files):
    """L5 for a materialized tree {relpath: code}. Returns 'na' when the
    tree has no tests or no interpreter with pytest; True/False otherwise,
    with the first failure excerpt. Never hangs: bounded timeout."""
    tests = [r for r in files
             if os.path.basename(r).startswith("test_")
             or os.path.basename(r).endswith("_test.py")]
    if not tests:
        return "na"
    interp = _pytest_interp()
    if not interp:
        return "na"
    with tempfile.TemporaryDirectory() as td:
        for rel, code in files.items():
            p = os.path.join(td, rel)
            os.makedirs(os.path.dirname(p) or td, exist_ok=True)
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(code)
        rc, txt = _run([interp, "-m", "pytest", "-x", "-q"],
                       cwd=td, timeout=TESTS_TIMEOUT)
        ok = (rc == 0)
        out = {"ok": ok, "summary": txt.strip().splitlines()[-1]
               if txt.strip() else ""}
        if not ok:
            tail = [l_ for l_ in txt.splitlines() if l_.startswith("E ")
                    or l_.startswith("FAILED") or "assert" in l_][:4]
            out["excerpt"] = " | ".join(tail)[:400] or txt[-200:]
        return out


def verify_generated_tests(files):
    """L5.5: when the tree carries no tests of its own, synthesize some.

    The generated tests are characterization tests (see codeverify): they
    record what the tree does rather than what it should do. That is the
    difference between "nothing ran" and "something ran and agreed", and it
    is the only verification available for a scaffold whose template ships
    no tests. REBAR_CODE_TESTS=0 switches the extra run off; the same
    bounded timeout as L5 applies.
    """
    if os.environ.get("REBAR_CODE_TESTS", "1") == "0":
        return "na"
    try:
        import codeverify
    except ImportError:
        return "na"
    try:
        out = codeverify.verify_code(files, coverage=True, mutation=0,
                                     timeout=TESTS_TIMEOUT)
    except Exception as e:  # never let a verifier bug break the answer
        _fell_back()
        return {"ok": None,
                "summary": "codeverify error: %s" % str(e)[:120]}
    if out.get("verdict") == "na":
        return "na"
    run = out.get("run") or {}
    cov = out.get("coverage") or {}
    return {"ok": bool(out.get("ok")),
            "verdict": out.get("verdict"),
            "generated": (out.get("generated") or {}).get("counts"),
            "summary": "%s: %s of %s tests passed" % (
                out.get("verdict"), run.get("passed"), run.get("total")),
            "coverage": cov.get("percent") if isinstance(cov, dict) else None,
            "diagnoses": (out.get("diagnoses") or [])[:3]}


# ---------- CEGIS: segment repair under the tree gate ----------

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _gate_bad(gate):
    if not isinstance(gate, dict):
        return False
    if gate.get("error"):
        return True
    return (gate.get("import_smoke") is False
            or gate.get("entry") is False
            or (gate.get("undefined_bad") or 0) > 0)


def _offending_tokens(gate):
    """Identifiers named by the gate's own error messages."""
    toks = set()
    if not isinstance(gate, dict):
        return toks
    for e in (gate.get("errors") or []):
        toks.update(t.lower() for t in _IDENT.findall(str(e)))
    return toks


def scaffold_cegis(files, text):
    """skeleton.scaffold + CEGIS: when the tree gate fails and names a
    renamed token, drop that segment pair and re-verify. Every drop is
    recorded; the loop removes >= 1 segment per pass so it terminates."""
    import skeleton
    resp = skeleton.scaffold(files, text)
    if not isinstance(resp, dict) or resp.get("status") != "done":
        return resp
    seg = skeleton.parse_renames(text)
    vals = skeleton.parse_values(text)
    everywhere = bool(skeleton.EVERYWHERE_RE.search(text))
    dropped, passes = [], 0
    while _gate_bad(resp.get("gate")) and seg and passes < len(seg) + 1:
        toks = _offending_tokens(resp.get("gate"))
        cut = sorted(k for k, v in seg.items()
                     if v in toks or k in toks)
        if not cut:
            break
        for k in cut:
            dropped.append({"segment": "%s->%s" % (k, seg[k]),
                            "gate_named": seg[k]})
            del seg[k]
        passes += 1
        resp2 = skeleton.scaffold(files, text, seg=dict(seg), vals=vals,
                                 everywhere=everywhere)
        if not isinstance(resp2, dict) or resp2.get("status") != "done":
            break
        resp = resp2
    if dropped:
        resp["cegis"] = {"dropped": dropped, "passes": passes,
                         "terminated_clean": not _gate_bad(resp.get("gate"))}
    return resp


# ---------- outline: a grounded module map for maintainers ----------


def _outline_generic(path, code, lang):
    """The same module map for a non-Python file, from code_lang."""
    import code_lang
    sym = code_lang.symbols(code, path)
    if sym["engine"] == "none":
        return {"status": "abstain", "reason": "no_tool",
                "detail": "no symbol engine for %s" % lang}
    classes, functions, others = [], [], []
    for d in sym["defs"]:
        kind = d.get("kind")
        if kind in ("class", "struct", "trait", "interface", "type",
                    "enum", "object", "namespace"):
            classes.append({"name": d["name"], "line": d["line"],
                            "methods": []})
        elif kind in ("function", "method"):
            functions.append({"name": d["name"], "line": d["line"],
                              "span": 0, "args": d.get("args", 0)})
        else:
            others.append({"kind": kind, "name": d["name"],
                           "line": d["line"]})
    return {"status": "done", "tool": "outline", "action": "outline",
            "file": path.replace("\\", "/"), "lang": lang,
            "engine": sym["engine"], "lines": len(code.splitlines()),
            "docstring": "",
            "imports": sorted({i["name"] for i in sym["imports"]})[:20],
            "classes": classes[:25], "functions": functions[:25],
            "definitions": others[:40], "notes": sym["notes"]}


def outline(files, text):
    """'outline <file>' / 'explain <file>': the module's structure as the
    parser sees it - docstring, imports, classes with methods, functions
    with argument counts and line spans. Nothing is summarized in prose;
    every line of the outline comes from the AST. Returns None when the
    text is not an outline command; an unresolvable non-file-shaped
    target falls through to the rest of the pipeline."""
    m = OUTLINE_RE.search(text)
    if not m:
        return None
    target = m.group(1).strip().strip("'\"").rstrip(".!?")
    path = None
    if files:
        import skeleton
        path = skeleton.find_template(files, target)
    if path is None:
        cand = os.path.expanduser(target)
        if os.path.isfile(cand):
            path = cand
    if path is None:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "cannot resolve '%s'" % target}
    try:
        with open(path, "r", encoding="utf-8",
                  errors="replace") as f:
            code = f.read()
    except OSError as e:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "unreadable: %s" % e}
    import code_lang
    lang = code_lang.lang_of(path)
    if lang != "python":
        return _outline_generic(path, code, lang)
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as e:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "does not parse: %s" % e}
    doc = (ast.get_docstring(tree) or "").strip().splitlines()
    imports = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                imports.append((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                imports.append(a.asname or a.name)
    classes, functions = [], []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [n.name for n in node.body
                       if isinstance(n, (ast.FunctionDef,
                                         ast.AsyncFunctionDef))]
            classes.append({"name": node.name, "line": node.lineno,
                            "methods": methods[:12]})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = getattr(node, "end_lineno", 0) or node.lineno
            functions.append({"name": node.name, "line": node.lineno,
                              "span": end - node.lineno + 1,
                              "args": len(node.args.args)})
    return {"status": "done", "tool": "outline", "action": "outline",
            "file": path.replace("\\", "/"), "lang": "python",
            "engine": "ast",
            "lines": len(code.splitlines()),
            "docstring": doc[0] if doc else "",
            "imports": sorted(set(imports))[:20],
            "classes": classes, "functions": functions[:25]}
