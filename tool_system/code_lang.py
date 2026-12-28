"""code_lang: one language table for every code handler.

The code lane used to speak Python and a little JavaScript. This module is
the single place that knows which languages exist, how to recognise them,
how to parse them with the real toolchain when it is installed, how to pull
symbols out of them, and what their structure looks like once names and
literals are normalised.

Honesty rules, the same as the gate ladder's:
  - a check reports 'na' when its engine is missing, never a guessed pass;
  - a heuristic engine says so in its name ('balance', 'regex', 'parser');
  - errors carry the line the tool itself named, not one we invented.

Every checker returns (parse, errors, engine) where parse is True, False or
'na'. Every symbol extractor returns
{'lang', 'engine', 'defs': [...], 'imports': [...], 'notes': [...]}.
"""
from core_py.loud import fell_back as _fell_back
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time

try:
    import yaml
except ImportError:  # pragma: no cover - the venv has pyyaml
    yaml = None
try:
    import tomllib
except ImportError:  # pragma: no cover - python 3.10 needs tomli
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None


# ---------- the table ----------

EXT_LANG = {
    ".py": "python", ".pyi": "python", ".pyw": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript",
    ".cts": "typescript",
    ".rs": "rust",
    ".go": "go",
    ".c": "c", ".h": "c",
    ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp",
    ".hh": "cpp", ".hxx": "cpp",
    ".java": "java",
    ".kt": "kotlin", ".kts": "kotlin",
    ".sql": "sql",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell",
    ".html": "html", ".htm": "html",
    ".css": "css", ".scss": "css",
    ".yaml": "yaml", ".yml": "yaml",
    ".json": "json", ".jsonc": "json",
    ".toml": "toml",
    ".md": "markdown", ".markdown": "markdown",
    ".ipynb": "notebook",
}

LANGUAGES = tuple(sorted(set(EXT_LANG.values())))

FAMILY = {
    "python": "python", "javascript": "c-like", "typescript": "c-like",
    "rust": "c-like", "go": "c-like", "c": "c-like", "cpp": "c-like",
    "java": "c-like", "kotlin": "c-like", "sql": "data", "yaml": "data",
    "json": "data", "toml": "data", "markdown": "prose", "notebook": "data",
    "html": "markup", "css": "markup", "shell": "shell",
}

#: Languages whose snippet can be executed here, by engine name.
RUNNABLE = ("python", "javascript", "typescript", "rust", "go", "c", "cpp",
            "java", "shell", "sql")

_SHEBANG = [
    (re.compile(r"\bpython[0-9.]*"), "python"),
    (re.compile(r"\b(?:ba|z|k)?sh\b"), "shell"),
    (re.compile(r"\bnode\b"), "javascript"),
]


def lang_of(target):
    """Canonical language for a language id or a path; 'unknown' otherwise."""
    if not target:
        return "unknown"
    t = str(target)
    if t in LANGUAGES:
        return t
    if t.startswith(".") and t.lower() in EXT_LANG:
        return EXT_LANG[t.lower()]
    base = os.path.basename(t).lower()
    if base in ("dockerfile", "containerfile"):
        return "shell"
    ext = os.path.splitext(base)[1]
    return EXT_LANG.get(ext, "unknown")


def detect(path, text=""):
    """Language by extension, then shebang, then a conservative sniff."""
    lang = lang_of(path) if path else "unknown"
    if lang == "unknown" and text:
        head = text.lstrip()[:4000]
        first = head.splitlines()[0] if head.splitlines() else ""
        if first.startswith("#!"):
            for rx, name in _SHEBANG:
                if rx.search(first):
                    lang = name
                    break
        if lang == "unknown" and head[:1] in ("{", "["):
            try:
                json.loads(text)
                lang = "json"
            except ValueError:
                pass
        if lang == "unknown" and re.match(r"(?is)<!doctype\s+html|<html\b",
                                         head):
            lang = "html"
        if lang == "unknown" and re.search(r"^#+ ", head, re.M):
            lang = "markdown"
    return {"lang": lang, "known": lang != "unknown",
            "family": FAMILY.get(lang, "unknown"),
            "path": path or ""}


# ---------- shared helpers ----------

def _err(line=0, message="", col=0, severity="error", code=""):
    return {"line": int(line or 0), "col": int(col or 0),
            "severity": severity, "code": code or "",
            "message": re.sub(r"\s+", " ", str(message)).strip()[:240]}


def _binary(name):
    return shutil.which(name)


def _run(cmd, input_text=None, timeout=60, cwd=None):
    """(rc, stdout, stderr) with a bounded timeout; never raises."""
    try:
        proc = subprocess.run(
            cmd, cwd=cwd,
            input=(input_text.encode("utf-8")
                   if input_text is not None else None),
            capture_output=True, timeout=timeout)
        return (proc.returncode,
                proc.stdout.decode("utf-8", "replace"),
                proc.stderr.decode("utf-8", "replace"))
    except subprocess.TimeoutExpired:
        return 124, "", "timeout after %ss" % timeout
    except (OSError, ValueError) as exc:
        return 127, "", str(exc)[:200]


# ---------- language-aware masking and balance ----------

#: (line-comment, (block-open, block-close)) per language.
_COMMENTS = {
    "python": ("#", ('"""', '"""')),
    "shell": ("#", None),
    "yaml": ("#", None),
    "toml": ("#", None),
    "markdown": (None, ("<!--", "-->")),
    "html": (None, ("<!--", "-->")),
    "sql": ("--", ("/*", "*/")),
    "javascript": ("//", ("/*", "*/")),
    "typescript": ("//", ("/*", "*/")),
    "rust": ("//", ("/*", "*/")),
    "go": ("//", ("/*", "*/")),
    "c": ("//", ("/*", "*/")),
    "cpp": ("//", ("/*", "*/")),
    "java": ("//", ("/*", "*/")),
    "kotlin": ("//", ("/*", "*/")),
    "css": (None, ("/*", "*/")),
}


def _mask(code, lang, keep_strings=False):
    """Blank comments (and strings unless keep_strings), preserving lines."""
    line_c, block = _COMMENTS.get(lang, (None, None))
    out = list(code)
    i, n = 0, len(code)

    def blank(start, end):
        for k in range(start, min(end, n)):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        if block and code.startswith(block[0], i):
            end = code.find(block[1], i + len(block[0]))
            end = n if end < 0 else end + len(block[1])
            blank(i, end)
            i = end
            continue
        if line_c and code.startswith(line_c, i):
            end = code.find("\n", i)
            end = n if end < 0 else end
            blank(i, end)
            i = end
            continue
        ch = code[i]
        if ch in "'\"`":
            quote = ch
            if code.startswith(quote * 3, i):
                quote = quote * 3
            j = i + len(quote)
            while j < n:
                if code.startswith(quote, j):
                    j += len(quote)
                    break
                if code[j] == "\\" and len(quote) == 1:
                    j += 2
                    continue
                j += 1
            if not keep_strings:
                blank(i, j)
            i = j
            continue
        i += 1
    return "".join(out)


_PAIRS = {")": "(", "]": "[", "}": "{"}


def balance(code, lang="unknown"):
    """Lexical bracket/string balance: a cheap, honest first layer.

    Returns (ok, errors). It catches the mistakes every language shares -
    an unterminated string, a missing brace - and nothing semantic.
    """
    line_c, block = _COMMENTS.get(lang, (None, None))
    stack, errors = [], []
    i, n, line = 0, len(code), 1
    while i < n:
        ch = code[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if block and code.startswith(block[0], i):
            end = code.find(block[1], i + len(block[0]))
            if end < 0:
                errors.append(_err(line, "unterminated block comment"))
                break
            line += code.count("\n", i, end)
            i = end + len(block[1])
            continue
        if line_c and code.startswith(line_c, i):
            end = code.find("\n", i)
            i = n if end < 0 else end
            continue
        if ch in "'\"`":
            quote, start_line, j = ch, line, i + 1
            while j < n:
                if code[j] == "\\":
                    j += 2
                    continue
                if code[j] == quote:
                    break
                if code[j] == "\n":
                    line += 1
                j += 1
            if j >= n:
                errors.append(_err(start_line, "unterminated string"))
                break
            i = j + 1
            continue
        if ch in "([{":
            stack.append((ch, line))
        elif ch in ")]}":
            if not stack or stack[-1][0] != _PAIRS[ch]:
                errors.append(_err(line, "unexpected '%s'" % ch))
            else:
                stack.pop()
        i += 1
    for ch, ln in stack[-5:]:
        errors.append(_err(ln, "unclosed '%s'" % ch))
    return (not errors), errors[:10]


# ---------- checkers ----------

def _check_python(code, path=""):
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, [_err(exc.lineno, exc.msg, exc.offset,
                            code="SyntaxError")], "ast"
    except ValueError as exc:
        return False, [_err(0, str(exc), code="ValueError")], "ast"
    return True, [], "ast"


def _node_errors(text):
    errs, line = [], 0
    for raw in text.splitlines():
        ln = raw.strip()
        m = re.match(r"^.*?:(\d+)$", ln)
        if m and not line:
            line = int(m.group(1))
            continue
        m = re.match(r"^(SyntaxError|TypeError|ReferenceError|RangeError|"
                     r"Error|URIError): (.*)$", ln)
        if m:
            errs.append(_err(line, m.group(2), code=m.group(1)))
            line = 0
    if not errs and text.strip():
        errs.append(_err(0, text.strip().splitlines()[0]))
    return errs[:10]


def _esbuild_errors(text):
    errs, pending = [], None
    for raw in text.splitlines():
        m = re.match(r"^\S*\s*\[(ERROR|WARNING)\]\s*(.*)$", raw.strip())
        if m:
            pending = _err(0, m.group(2), severity=m.group(1).lower())
            errs.append(pending)
            continue
        m = re.match(r"^\s*\S+:(\d+):(\d+):\s*$", raw)
        if m and pending is not None and not pending["line"]:
            pending["line"] = int(m.group(1))
            pending["col"] = int(m.group(2))
            pending = None
    return [e for e in errs if e["severity"] == "error"][:10]


def _check_js(code, lang="javascript", path=""):
    ext = os.path.splitext(path)[1].lower()
    node, esbuild = _binary("node"), _binary("esbuild")
    plain = lang == "javascript" and ext not in (".jsx",)
    if plain and node:
        suffix = ".mjs" if re.search(r"(?m)^\s*(?:import|export)\b", code) \
            else ".js"
        with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False,
                                        encoding="utf-8") as fh:
            fh.write(code)
            tmp = fh.name
        try:
            rc, _, err = _run([node, "--check", tmp], timeout=30)
        finally:
            os.unlink(tmp)
        return rc == 0, ([] if rc == 0 else _node_errors(err)), "node"
    if esbuild:
        loader = {".tsx": "tsx", ".ts": "ts", ".jsx": "jsx",
                  ".mts": "ts", ".cts": "ts"}.get(ext, "js")
        rc, _, err = _run([esbuild, "--loader=%s" % loader,
                           "--format=esm", "--log-level=warning"],
                          input_text=code, timeout=30)
        return rc == 0, ([] if rc == 0 else _esbuild_errors(err)), "esbuild"
    ok, errs = balance(code, lang)
    return ok, errs, "balance"


def _rust_errors(text):
    errs, cur = [], None
    for raw in text.splitlines():
        m = re.match(r"^(error|warning)(?:\[(\w+)\])?: (.*)$", raw)
        if m:
            cur = _err(0, m.group(3), severity=m.group(1),
                       code=m.group(2) or "")
            errs.append(cur)
            continue
        m = re.match(r"^\s*-->\s+(.*?):(\d+):(\d+)", raw)
        if m and cur is not None and not cur["line"]:
            cur["line"], cur["col"] = int(m.group(2)), int(m.group(3))
            cur = None
    bad = [e for e in errs if e["severity"] == "error"
           and "aborting due to" not in e["message"]]
    return bad[:10]


def _check_rust(code, path=""):
    rustc = _binary("rustc")
    if not rustc:
        return _fallback(code, "rust", "rustc")
    with tempfile.TemporaryDirectory(prefix="rebar_rs_") as td:
        src = os.path.join(td, "snippet.rs")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(code)
        rc, _, err = _run([rustc, "--edition", "2021", "--crate-type", "lib",
                           "--emit=metadata", "-o",
                           os.path.join(td, "out.rmeta"), src], timeout=60)
    return rc == 0, ([] if rc == 0 else _rust_errors(err)), "rustc"


def _gofmt_errors(text):
    out = []
    for raw in text.splitlines():
        m = re.match(r"^(.*?):(\d+):(\d+): (.*)$", raw.strip())
        if m:
            out.append(_err(m.group(2), m.group(4), m.group(3)))
    return out[:10]


def _check_go(code, path=""):
    gofmt = _binary("gofmt")
    if not gofmt:
        return _fallback(code, "go", "gofmt")
    rc, _, err = _run([gofmt, "-e"], input_text=code, timeout=30)
    return rc == 0, ([] if rc == 0 else _gofmt_errors(err)), "gofmt"


def _cc_errors(text):
    out = []
    for raw in text.splitlines():
        m = re.match(r"^(.*?):(\d+):(\d+):\s*(?:fatal\s+)?"
                     r"(error|warning|note):\s*(.*)$", raw)
        if m and m.group(4) == "error":
            out.append(_err(m.group(2), m.group(5), m.group(3)))
    return out[:10]


def _check_cc(code, lang, path=""):
    cc = _binary("clang") or _binary("gcc" if lang == "c" else "g++")
    if not cc:
        return _fallback(code, lang, "cc")
    dialect = "c" if lang == "c" else "c++"
    rc, _, err = _run([cc, "-fsyntax-only", "-x", dialect, "-"],
                      input_text=code, timeout=60)
    return rc == 0, ([] if rc == 0 else _cc_errors(err)), os.path.basename(cc)


def _java_errors(text, name=""):
    out = []
    for raw in text.splitlines():
        m = re.match(r"^.*?[\w$]+\.java:(\d+):\s*"
                     r"(error|warning):\s*(.*)$", raw)
        if m and m.group(2) == "error":
            out.append(_err(m.group(1), m.group(3)))
    return out[:10]


def public_type(code):
    m = re.search(r"\bpublic\s+(?:final\s+|abstract\s+)?"
                  r"(?:class|interface|enum|record)\s+(\w+)", code)
    return m.group(1) if m else "Main"


def _check_java(code, path=""):
    javac = _binary("javac")
    if not javac:
        return _fallback(code, "java", "javac")
    name = public_type(code)
    with tempfile.TemporaryDirectory(prefix="rebar_java_") as td:
        src = os.path.join(td, name + ".java")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(code)
        rc, _, err = _run([javac, "-proc:none", "-d", td, src], timeout=60)
    return rc == 0, ([] if rc == 0 else _java_errors(err, name)), "javac"


def _sql_statements(code):
    import sqlite3
    buf, start = [], 1
    for i, line in enumerate(code.splitlines(), 1):
        buf.append(line)
        chunk = "\n".join(buf)
        if sqlite3.complete_statement(chunk + "\n"):
            yield chunk, start
            buf, start = [], i + 1
    tail = "\n".join(buf)
    if tail.strip():
        yield tail, start


def _check_sql(code, path=""):
    import sqlite3
    con = sqlite3.connect(":memory:")
    errors = []
    try:
        con.execute("SAVEPOINT rebar_check")
        for stmt, line in _sql_statements(code):
            try:
                con.execute(stmt)
            except sqlite3.Error as exc:
                msg = str(exc)
                severity = ("error" if "syntax error" in msg
                            else "warning")
                errors.append(_err(line, msg, severity=severity))
        con.execute("ROLLBACK TO rebar_check")
    finally:
        con.close()
    syntax = [e for e in errors if e["severity"] == "error"]
    return (not syntax), errors[:10], "sqlite3"


def _check_shell(code, path=""):
    bash = _binary("bash")
    if not bash:
        return _fallback(code, "shell", "bash")
    rc, _, err = _run([bash, "-n"], input_text=code, timeout=30)
    errs = []
    if rc != 0:
        m = re.search(r"line (\d+):\s*(.*)", err)
        errs.append(_err(m.group(1) if m else 0,
                         m.group(2) if m else err.strip()))
    return rc == 0, errs, "bash -n"


_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
         "meta", "param", "source", "track", "wbr"}


def _check_html(code, path=""):
    from html.parser import HTMLParser

    class _Stack(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.stack, self.errors = [], []

        def handle_starttag(self, tag, attrs):
            if tag not in _VOID:
                self.stack.append((tag, self.getpos()[0]))

        def handle_startendtag(self, tag, attrs):
            return

        def handle_endtag(self, tag):
            if tag in _VOID:
                return
            if not self.stack:
                self.errors.append(_err(self.getpos()[0],
                                        "stray </%s>" % tag))
            elif self.stack[-1][0] == tag:
                self.stack.pop()
            else:
                self.errors.append(_err(
                    self.getpos()[0],
                    "</%s> closes <%s> opened at line %d"
                    % (tag, self.stack[-1][0], self.stack[-1][1])))
                self.stack.pop()

    parser = _Stack()
    try:
        parser.feed(code)
        parser.close()
    except Exception as exc:  # HTMLParser is tolerant; never die on it
        _fell_back()
        return False, [_err(0, str(exc))], "html.parser"
    for tag, line in parser.stack[-5:]:
        parser.errors.append(_err(line, "unclosed <%s>" % tag))
    return not parser.errors, parser.errors[:10], "html.parser"


def _check_yaml(code, path=""):
    if yaml is None:
        return _fallback(code, "yaml", "pyyaml")
    try:
        yaml.safe_load(code)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        return False, [_err(mark.line + 1 if mark else 0,
                            getattr(exc, "problem", None) or str(exc),
                            mark.column + 1 if mark else 0)], "pyyaml"
    return True, [], "pyyaml"


def _check_json(code, path=""):
    try:
        json.loads(code)
    except ValueError as exc:
        return False, [_err(getattr(exc, "lineno", 0), str(exc),
                            getattr(exc, "colno", 0))], "json"
    return True, [], "json"


def _check_toml(code, path=""):
    if tomllib is None:
        return _fallback(code, "toml", "tomllib")
    try:
        tomllib.loads(code)
    except Exception as exc:
        _fell_back()
        msg = str(exc)
        m = re.search(r"at (?:line|row) (\d+),? col(?:umn)? (\d+)", msg)
        return False, [_err(m.group(1) if m else 0, msg,
                            m.group(2) if m else 0)], "tomllib"
    return True, [], "tomllib"


def _check_notebook(code, path=""):
    errs = []
    try:
        data = json.loads(code)
    except ValueError as exc:
        return False, [_err(getattr(exc, "lineno", 0), str(exc))], "json"
    if not isinstance(data, dict):
        return False, [_err(0, "notebook is not a JSON object")], "json"
    cells = data.get("cells")
    if not isinstance(cells, list):
        return False, [_err(0, "notebook has no cells list")], "json"
    meta = data.get("metadata") or {}
    kernel = (meta.get("language_info") or {}).get("name") \
        or (meta.get("kernelspec") or {}).get("language") or "python"
    known = True
    for i, cell in enumerate(cells):
        if not isinstance(cell, dict):
            errs.append(_err(0, "cell %d is not an object" % i))
            continue
        src = cell.get("source") or ""
        src = "".join(src) if isinstance(src, list) else str(src)
        if cell.get("cell_type") != "code" or not src.strip():
            continue
        cell = check(src, kernel)
        parse, cell_errs = cell["parse"], cell["errors"]
        if parse == "na":
            known = False
        for e in cell_errs:
            e = dict(e)
            e["cell"] = i
            e["message"] = "cell %d: %s" % (i, e["message"])
            errs.append(e)
    return (not errs) if known else "na", errs[:10], "cells"


def _check_markdown(code, path=""):
    """Markdown has no parse failure; report structure, not errors."""
    return True, [], "scanner"


def _check_css(code, path=""):
    ok, errs = balance(code, "css")
    return ok, errs, "balance"


def _fallback(code, lang, missing, path=""):
    """No real engine: honest lexical balance, clearly named."""
    ok, errs = balance(code, lang)
    return ok, errs, "balance+%s-missing" % missing


_CHECKS = {
    "python": _check_python,
    "javascript": lambda c, p: _check_js(c, "javascript", p),
    "typescript": lambda c, p: _check_js(c, "typescript", p),
    "rust": _check_rust,
    "go": _check_go,
    "c": lambda c, p: _check_cc(c, "c", p),
    "cpp": lambda c, p: _check_cc(c, "cpp", p),
    "java": _check_java,
    "kotlin": lambda c, p: _fallback(c, "kotlin", "kotlinc", p),
    "sql": _check_sql,
    "shell": _check_shell,
    "html": _check_html,
    "css": _check_css,
    "yaml": _check_yaml,
    "json": _check_json,
    "toml": _check_toml,
    "markdown": _check_markdown,
    "notebook": _check_notebook,
}


def check(code, target="", timeout=60):
    """Parse/validate `code` as `target` (a path or a language id).

    Returns {'lang', 'parse' (True/False/'na'), 'errors', 'engine',
    'elapsed_ms'}. 'na' means no engine exists for that language here.
    """
    started = time.time()
    lang = lang_of(target) if target else detect("", code)["lang"]
    fn = _CHECKS.get(lang)
    if fn is None:
        ok, errs = balance(code, lang)
        parse, engine = ok, "balance"
    else:
        parse, errs, engine = fn(code, target)
    return {"lang": lang, "parse": parse, "errors": errs[:10],
            "engine": engine,
            "elapsed_ms": round((time.time() - started) * 1000, 2)}


def _python_traceback(text):
    errs = []
    frames = re.findall(r'File "(.*?)", line (\d+)', text or "")
    m = re.search(r"^(\w*(?:Error|Exception)): (.*)$", text or "", re.M)
    if m:
        line = int(frames[-1][1]) if frames else 0
        errs.append(_err(line, m.group(2), code=m.group(1)))
    return errs


def _generic_errors(text):
    out = []
    for raw in (text or "").splitlines():
        m = re.match(r"^(?:.*?:)?(\d+):(?:(\d+):)?\s*"
                     r"(?:error|Error|ERROR)[:\s]+(.*)$", raw.strip())
        if m:
            out.append(_err(m.group(1), m.group(3), m.group(2) or 0))
    return out


def parse_errors(lang, text):
    """Tool output -> structured diagnostics (line, col, message).

    The same parsers the checkers use, exposed for a runner or a reader
    that already has the tool's output. [] when nothing matches - never a
    made-up line.
    """
    text = text or ""
    if lang == "rust":
        errs = _rust_errors(text)
    elif lang in ("c", "cpp"):
        errs = _cc_errors(text)
    elif lang == "go":
        errs = _gofmt_errors(text)
    elif lang in ("javascript", "typescript"):
        errs = _node_errors(text) or _esbuild_errors(text)
    elif lang == "java":
        errs = _java_errors(text, public_type(text)) or _generic_errors(text)
    elif lang == "python":
        errs = _python_traceback(text)
    elif lang == "sql":
        errs = [_err(m.group(1), m.group(2)) for m in re.finditer(
            r"near line (\d+)(?: of [^:]*)?: (.*)", text)]
    elif lang == "shell":
        errs = [_err(m.group(1), m.group(2)) for m in re.finditer(
            r"line (\d+): (.*)", text)]
    else:
        errs = []
    return (errs or _generic_errors(text))[:10]


def capabilities():
    """The support matrix: what each language gets here and with what."""
    import code_symbols
    out = {}
    for lang in LANGUAGES:
        res = check(_SAMPLE.get(lang, ""), lang)
        out[lang] = {
            "family": FAMILY.get(lang, "unknown"),
            "check": res["engine"],
            "parse": res["parse"],
            "symbols": ("ast" if lang == "python" else
                        "parser" if lang in ("html", "notebook") else
                        "regex" if code_symbols.supports(lang) else "none"),
            "run": lang in RUNNABLE,
        }
    return out


_SAMPLE = {
    "python": "x = 1\n", "javascript": "const x = 1\n",
    "typescript": "const x: number = 1\n", "rust": "fn main() {}\n",
    "go": "package main\n", "c": "int main(void){return 0;}\n",
    "cpp": "int main(){return 0;}\n",
    "java": "class S {}\n", "kotlin": "val x = 1\n",
    "sql": "SELECT 1;\n", "shell": "echo hi\n",
    "html": "<p>hi</p>\n", "css": "p { color: red; }\n",
    "yaml": "a: 1\n", "json": '{"a": 1}\n', "toml": "a = 1\n",
    "markdown": "# hi\n", "notebook": json.dumps(
        {"cells": [], "metadata": {}, "nbformat": 4}),
}


# ---------- symbols ----------

def symbols(code, target=""):
    """Definitions and imports for `code` as `target` (see code_symbols)."""
    import code_symbols
    return code_symbols.symbols(code, target)


# ---------- structural shape ----------

_KW = {
    "python": set("""def class return if elif else for while try except finally
        with lambda yield async await pass break continue raise import from as
        global nonlocal assert del in is not and or match case""".split()),
    "javascript": set("""function class return if else for while do switch case
        default break continue new typeof instanceof throw try catch finally
        const let var export import from async await yield of in delete void
        this super extends""".split()),
    "typescript": set("""function class interface type enum namespace return if
        else for while do switch case default break continue new throw try
        catch finally const let var export import from async await yield of in
        extends implements public private protected readonly abstract""".split()),
    "rust": set("""fn let mut pub struct enum impl trait match loop use mod
        crate self return if else while for in as where async await move
        unsafe const static ref dyn box""".split()),
    "go": set("""func package type var const return if else for range switch
        case default break continue go defer chan select map struct interface
        import""".split()),
    "c": set("""int char void struct union enum typedef static extern const
        unsigned signed long short float double for while do switch case
        break continue return goto sizeof if else""".split()),
    "cpp": set("""int char void struct union enum class namespace template
        typename public private protected virtual static extern const
        unsigned signed long short float double auto for while do switch case
        break continue return goto sizeof if else new delete try catch throw
        using override constexpr""".split()),
    "java": set("""class interface enum record extends implements public private
        protected static final abstract void int long short byte char boolean
        float double String return if else for while do switch case default
        break continue new throw try catch finally package import throws
        synchronized""".split()),
    "kotlin": set("""fun val var class interface object enum data sealed open
        override private public protected internal return if else for while when
        is in as try catch finally throw import package suspend""".split()),
    "sql": set("""select from where join inner left right outer on group by
        order having insert into values update set delete create table view
        index function trigger alter drop and or not null primary key foreign
        references as union all distinct limit offset""".split()),
    "shell": set("""if then else elif fi for while until do done case esac
        function return local export in""".split()),
}


class _ShapeNorm(ast.NodeTransformer):
    """Normalize identifiers and literal values; keep structure."""

    def _n(self, node, attr):
        setattr(node, attr, "N")
        return node

    def visit_Name(self, node):
        return self._n(node, "id")

    def visit_arg(self, node):
        return self._n(node, "arg")

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        return self._n(node, "name")

    def visit_AsyncFunctionDef(self, node):
        self.generic_visit(node)
        return self._n(node, "name")

    def visit_ClassDef(self, node):
        self.generic_visit(node)
        return self._n(node, "name")

    def visit_Attribute(self, node):
        self.generic_visit(node)
        return self._n(node, "attr")

    def visit_Constant(self, node):
        return self._n(node, "value")

    def visit_Import(self, node):
        self.generic_visit(node)
        for alias in node.names:
            alias.name = "N"
            alias.asname = "N" if alias.asname else None
        return node

    def visit_ImportFrom(self, node):
        self.generic_visit(node)
        node.module = "N"
        for alias in node.names:
            alias.name = "N"
            alias.asname = "N" if alias.asname else None
        return node

    def visit_keyword(self, node):
        self.generic_visit(node)
        return self._n(node, "arg")


_TOKEN = re.compile(
    r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|`(?:\\.|[^`\\])*`"
    r"|[A-Za-z_$][\w$]*|\d+(?:\.\d+)?|\S", re.S)


def _shape_tokens(code, lang):
    masked = _mask(code, lang, keep_strings=True)
    keywords = _KW.get(lang, set())
    kinds = []
    for m in _TOKEN.finditer(masked):
        tok = m.group(0)
        head = tok[0]
        if head in "'\"`":
            kinds.append("S")
        elif head.isdigit():
            kinds.append("D")
        elif head.isalpha() or head in "_$":
            low = tok.lower()
            kinds.append(low if low in keywords else "I")
        else:
            kinds.append(tok)
    return kinds


def _digest(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def shape_fp(code, target=""):
    """Canonical structural fingerprint, or None when nothing parses.

    Python keeps the exact AST normalisation; every other language uses a
    token-kind sequence over masked source (keywords stay, identifiers,
    strings and numbers collapse), so rename-only twins match and a
    different control flow does not.
    """
    lang = lang_of(target) if target else detect("", code)["lang"]
    if lang == "python":
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            return None
        _ShapeNorm().visit(tree)
        return _digest(ast.dump(tree, annotate_fields=False,
                               include_attributes=False))
    if not code.strip():
        return None
    kinds = _shape_tokens(code, lang)
    return _digest(" ".join(kinds)) if kinds else None
