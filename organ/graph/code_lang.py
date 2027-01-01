# Proven in proofs/RebarWriter.lean
"""Language-agnostic code abstraction: symbol extraction, syntax checking, and execution hooks.

Provides ``LanguageSpec`` and ``LanguageRegistry`` so Rebar's code organs
(``CodeOrgan``, ``code_lint_gate``, ``best_of_n_code``) work for any programming
language (Python, Rust, TypeScript, JavaScript, Go, C/C++, Bash, SQL, or any
custom/MCP-backed language) without hardcoding Python.
"""

from __future__ import annotations

import ast
import pathlib
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class SymbolRecord:
    """Language-agnostic symbol projection for TurnGraph."""

    name: str
    kind: str
    signature: str
    params: list[dict[str, Any]] = field(default_factory=list)
    docstring: str = ""
    lineno: int = 1
    call_sites: list[str] = field(default_factory=list)
    language: str = "generic"


@dataclass
class LanguageSpec:
    """Pluggable adapter for any programming language."""

    name: str
    extensions: tuple[str, ...]
    extract_symbols: Callable[[str, str], list[SymbolRecord]]
    check_syntax: Callable[[str], list[dict[str, Any]]]
    run_code: Callable[[str, float], dict[str, Any]] | None = None


def _parse_param_list(raw_params: str, language: str = "generic") -> list[dict[str, Any]]:
    params: list[dict[str, Any]] = []
    if not raw_params.strip():
        return params
    for pos, chunk in enumerate(raw_params.split(",")):
        token = chunk.strip()
        if not token:
            continue
        # Strip type annotations / defaults to get the identifier name
        token = token.split("=")[0].strip()
        token = token.split(":")[0].strip()
        parts = [p for p in re.split(r"\s+", token) if p]
        if not parts:
            name = f"arg{pos}"
        elif language in ("go", "sql"):
            # Go (`x int`) and SQL (`col REAL`) put the identifier before the type.
            name = parts[0].lstrip("*&")
        else:
            name = parts[-1].lstrip("*&")
        params.append({"name": name, "pos": pos, "takes": f"takes(pos={pos})"})
    return params


def _extract_python_symbols(source: str, filename: str = "<string>") -> list[SymbolRecord]:
    tree = ast.parse(source, filename=filename)
    lines = source.splitlines()
    call_sites: dict[str, list[str]] = defaultdict(list)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            callee = node.func.id
        elif isinstance(node.func, ast.Attribute):
            callee = node.func.attr
        else:
            continue
        if len(call_sites[callee]) >= 2:
            continue
        seg = ast.get_source_segment(source, node)
        if not seg and hasattr(node, "lineno") and 1 <= node.lineno <= len(lines):
            seg = lines[node.lineno - 1].strip()
        if seg and seg not in call_sites[callee]:
            call_sites[callee].append(seg)

    symbols: list[SymbolRecord] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = [
            {"name": arg.arg, "pos": pos, "takes": f"takes(pos={pos})"}
            for pos, arg in enumerate(node.args.args)
        ]
        doc = ast.get_docstring(node) or ""
        sig = f"{node.name}({', '.join(p['name'] for p in params)})"
        symbols.append(
            SymbolRecord(
                name=node.name,
                kind="fn",
                signature=sig,
                params=params,
                docstring=doc,
                lineno=node.lineno,
                call_sites=call_sites.get(node.name, [])[:2],
                language="python",
            )
        )
    return symbols


_FN_KEYWORDS = frozenset({"fn", "func", "function", "def"})
_SQL_OBJECTS = frozenset({"function", "procedure", "view", "table"})


def _extract_decl_from_line(line: str) -> tuple[str, str, str] | None:
    """Pure token-based structural declaration extractor for any brace/keyword language."""
    stripped = line.strip()
    if not stripped or stripped.startswith(("//", "#", "--", "/*", "*")):
        return None

    # SQL: CREATE [OR REPLACE] <OBJECT> <name> [(params)]
    upper = stripped.upper()
    if upper.startswith("CREATE "):
        head = stripped.split("(", 1)[0].split()
        for i, tok in enumerate(head):
            if tok.lower() in _SQL_OBJECTS and i + 1 < len(head):
                raw_params = ""
                if "(" in stripped and ")" in stripped:
                    raw_params = stripped.split("(", 1)[1].rsplit(")", 1)[0]
                return ("sql", head[i + 1].rstrip(";"), raw_params)

    if "(" not in stripped or ")" not in stripped:
        return None

    before_paren, rest = stripped.split("(", 1)
    raw_params = rest.split(")", 1)[0]
    after_paren = rest.split(")", 1)[1].strip()
    tokens = before_paren.replace("<", " <").split()
    if not tokens:
        return None

    # Keyword-led declarations: fn foo(...), func (r) Foo(...), export async function bar(...)
    for i, tok in enumerate(tokens):
        if tok in _FN_KEYWORDS and i + 1 < len(tokens):
            name = tokens[i + 1].split("<", 1)[0].strip()
            if name and (name[0].isalpha() or name[0] in "_$"):
                return ("fn", name, raw_params)

    # Go method receiver: func (r *T) Name(...)
    if tokens[0] == "func" and ")" in rest:
        after_recv = rest.split(")", 1)[1].strip()
        if "(" in after_recv and ")" in after_recv:
            name = after_recv.split("(", 1)[0].strip()
            method_params = after_recv.split("(", 1)[1].split(")", 1)[0]
            if name and (name[0].isalpha() or name[0] == "_"):
                return ("fn", name, method_params)

    # Brace-led declarations: foo() { (Bash) or int foo(int a) { (C/C++/Java/C#)
    if after_paren.endswith("{") or after_paren.startswith("{"):
        name = tokens[-1].lstrip("*&")
        if name and (name[0].isalpha() or name[0] == "_"):
            return ("fn", name, raw_params)

    return None


def _extract_generic_symbols(source: str, filename: str = "<string>", language: str = "generic") -> list[SymbolRecord]:
    lines = source.splitlines()
    symbols: list[SymbolRecord] = []
    for idx, line in enumerate(lines, start=1):
        parsed = _extract_decl_from_line(line)
        if not parsed:
            continue
        kind, name, raw_params = parsed
        params = _parse_param_list(raw_params, language=language)
        sig = f"{name}({', '.join(p['name'] for p in params)})"
        doc = ""
        if idx >= 2:
            prev = lines[idx - 2].strip()
            if prev.startswith(("//", "#", "--", "/*", "*")):
                doc = prev.lstrip("/#-* ").strip()
        symbols.append(
            SymbolRecord(
                name=name,
                kind=kind,
                signature=sig,
                params=params,
                docstring=doc,
                lineno=idx,
                call_sites=[],
                language=language,
            )
        )
    return symbols


def check_balanced_delimiters(code: str) -> list[dict[str, Any]]:
    """Universal structural syntax check for balanced (), [], {} outside quotes."""
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[tuple[str, int]] = []
    in_quote: str | None = None
    escaped = False
    for lineno, line in enumerate(code.splitlines(), start=1):
        for ch in line:
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_quote is not None:
                escaped = True
                continue
            if in_quote is not None:
                if ch == in_quote:
                    in_quote = None
                continue
            if ch in ("'", '"', "`"):
                in_quote = ch
                continue
            if ch in ("(", "[", "{"):
                stack.append((ch, lineno))
            elif ch in pairs:
                if not stack or stack[-1][0] != pairs[ch]:
                    return [
                        {
                            "status": "error",
                            "tool": "delimiter_check",
                            "lineno": lineno,
                            "offset": 0,
                            "error": f"unmatched '{ch}'",
                        }
                    ]
                stack.pop()
    if stack:
        ch, lineno = stack[-1]
        return [
            {
                "status": "error",
                "tool": "delimiter_check",
                "lineno": lineno,
                "offset": 0,
                "error": f"unclosed '{ch}'",
            }
        ]
    return []


def _check_python_syntax(code: str) -> list[dict[str, Any]]:
    try:
        ast.parse(code)
        return []
    except SyntaxError as exc:
        return [
            {
                "status": "error",
                "tool": "ast",
                "lineno": exc.lineno or 0,
                "offset": exc.offset or 0,
                "error": exc.msg or str(exc),
            }
        ]


def _check_bash_syntax(code: str) -> list[dict[str, Any]]:
    bash_bin = shutil.which("bash")
    if not bash_bin:
        return check_balanced_delimiters(code)
    proc = subprocess.run(
        [bash_bin, "-n"],
        input=code,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    if proc.returncode != 0:
        return [
            {
                "status": "error",
                "tool": "bash -n",
                "lineno": 0,
                "offset": 0,
                "error": (proc.stderr or proc.stdout).strip() or "bash_syntax_error",
            }
        ]
    return []


def _check_js_syntax(code: str) -> list[dict[str, Any]]:
    node_bin = shutil.which("node")
    if not node_bin:
        return check_balanced_delimiters(code)
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=True) as tmp:
        tmp.write(code)
        tmp.flush()
        proc = subprocess.run(
            [node_bin, "--check", tmp.name],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    if proc.returncode != 0:
        return [
            {
                "status": "error",
                "tool": "node --check",
                "lineno": 0,
                "offset": 0,
                "error": (proc.stderr or proc.stdout).strip() or "js_syntax_error",
            }
        ]
    return []


class LanguageRegistry:
    """Registry of language adapters; any new language or MCP runner can register here."""

    def __init__(self) -> None:
        self._by_name: dict[str, LanguageSpec] = {}
        self._by_ext: dict[str, LanguageSpec] = {}
        self._register_defaults()

    def register(self, spec: LanguageSpec) -> None:
        self._by_name[spec.name.lower()] = spec
        for ext in spec.extensions:
            self._by_ext[ext.lower().lstrip(".")] = spec

    def detect(self, filename: str = "", language: str = "") -> LanguageSpec:
        if language and language.strip().lower() in self._by_name:
            return self._by_name[language.strip().lower()]
        if filename:
            ext = pathlib.Path(filename).suffix.lower().lstrip(".")
            if ext in self._by_ext:
                return self._by_ext[ext]
        return self._by_name["generic"]

    def supported_languages(self) -> list[str]:
        return sorted(self._by_name.keys())

    def _register_defaults(self) -> None:
        self.register(
            LanguageSpec(
                name="python",
                extensions=("py", "pyi"),
                extract_symbols=_extract_python_symbols,
                check_syntax=_check_python_syntax,
            )
        )
        self.register(
            LanguageSpec(
                name="rust",
                extensions=("rs",),
                extract_symbols=lambda src, fn: _extract_generic_symbols(src, fn, "rust"),
                check_syntax=check_balanced_delimiters,
            )
        )
        self.register(
            LanguageSpec(
                name="go",
                extensions=("go",),
                extract_symbols=lambda src, fn: _extract_generic_symbols(src, fn, "go"),
                check_syntax=check_balanced_delimiters,
            )
        )
        self.register(
            LanguageSpec(
                name="javascript",
                extensions=("js", "mjs", "cjs"),
                extract_symbols=lambda src, fn: _extract_generic_symbols(src, fn, "javascript"),
                check_syntax=_check_js_syntax,
            )
        )
        self.register(
            LanguageSpec(
                name="typescript",
                extensions=("ts", "tsx"),
                extract_symbols=lambda src, fn: _extract_generic_symbols(src, fn, "typescript"),
                check_syntax=check_balanced_delimiters,
            )
        )
        self.register(
            LanguageSpec(
                name="bash",
                extensions=("sh", "bash"),
                extract_symbols=lambda src, fn: _extract_generic_symbols(src, fn, "bash"),
                check_syntax=_check_bash_syntax,
            )
        )
        self.register(
            LanguageSpec(
                name="c",
                extensions=("c", "h"),
                extract_symbols=lambda src, fn: _extract_generic_symbols(src, fn, "c"),
                check_syntax=check_balanced_delimiters,
            )
        )
        self.register(
            LanguageSpec(
                name="cpp",
                extensions=("cpp", "cc", "cxx", "hpp"),
                extract_symbols=lambda src, fn: _extract_generic_symbols(src, fn, "cpp"),
                check_syntax=check_balanced_delimiters,
            )
        )
        self.register(
            LanguageSpec(
                name="sql",
                extensions=("sql",),
                extract_symbols=lambda src, fn: _extract_generic_symbols(src, fn, "sql"),
                check_syntax=check_balanced_delimiters,
            )
        )
        self.register(
            LanguageSpec(
                name="generic",
                extensions=(),
                extract_symbols=lambda src, fn: _extract_generic_symbols(src, fn, "generic"),
                check_syntax=check_balanced_delimiters,
            )
        )


DEFAULT_LANGUAGE_REGISTRY = LanguageRegistry()
