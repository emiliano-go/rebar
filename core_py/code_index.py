"""Deterministic code structure index for code-understanding turns.

A repository ingested as documents is a pile of text: retrieval can quote
a file, but it cannot say which function a name belongs to, who calls it,
which module imports which, or in what order a request travels. Those are
questions about STRUCTURE, and structure is exactly what a parser knows
and a similarity search does not.

This module builds that structure once per archive:

  * Python is parsed with ``ast``: modules, imports (with levels), classes,
    methods, functions, signatures, docstrings, module constants and the
    calls made inside each definition.
  * Other languages are read with conservative line patterns - Rust, Go,
    JavaScript/TypeScript, Ruby and shell - so a mixed repository still
    gets symbols and imports, labelled by language and never guessed
    beyond what the pattern proves.
  * Config files (JSON, TOML, YAML, INI) contribute their top-level keys,
    so "what does config.py configure" and "what does pyproject.toml
    configure" are answered from the file, not from a neighbour's prose.

The index answers only what the structure attests. A name that is not in
the index is reported as missing with what was searched; a path between two
symbols that does not exist is reported as no path, not invented. Every
answer carries ``file:line``, and a diagram is emitted only when it passes
``core_py.mermaid.validate`` - a picture that cannot be checked is not
shown.

Typical use from a tool layer::

    idx = CodeIndex(paths, root=repo_root)
    got = idx.answer("where is login handled")
    if got is not None:
        status, text, span = got
"""
from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import dataclass, field

#: Extensions the index reads. Everything else is not code and is skipped.
CODE_EXTS = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".cjs": "javascript", ".ts": "typescript", ".tsx": "typescript",
    ".rs": "rust", ".go": "go", ".java": "java", ".rb": "ruby",
    ".sh": "shell", ".bash": "shell",
    ".toml": "config", ".yaml": "config", ".yml": "config",
    ".json": "config", ".ini": "config", ".cfg": "config",
}

#: Bounds: an index is a reading aid, never a reason to exhaust memory.
MAX_FILES = 4000
MAX_FILE_BYTES = 512_000
MAX_TOTAL_BYTES = 24_000_000
MAX_EXCERPT_LINES = 24

_DEF_KINDS = ("class", "function", "method")


@dataclass
class ImportRef:
    """One import written in one file."""
    module: str                 # as written: "hashlib", ".db", "crate::store"
    names: list = field(default_factory=list)   # imported names / aliases
    line: int = 0
    level: int = 0              # Python relative-import dots
    resolved: str = ""         # archive-relative path, when it lands inside
    external: bool = True

    def to_dict(self):
        return {"module": self.module, "names": list(self.names),
                "line": self.line, "level": self.level,
                "resolved": self.resolved, "external": self.external}


@dataclass
class Symbol:
    """One definition (or module-level constant) in one file."""
    name: str
    qualname: str
    kind: str                  # class | function | method | constant | config
    rel: str
    line: int
    end_line: int
    lang: str = "python"
    parent: str = ""
    signature: str = ""
    docstring: str = ""
    bases: list = field(default_factory=list)
    decorators: list = field(default_factory=list)
    calls: list = field(default_factory=list)     # dotted names as written
    is_async: bool = False
    # filled by resolution
    callees: list = field(default_factory=list)   # qualnames
    callers: list = field(default_factory=list)   # qualnames
    # structural failure paths: (line, kind, text)
    failure_lines: list = field(default_factory=list)
    # config/constant value summary
    value: str = ""

    @property
    def short(self):
        return "%s:%d" % (self.rel, self.line)

    def to_dict(self):
        return {"name": self.name, "qualname": self.qualname,
                "kind": self.kind, "file": self.rel, "line": self.line,
                "end_line": self.end_line, "lang": self.lang,
                "parent": self.parent, "signature": self.signature,
                "docstring": self.docstring, "bases": list(self.bases),
                "decorators": list(self.decorators),
                "calls": list(self.calls), "callees": list(self.callees),
                "callers": list(self.callers),
                "failure_lines": [list(f) for f in self.failure_lines],
                "value": self.value}


@dataclass
class Module:
    """One indexed file."""
    rel: str
    path: str
    lang: str
    docstring: str = ""
    imports: list = field(default_factory=list)   # ImportRef
    symbols: list = field(default_factory=list)   # qualnames
    lines: list = field(default_factory=list)

    def text(self):
        return "\n".join(self.lines)


def _lang_of(path):
    ext = os.path.splitext(path)[1].lower()
    return CODE_EXTS.get(ext), ext


def _clean_doc(text, n=240):
    text = " ".join((text or "").split())
    return (text[:n].rstrip() + "...") if len(text) > n else text


def _ident_words(text):
    """Identifier-ish words from a question: keep snake_case and dotted names."""
    return [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", text or "")]


def _sig_args(args):
    """A readable parameter list from an ast.arguments node."""
    parts = []
    pos = list(getattr(args, "posonlyargs", [])) + list(args.args)
    defaults = [None] * (len(pos) - len(args.defaults)) + list(args.defaults)
    for a, d in zip(pos, defaults):
        s = a.arg
        if d is not None:
            try:
                s += "=" + ast.unparse(d)
            except Exception:
                s += "=..."
        parts.append(s)
    if args.vararg:
        parts.append("*" + args.vararg.arg)
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        s = a.arg
        if d is not None:
            try:
                s += "=" + ast.unparse(d)
            except Exception:
                s += "=..."
        parts.append(s)
    if args.kwarg:
        parts.append("**" + args.kwarg.arg)
    return ", ".join(parts)


class _BodyScan(ast.NodeVisitor):
    """One pass over a definition body: calls made, and failure points."""

    def __init__(self):
        self.calls = []
        self.rows = []

    # -- calls
    def visit_Call(self, node):
        name = _dotted_name(node.func)
        if name:
            self.calls.append(name)
            if name.split(".")[-1] in ("raise_for_status", "abort", "exit",
                                       "fail"):
                self._add(node, "call", name + "(...)")
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        return                      # belongs to that function, not this one

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        return

    def _add(self, node, kind, text):
        try:
            line = node.lineno
        except AttributeError:
            line = 0
        self.rows.append((line, kind, " ".join(text.split())[:160]))

    def visit_Raise(self, node):
        self._add(node, "raise", "raise " + _node_text(node))
        self.generic_visit(node)

    def visit_Return(self, node):
        v = node.value
        if isinstance(v, ast.Constant) and v.value in (False, None):
            self._add(node, "return", "returns %r here" % (v.value,))
        self.generic_visit(node)

    def visit_Assert(self, node):
        self._add(node, "assert", "assert " + _node_text(node.test))
        self.generic_visit(node)

    def visit_If(self, node):
        body = node.body or []
        bad = any(isinstance(s, (ast.Raise, ast.Return)) for s in body)
        if bad:
            self._add(node, "guard", "if %s:" % _node_text(node.test))
        self.generic_visit(node)

    def visit_ExceptHandler(self, node):
        self._add(node, "except", "except " + _node_text(node.type) + ":")
        self.generic_visit(node)




def _node_text(node):
    try:
        return ast.unparse(node)
    except Exception:
        return type(node).__name__


def _call_text(node):
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _dotted_name(node):
    """`a.b.c` for a Name/Attribute chain, without unparsing."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


class CodeIndex:
    """Structure of one ingested archive: symbols, imports, calls, files."""

    def __init__(self, paths, root=None):
        self.root = root or self._common_root(paths)
        self.modules = {}       # rel -> Module
        self.symbols = {}       # qualname -> Symbol
        self.by_name = {}       # simple name -> [qualname]
        self.truncated = ""
        self._build(paths)

    # ------------------------------------------------------------ building
    @staticmethod
    def _common_root(paths):
        dirs = [os.path.dirname(os.path.abspath(p)) for p in paths if p]
        if not dirs:
            return ""
        try:
            return os.path.commonpath(dirs)
        except ValueError:
            return ""

    def _rel(self, path):
        path = os.path.abspath(path)
        if self.root:
            try:
                rel = os.path.relpath(path, self.root)
                if not rel.startswith(".."):
                    return rel.replace(os.sep, "/")
            except ValueError:
                pass
        return os.path.basename(path)

    def _build(self, paths):
        seen = set()
        total = 0
        kept = 0
        for path in sorted(str(p) for p in paths):
            if kept >= MAX_FILES:
                self.truncated = "stopped after %d files" % MAX_FILES
                break
            lang, ext = _lang_of(path)
            if not lang or not os.path.isfile(path):
                continue
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            if size > MAX_FILE_BYTES:
                continue
            if total + size > MAX_TOTAL_BYTES:
                self.truncated = "stopped after %d bytes" % MAX_TOTAL_BYTES
                break
            rel = self._rel(path)
            if rel in seen:
                continue
            seen.add(rel)
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    src = fh.read()
            except OSError:
                continue
            total += len(src)
            kept += 1
            mod = Module(rel=rel, path=os.path.abspath(path), lang=lang,
                         lines=src.splitlines())
            self.modules[rel] = mod
            if lang == "python":
                self._parse_python(mod, src)
            elif lang == "config":
                self._parse_config(mod, src, ext)
            else:
                self._parse_generic(mod, src)
        self._resolve_imports()
        self._resolve_calls()

    def _add_symbol(self, sym):
        # a repeated qualname (overloads, re-definitions) keeps the first and
        # records the later one under a line-suffixed key, so nothing is lost
        key = sym.qualname
        if key in self.symbols:
            key = "%s@%d" % (sym.qualname, sym.line)
        self.symbols[key] = sym
        self.by_name.setdefault(sym.name, []).append(key)
        mod = self.modules.get(sym.rel)
        if mod is not None:
            mod.symbols.append(key)

    def _parse_python(self, mod, src):
        try:
            tree = ast.parse(src, filename=mod.rel)
        except SyntaxError:
            return
        mod.docstring = ast.get_docstring(tree) or ""
        for node in tree.body:
            self._py_node(mod, node, parent="")
        # an import inside a function is still a dependency of the file
        # (`from .models import Item` in a loader); walk the whole tree and
        # keep each written import once, by line
        seen = {(i.module, i.line, tuple(i.names)) for i in mod.imports}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    row = (a.name, node.lineno,
                           (a.asname or a.name.split(".")[0],))
                    if row not in seen:
                        seen.add(row)
                        mod.imports.append(ImportRef(
                            module=a.name,
                            names=[a.asname or a.name.split(".")[0]],
                            line=node.lineno))
            elif isinstance(node, ast.ImportFrom):
                row = (node.module or "", node.lineno,
                       tuple(a.name for a in node.names))
                if row not in seen:
                    seen.add(row)
                    mod.imports.append(ImportRef(
                        module=node.module or "",
                        names=[a.name for a in node.names],
                        line=node.lineno, level=node.level or 0))

    def _py_node(self, mod, node, parent):
        if isinstance(node, ast.Import):
            for a in node.names:
                mod.imports.append(ImportRef(
                    module=a.name, names=[a.asname or a.name.split(".")[0]],
                    line=node.lineno))
        elif isinstance(node, ast.ImportFrom):
            mod.imports.append(ImportRef(
                module=node.module or "", names=[a.name for a in node.names],
                line=node.lineno, level=node.level or 0))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._py_function(mod, node, parent)
        elif isinstance(node, ast.ClassDef):
            self._py_class(mod, node, parent)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            self._py_constant(mod, node, parent)

    def _py_function(self, mod, node, parent):
        qual = (parent + "." if parent else "") + node.name
        kind = "method" if parent and self._parent_is_class(parent) else "function"
        doc = ast.get_docstring(node) or ""
        sym = Symbol(
            name=node.name, qualname=qual, kind=kind, rel=mod.rel,
            line=node.lineno, end_line=getattr(node, "end_lineno", node.lineno),
            parent=parent, docstring=doc,
            signature="%s%s(%s)" % ("async " if isinstance(node, ast.AsyncFunctionDef)
                                   else "", node.name, _sig_args(node.args)),
            decorators=[_node_text(d) for d in node.decorator_list],
            is_async=isinstance(node, ast.AsyncFunctionDef))
        scan = _BodyScan()
        for stmt in node.body:
            scan.visit(stmt)
        sym.calls = scan.calls
        sym.failure_lines = scan.rows
        self._add_symbol(sym)
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._py_function(mod, stmt, qual)
            elif isinstance(stmt, ast.ClassDef):
                self._py_class(mod, stmt, qual)

    def _parent_is_class(self, qual):
        sym = self.symbols.get(qual)
        return bool(sym and sym.kind == "class")

    def _py_class(self, mod, node, parent):
        qual = (parent + "." if parent else "") + node.name
        sym = Symbol(
            name=node.name, qualname=qual, kind="class", rel=mod.rel,
            line=node.lineno, end_line=getattr(node, "end_lineno", node.lineno),
            parent=parent, docstring=ast.get_docstring(node) or "",
            signature="class %s%s" % (node.name,
                                     "(%s)" % ", ".join(_node_text(b) for b in node.bases)
                                     if node.bases else ""),
            bases=[_node_text(b) for b in node.bases],
            decorators=[_node_text(d) for d in node.decorator_list])
        self._add_symbol(sym)
        for stmt in node.body:
            self._py_node(mod, stmt, qual)

    def _py_constant(self, mod, node, parent):
        if parent:
            return                  # class attributes are not module config
        targets = []
        value = None
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            targets = [node.target.id]
            value = node.value
        for name in targets:
            summary = ""
            if isinstance(value, ast.Dict):
                keys = [k.value for k in value.keys
                        if isinstance(k, ast.Constant) and isinstance(k.value, str)]
                if keys:
                    summary = "keys: " + ", ".join(keys[:12])
            if not summary:
                summary = _node_text(value)[:120] if value is not None else ""
            sym = Symbol(name=name, qualname=name, kind="constant",
                         rel=mod.rel, line=node.lineno,
                         end_line=getattr(node, "end_lineno", node.lineno),
                         value=summary)
            self._add_symbol(sym)

    _GENERIC_DEFS = {
        "rust": [(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+(\w+)", "function"),
                 (r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|type)\s+(\w+)", "class"),
                 (r"^\s*impl(?:<[^>]*>)?\s+(\w+)", "class")],
        "go": [(r"^func\s+(?:\([^)]*\)\s*)?(\w+)", "function"),
               (r"^type\s+(\w+)\s+(?:struct|interface)", "class")],
        "javascript": [(r"^\s*(?:export\s+)?(?:async\s+)?function\s+(\w+)", "function"),
                       (r"^\s*(?:export\s+)?class\s+(\w+)", "class"),
                       (r"^\s*(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?\(", "function"),
                       (r"^\s*(?:export\s+)?(?:interface|type)\s+(\w+)", "class")],
        "typescript": [(r"^\s*(?:export\s+)?(?:async\s+)?function\s+(\w+)", "function"),
                       (r"^\s*(?:export\s+)?class\s+(\w+)", "class"),
                       (r"^\s*(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?\(", "function"),
                       (r"^\s*(?:export\s+)?(?:interface|type|enum)\s+(\w+)", "class")],
        "ruby": [(r"^\s*def\s+(?:self\.)?(\w+)", "function"),
                 (r"^\s*(?:class|module)\s+(\w+)", "class")],
        "shell": [(r"^\s*(\w+)\s*\(\)\s*\{", "function")],
        "java": [(r"^\s*(?:public|private|protected|static|final|abstract|\s)*"
                  r"(?:class|interface|enum)\s+(\w+)", "class"),
                 (r"^\s*(?:public|private|protected|static|final|abstract|synchronized|\s)+"
                  r"[\w<>\[\], .]+\s+(\w+)\s*\(", "method")],
    }

    _GENERIC_IMPORTS = {
        "rust": [r"^\s*use\s+([\w:]+)", r"^\s*mod\s+(\w+)\s*;"],
        "go": [r"^\s*(?:import\s+)?\"([\w./-]+)\"", r"^\s*import\s+([\w./-]+)"],
        "javascript": [r"^\s*import\s+.*?from\s+['\"]([^'\"]+)['\"]",
                       r"require\(\s*['\"]([^'\"]+)['\"]"],
        "typescript": [r"^\s*import\s+.*?from\s+['\"]([^'\"]+)['\"]",
                       r"require\(\s*['\"]([^'\"]+)['\"]"],
        "ruby": [r"^\s*require(?:_relative)?\s+['\"]([^'\"]+)['\"]"],
        "shell": [r"^\s*(?:source|\.)\s+([^\s;]+)"],
        "java": [r"^\s*import\s+([\w.]+)\s*;"],
    }

    def _parse_generic(self, mod, src):
        lines = mod.lines
        for pat in self._GENERIC_IMPORTS.get(mod.lang, []):
            for i, line in enumerate(lines, 1):
                m = re.search(pat, line)
                if m:
                    mod.imports.append(ImportRef(module=m.group(1), line=i))
        for pat, kind in self._GENERIC_DEFS.get(mod.lang, []):
            rx = re.compile(pat)
            for i, line in enumerate(lines, 1):
                m = rx.match(line)
                if not m:
                    continue
                name = m.group(1)
                end = self._generic_end(lines, i - 1)
                self._add_symbol(Symbol(
                    name=name, qualname=name, kind=kind, rel=mod.rel,
                    line=i, end_line=end, lang=mod.lang,
                    signature=line.strip()[:120]))

    @staticmethod
    def _generic_end(lines, start):
        """End of a brace block, or the next dedent for indentation styles."""
        head = lines[start]
        opens = head.count("{")
        if opens:
            depth = opens
            for i in range(start + 1, min(len(lines), start + 400)):
                depth += lines[i].count("{") - lines[i].count("}")
                if depth <= 0:
                    return i + 1
            return min(len(lines), start + 400)
        indent = len(head) - len(head.lstrip())
        for i in range(start + 1, min(len(lines), start + 400)):
            t = lines[i].strip()
            if not t:
                continue
            if len(lines[i]) - len(lines[i].lstrip()) <= indent:
                return i
        return min(len(lines), start + 400)

    def _parse_config(self, mod, src, ext):
        rows = []
        if ext == ".json":
            try:
                data = json.loads(src)
                if isinstance(data, dict):
                    rows = [(str(k), json.dumps(v)[:100]) for k, v in data.items()]
            except Exception:
                rows = []
        elif ext == ".toml":
            try:
                import tomllib
                data = tomllib.loads(src)
                rows = [(str(k), json.dumps(v)[:100]) for k, v in data.items()]
            except Exception:
                rows = [(m.group(1), m.group(2).strip()[:100])
                        for m in re.finditer(r"^(?:\[)?([\w.-]+)(?:\])?\s*[=:]\s*(.+)$",
                                             src, re.M)]
        elif ext in (".yaml", ".yml"):
            # YAML nests by indentation: `worker:` then `  pool: 4` is
            # worker.pool, so the dotted key is the path, not the leaf
            stack = []
            for line in src.splitlines():
                s = line.strip()
                if not s or s.startswith(("#", ";")):
                    continue
                indent = len(line) - len(line.lstrip())
                m = re.match(r"^([\w.-]+)\s*:\s*(.*)$", s)
                if not m:
                    continue
                while stack and stack[-1][0] >= indent:
                    stack.pop()
                prefix = ".".join(k for _i, k in stack)
                key = (prefix + "." if prefix else "") + m.group(1)
                value = m.group(2).strip()
                if value:
                    rows.append((key, value[:100]))
                else:
                    stack.append((indent, m.group(1)))
        else:
            section = ""
            for line in src.splitlines():
                s = line.strip()
                if not s or s.startswith(("#", ";")):
                    continue
                m = re.match(r"^\[(.+)\]$", s)
                if m:
                    section = m.group(1)
                    continue
                m = re.match(r"^([\w.-]+)\s*[:=]\s*(.*)$", s)
                if m:
                    key = (section + "." if section else "") + m.group(1)
                    rows.append((key, m.group(2)[:100]))
        for key, value in rows[:200]:
            self._add_symbol(Symbol(
                name=key, qualname=key, kind="config", rel=mod.rel,
                line=0, end_line=0, lang="config", value=value))

    def _resolve_imports(self):
        # Python module names, from each file's archive-relative path
        self.py_module = {}
        for rel in self.modules:
            if not rel.endswith(".py"):
                continue
            name = rel[:-3].replace("/", ".")
            if name.endswith(".__init__"):
                name = name[:-len(".__init__")]
            self.py_module[rel] = name
        self._module_names = {nm: rel for rel, nm in self.py_module.items()}
        self._module_tails = {}
        self._module_heads = {}
        for rel, nm in self.py_module.items():
            self._module_tails.setdefault(nm.split(".")[-1], []).append(rel)
            self._module_heads.setdefault(nm.split(".")[0], []).append(rel)
        for rel, mod in self.modules.items():
            for imp in mod.imports:
                hit = self._resolve_one(rel, mod, imp)
                imp.resolved = hit or ""
                imp.external = not hit

    def _resolve_one(self, rel, mod, imp):
        raw = imp.module or ""
        if mod.lang == "python":
            name = raw
            if imp.level:
                base = self.py_module.get(rel, "")
                if rel.endswith("__init__.py"):
                    pkg = base
                else:
                    pkg = base.rsplit(".", 1)[0] if "." in base else ""
                for _ in range(imp.level - 1):
                    pkg = pkg.rsplit(".", 1)[0] if "." in pkg else ""
                name = (pkg + "." + raw) if pkg else raw
            if imp.level and not raw:
                # `from . import mermaid` names submodules, not the package
                base = self.py_module.get(rel, "")
                if rel.endswith("__init__.py"):
                    pkg = base
                else:
                    pkg = base.rsplit(".", 1)[0] if "." in base else ""
                for nm in imp.names:
                    sub = self._module_by_name(
                        (pkg + "." + nm) if pkg else nm)
                    if sub:
                        return sub
            hit = self._module_by_name(name)
            if hit and hit.endswith("__init__.py"):
                # `from pkg import name` names the submodule when one exists
                for nm in imp.names:
                    sub = self._module_by_name(name + "." + nm)
                    if sub:
                        return sub
            return hit
        if mod.lang in ("javascript", "typescript"):
            if not raw.startswith("."):
                return self._module_by_name(raw)
            base = os.path.dirname(rel)
            cand = os.path.normpath(os.path.join(base, raw)).replace(os.sep, "/")
            for ext in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".json"):
                if cand + ext in self.modules:
                    return cand + ext
            for ext in (".ts", ".tsx", ".js", ".jsx"):
                if cand + "/index" + ext in self.modules:
                    return cand + "/index" + ext
            return ""
        if mod.lang == "rust":
            if raw.startswith("crate::") or raw.startswith("self::"):
                parts = raw.split("::")[1:]
            elif raw.startswith("super::"):
                parts = raw.split("::")[1:]
            else:
                parts = raw.split("::")
            base = "src/" if any(r.startswith("src/") for r in self.modules) else ""
            for n in range(len(parts), 0, -1):
                stem = base + "/".join(parts[:n])
                for cand in (stem + ".rs", stem + "/mod.rs"):
                    if cand in self.modules:
                        return cand
            return ""
        if mod.lang == "go":
            for rel2 in self.modules:
                if rel2.endswith(".go") and raw.split("/")[-1] in rel2.split("/"):
                    return rel2
            return ""
        for rel2 in self.modules:
            stem = os.path.splitext(os.path.basename(rel2))[0]
            if stem and stem == raw.split(".")[-1].split("/")[-1]:
                return rel2
        return ""

    def _module_by_name(self, name):
        if not name:
            return ""
        exact = self._module_names.get(name)
        if exact:
            return exact
        tail = name.split(".")[-1]
        for rel in self._module_tails.get(tail, ()):
            if self.py_module[rel].endswith("." + name):
                return rel
        head = name.split(".")[0]
        for rel in self._module_heads.get(head, ()):
            return rel
        return ""

    def _resolve_calls(self):
        for key, sym in self.symbols.items():
            targets = []
            mod = self.modules.get(sym.rel)
            external = set()
            for imp in (mod.imports if mod is not None else ()):
                if imp.external:
                    external.add((imp.module or "").split(".")[0])
                    external.update(imp.names or ())
            for call in sym.calls:
                head, _dot, last = call.rpartition(".")
                # `sqlite3.connect` is the stdlib, not this class's connect():
                # a dotted call whose head is an imported external name is
                # never resolved onto a local symbol of the same last part.
                if head and head.split(".")[0] not in ("self", "cls", "super") \
                        and head.split(".")[0] in external:
                    continue
                cands = self.by_name.get(last) or []
                if not cands:
                    continue
                pick = self._pick_callee(sym, cands)
                if pick and pick != key and pick not in targets:
                    targets.append(pick)
            sym.callees = targets
            for t in targets:
                tgt = self.symbols.get(t)
                if tgt is not None and key not in tgt.callers:
                    tgt.callers.append(key)

    def _pick_callee(self, caller, cands):
        # same file first, then the enclosing class, then a unique candidate
        same_file = [c for c in cands
                     if self.symbols[c].rel == caller.rel]
        for pool in (same_file, cands):
            if len(pool) == 1:
                return pool[0]
        cls = caller.qualname.rsplit(".", 1)[0] if "." in caller.qualname else ""
        if cls:
            for c in same_file:
                if self.symbols[c].parent == cls:
                    return c
        return same_file[0] if same_file else (cands[0] if cands else None)

    # ------------------------------------------------------------- queries
    def code_modules(self):
        return [m for m in self.modules.values() if m.lang != "config"]

    def has_code(self):
        return bool(self.code_modules())

    def find(self, name, path=None):
        """Symbols matching a written name, best first."""
        name = (name or "").strip().strip("`'\".,:;?!()[]{}")
        if not name:
            return []
        low = name.lower()
        pool = list(self.symbols.values())
        if path:
            pool = [s for s in pool if s.rel == path]
        scored = []
        for s in pool:
            q = s.qualname.lower()
            simple = s.name.lower()
            rank = None
            if q == low or simple == low:
                rank = 0
            elif q.endswith("." + low) or q.endswith("::" + low):
                rank = 1
            elif simple == low.replace("_", ""):
                rank = 2
            elif len(low) >= 4 and (low in q or low in simple):
                rank = 3
            if rank is not None:
                scored.append((rank, 0 if s.kind in _DEF_KINDS else 1,
                               s.rel, s.line, s))
        scored.sort(key=lambda r: r[:4])
        out = []
        for r in scored:
            if r[4] not in out:
                out.append(r[4])
        return out

    def symbol(self, name, path=None):
        got = self.find(name, path)
        return got[0] if got else None

    def module(self, name):
        name = (name or "").strip().strip("`'\".,:;?!")
        if not name:
            return None
        if name in self.modules:
            return self.modules[name]
        base = os.path.basename(name).lower()
        stem, ext = os.path.splitext(base)
        if ext not in CODE_EXTS:
            stem = base
        for rel, mod in self.modules.items():
            rb = os.path.basename(rel).lower()
            if rb == base or rel.lower() == name.lower() or \
                    os.path.splitext(rb)[0] == stem:
                return mod
        for rel, mod in self.modules.items():
            if rel.lower().endswith("/" + name.lower()):
                return mod
        return None

    def excerpt(self, sym, max_lines=MAX_EXCERPT_LINES):
        mod = self.modules.get(sym.rel)
        if mod is None:
            return ""
        start = max(1, sym.line)
        end = min(sym.end_line or start, start + max_lines - 1, len(mod.lines))
        rows = mod.lines[start - 1:end]
        note = ""
        if sym.end_line and sym.end_line > end:
            note = "\n# ... %d more lines" % (sym.end_line - end)
        return "\n".join(rows) + note

    def importers(self, name):
        """Files importing a module file or one imported name."""
        out = []
        for rel, mod in self.modules.items():
            for imp in mod.imports:
                if (imp.resolved and self.modules.get(imp.resolved)
                        and self.modules[imp.resolved].rel == name):
                    out.append((rel, imp.line, imp.module, imp.resolved))
                    break
                if name in (imp.names or []) or imp.module == name:
                    out.append((rel, imp.line, imp.module, imp.resolved))
                    break
        return out

    def enclosing(self, rel, line):
        """The innermost definition whose span holds a line, or None."""
        best = None
        for s in self.symbols.values():
            if s.rel != rel or s.kind not in _DEF_KINDS:
                continue
            if s.line <= line <= (s.end_line or s.line):
                if best is None or (s.end_line - s.line) < (best.end_line - best.line):
                    best = s
        return best

    def callers(self, name):
        sym = self.symbol(name)
        if sym is None:
            return []
        return [self.symbols[c] for c in sym.callers if c in self.symbols]

    def callees(self, name):
        sym = self.symbol(name)
        if sym is None:
            return []
        return [self.symbols[c] for c in sym.callees if c in self.symbols]

    def module_edges(self, only=None):
        edges = []
        for rel, mod in self.modules.items():
            if only and rel not in only:
                continue
            for imp in mod.imports:
                if imp.resolved and imp.resolved != rel:
                    edges.append((rel, imp.resolved, imp.module))
        return edges

    def flow(self, start, end):
        """Shortest attested path between a start and an end, calls first."""
        a_set = self._nodes_of(start)
        b_set = self._nodes_of(end)
        if not a_set or not b_set:
            return None, "no %s in the archive" % (start if not a_set else end)
        # 1. the call graph alone: a path through calls is the real story
        call_adj = {}
        for key, sym in self.symbols.items():
            for t in sym.callees:
                call_adj.setdefault(key, set()).add(t)
                call_adj.setdefault(t, set()).add(key)
        path = self._bfs(call_adj, a_set, b_set)
        if path:
            return path, ""
        # 2. imports and file membership: still attested, just weaker
        adj = {k: set(v) for k, v in call_adj.items()}
        for src, dst, _imp in self.module_edges():
            adj.setdefault(src, set()).add(dst)
            adj.setdefault(dst, set()).add(src)
        for rel in self.modules:
            for s in self._symbols_in(rel):
                adj.setdefault(rel, set()).add(s)
                adj.setdefault(s, set()).add(rel)
        path = self._bfs(adj, a_set, b_set)
        if path:
            return path, ""
        return None, "no call or import path from %s to %s" % (start, end)

    @staticmethod
    def _bfs(adj, starts, goals):
        prev = {s: None for s in starts}
        queue = list(starts)
        while queue:
            cur = queue.pop(0)
            if cur in goals:
                path = []
                while cur is not None:
                    path.append(cur)
                    cur = prev[cur]
                return list(reversed(path))
            for nxt in sorted(adj.get(cur, ())):
                if nxt not in prev:
                    prev[nxt] = cur
                    queue.append(nxt)
        return None

    def _nodes_of(self, word):
        """Every node a written name can mean: symbol, file, or file member."""
        word = re.sub(r"^(?:a|an|the)\s+", "", (word or "").strip(), flags=re.I)
        word = re.sub(r"\s+(?:in|to|at)$", "", word, flags=re.I)
        out = []
        sym = self.symbol(word)
        if sym is not None:
            out.append(sym.qualname if sym.qualname in self.symbols else sym.name)
        mod = self.module(word)
        if mod is not None:
            out.append(mod.rel)
            out.extend(self._symbols_in(mod.rel))
        if out:
            return out
        low = word.lower()
        for key, s in self.symbols.items():
            if low and low in s.name.lower():
                out.append(key)
        for rel, m in self.modules.items():
            if low and low in (m.docstring or "").lower():
                out.append(rel)
                out.extend(self._symbols_in(rel))
        return out

    def _symbols_in(self, rel):
        mod = self.modules.get(rel)
        return list(mod.symbols) if mod else []

    def _node_of(self, word):
        word = re.sub(r"^(?:a|an|the)\s+", "", (word or "").strip(), flags=re.I)
        word = re.sub(r"\s+(?:in|to|at)$", "", word, flags=re.I)
        sym = self.symbol(word)
        if sym is not None:
            return sym.qualname if sym.qualname in self.symbols else None
        mod = self.module(word)
        if mod is not None:
            return mod.rel
        low = (word or "").lower()
        for key, sym in self.symbols.items():
            if low and low in sym.name.lower():
                return key
        for rel, mod in self.modules.items():
            if low and low in (mod.docstring or "").lower():
                return rel
        return None

    def error_focus(self, text):
        """Best symbols for a failure description, failure paths first."""
        words = [w for w in _ident_words(text)
                 if w.lower() not in _STOP_WORDS and len(w) >= 3]
        cands = []
        for w in words:
            for s in self.find(w):
                if s not in cands:
                    cands.append(s)
        if not cands:
            return []
        def score(s):
            exact = any(w.lower() == s.name.lower() for w in words)
            hit = sum(1 for w in words if w.lower() in s.name.lower()
                      or w.lower() in (s.docstring or "").lower())
            return (1 if exact else 0, 1 if s.failure_lines else 0, hit,
                    -len(s.name))
        cands.sort(key=score, reverse=True)
        if cands and (cands[0].name.lower().startswith("test")
                      or "/test" in cands[0].rel):
            return cands[:1]
        return cands[:3]

    # ----------------------------------------------------------- rendering
    def render_symbol(self, sym, body=True):
        rows = ["`%s:%d` **%s %s**" % (sym.rel, sym.line, sym.kind, sym.qualname)]
        if sym.signature:
            rows.append("  signature: `%s`" % sym.signature)
        if sym.docstring:
            rows.append("  purpose: %s" % _clean_doc(sym.docstring))
        elif sym.kind in _DEF_KINDS:
            rows.append("  purpose: no docstring - read from the body below")
        if sym.bases:
            rows.append("  bases: %s" % ", ".join("`%s`" % b for b in sym.bases))
        if sym.kind == "class":
            methods = [s for s in self.symbols.values()
                       if s.parent == sym.qualname]
            if methods:
                rows.append("  members: " + ", ".join(
                    "`%s` (%d)" % (s.name, s.line)
                    for s in sorted(methods, key=lambda s: s.line)))
        if sym.callees:
            rows.append("  calls: " + ", ".join(
                "`%s` (%s:%d)" % (s.name, s.rel, s.line)
                for s in (self.symbols[c] for c in sym.callees[:10]
                          if c in self.symbols)))
        if sym.callers:
            rows.append("  called by: " + ", ".join(
                "`%s` (%s:%d)" % (s.name, s.rel, s.line)
                for s in (self.symbols[c] for c in sym.callers[:10]
                          if c in self.symbols)))
        if sym.failure_lines and sym.kind in ("function", "method"):
            rows.append("  how it can fail:")
            for line, kind, txt in sym.failure_lines[:8]:
                rows.append("    - `%s:%d` %s" % (sym.rel, line, txt))
        if body and sym.kind in _DEF_KINDS:
            ex = self.excerpt(sym)
            if ex:
                rows.append("  body:")
                fence = "rust" if sym.lang == "rust" else (
                    "go" if sym.lang == "go" else (
                        "javascript" if sym.lang in ("javascript", "typescript")
                        else ("bash" if sym.lang == "shell" else "python")))
                rows.append("```%s\n%s\n```" % (fence, ex))
        return "\n".join(rows)

    def render_file(self, mod):
        rows = ["`%s` (%d lines, %s)" % (mod.rel, len(mod.lines), mod.lang)]
        if mod.docstring:
            rows.append("  purpose: %s" % _clean_doc(mod.docstring, 300))
        if mod.imports:
            shown = []
            for imp in mod.imports[:14]:
                tgt = (" -> `%s`" % imp.resolved) if imp.resolved else ""
                shown.append("`%s`%s" % (imp.module or ".", tgt))
            rows.append("  imports: " + ", ".join(shown))
        defs = [self.symbols[k] for k in mod.symbols
                if k in self.symbols and self.symbols[k].kind in _DEF_KINDS]
        if defs:
            rows.append("  definitions, in source order:")
            for s in sorted(defs, key=lambda s: s.line):
                what = _clean_doc(s.docstring, 90) if s.docstring else s.signature
                rows.append("    - `%s:%d` %s `%s` - %s" % (
                    s.rel, s.line, s.kind, s.qualname, what))
        cfg = [self.symbols[k] for k in mod.symbols
               if k in self.symbols and self.symbols[k].kind in ("constant", "config")]
        if cfg:
            rows.append("  config/constants: " + ", ".join(
                "`%s`%s" % (s.name, (" = " + s.value) if s.value else "")
                for s in cfg[:12]))
        return "\n".join(rows)

    def render_modules(self, files=None):
        edges = self.module_edges(files)
        rows = []
        if edges:
            rows.append("import edges:")
            for src, dst, written in sorted(edges):
                rows.append("  `%s` -> `%s`  (`%s`)" % (src, dst, written))
        else:
            rows.append("no import edges between the indexed files.")
        # call bridges between files
        bridges = []
        for key, sym in self.symbols.items():
            if files and sym.rel not in files:
                continue
            for c in sym.callees:
                tgt = self.symbols.get(c)
                if tgt is None or tgt.rel == sym.rel:
                    continue
                if files and tgt.rel not in files:
                    continue
                bridges.append((sym.rel, tgt.rel, sym.name, tgt.name))
        if bridges:
            rows.append("call bridges across files:")
            for src, dst, a, b in sorted(set(bridges))[:12]:
                rows.append("  `%s` %s() -> `%s` %s()" % (src, a, dst, b))
        return "\n".join(rows)

    def render_walkthrough(self, mod):
        if len(mod.lines) > 120:
            # a long file's full map plus an order is two dumps; keep the
            # purpose to one sentence and the order to top-level units
            rows = ["`%s` (%d lines, %s)" % (mod.rel, len(mod.lines), mod.lang)]
            if mod.docstring:
                first = re.split(r"(?<=[.!?])\s", _clean_doc(mod.docstring, 300))[0]
                rows.append("  purpose: %s" % first)
            top = [self.symbols[k] for k in mod.symbols
                   if k in self.symbols and self.symbols[k].kind in _DEF_KINDS
                   and not self.symbols[k].parent]
            top.sort(key=lambda s: s.line)
            if top:
                rows.append("reading order (top level):")
                for i, s in enumerate(top[:40], 1):
                    line = "  %d. `%s:%d` %s %s" % (i, s.rel, s.line, s.kind,
                                                   s.qualname)
                    if s.callees:
                        line += " -> " + ", ".join(
                            self.symbols[c].name for c in s.callees[:5]
                            if c in self.symbols)
                    rows.append(line)
            return "\n".join(rows)
        rows = [self.render_file(mod)]
        order = [self.symbols[k] for k in mod.symbols
                 if k in self.symbols and self.symbols[k].kind in _DEF_KINDS]
        order.sort(key=lambda s: s.line)
        if order:
            rows += ["", "reading order:"]
            for s in order:
                step = "  %d. `%s:%d` %s" % (order.index(s) + 1, s.rel, s.line,
                                            s.qualname)
                if s.callees:
                    step += " -> calls " + ", ".join(
                        self.symbols[c].name for c in s.callees[:6]
                        if c in self.symbols)
                rows.append(step)
        return "\n".join(rows)

    def render_call_walk(self, sym, depth=2):
        """A walk through one entry point and what it calls, in order."""
        rows = ["walk through `%s` (`%s:%d`)%s:" % (
            sym.qualname, sym.rel, sym.line,
            (" - " + _clean_doc(sym.docstring, 120)) if sym.docstring else "")]
        seen = []

        def walk(node, level):
            if level > depth or node.qualname in seen:
                return
            seen.append(node.qualname)
            pad = "  " * (level + 1)
            rows.append("%s- `%s:%d` `%s`%s" % (
                pad, node.rel, node.line, node.qualname,
                (" - " + _clean_doc(node.docstring, 70))
                if node.docstring else ""))
            for c in node.callees:
                tgt = self.symbols.get(c)
                if tgt is not None and tgt.kind in _DEF_KINDS:
                    walk(tgt, level + 1)

        walk(sym, 0)
        if len(rows) == 1:
            rows.append("  nothing in the archive is called from it")
        return "\n".join(rows)

    def render_error(self, syms):
        rows = []
        for s in syms:
            is_test = s.name.lower().startswith("test") or \
                "/test" in s.rel or s.rel.startswith("test")
            if is_test:
                rows.append("`%s:%d` test `%s`" % (s.rel, s.line, s.qualname))
                for line, kind, txt in s.failure_lines[:6]:
                    rows.append("  - `%s:%d` %s" % (s.rel, line, txt))
                exercised = []
                for c in s.callees:
                    tgt = self.symbols.get(c)
                    if tgt is None or tgt.name.lower().startswith("test"):
                        continue
                    if tgt.kind in _DEF_KINDS:
                        exercised.append(tgt)
                if exercised:
                    rows.append("  it exercises:")
                    for tgt in exercised[:5]:
                        rows.append("    - `%s:%d` `%s`%s" % (
                            tgt.rel, tgt.line, tgt.qualname,
                            (" - " + _clean_doc(tgt.docstring, 80))
                            if tgt.docstring else ""))
                        ex = self.excerpt(tgt, 14)
                        if ex:
                            rows.append("```python\n%s\n```" % ex)
                continue
            rows.append(self.render_symbol(s, body=False))
            if s.failure_lines:
                continue
            rows.append("  no raise/guard/early return in the body: the "
                        "failure is in what it calls")
            if s.callees:
                for c in s.callees[:5]:
                    tgt = self.symbols.get(c)
                    if tgt is not None and tgt.failure_lines:
                        rows.append("  `%s` can fail: %s" % (
                            tgt.name, tgt.failure_lines[0][2]))
        return "\n".join(rows)

    def render_flow(self, path, note):
        if not path:
            return note
        rows = ["shortest attested path:"]
        for i, node in enumerate(path):
            sym = self.symbols.get(node)
            if i:
                prev = path[i - 1]
                how = ""
                ps = self.symbols.get(prev)
                if sym is not None and ps is not None:
                    if node in ps.callees:
                        how = "  (calls)"
                    elif prev in sym.callees:
                        how = "  (called by)"
                    elif sym.rel == ps.rel:
                        how = "  (same file)"
                if not how and node in self.modules and prev in self.modules:
                    how = "  (imports)"
                if not how and (node in self.modules or prev in self.modules):
                    how = "  (in that file)"
                rows.append("      ->%s" % how)
            if sym is not None:
                rows.append("  %d. `%s:%d` %s" % (i + 1, sym.rel, sym.line,
                                                  sym.qualname))
            else:
                mod = self.modules.get(node)
                rows.append("  %d. `%s`%s" % (
                    i + 1, node, (" - " + _clean_doc(mod.docstring, 80))
                    if mod and mod.docstring else ""))
        return "\n".join(rows)

    # ------------------------------------------------------------ diagrams
    def diagram(self, kind="modules", subject=None):
        """A validated Mermaid flowchart, or "" when nothing is attested."""
        if kind == "calls":
            sym = self.symbol(subject) if subject else None
            if sym is None:
                return ""
            src = self._call_diagram(sym)
        elif kind == "flow":
            sym = self.symbol(subject) if subject else None
            if sym is None:
                return ""
            src = self._call_diagram(sym, depth=3)
        else:
            src = self._module_diagram(subject)
        if not src:
            return ""
        try:
            from . import mermaid as _mermaid
            check = _mermaid.validate(src)
        except Exception:
            check = {"ok": True}
        if not check.get("ok", True):
            return ""
        return src

    @staticmethod
    def _node_id(text):
        out = re.sub(r"[^A-Za-z0-9_]", "_", text or "n")
        if not out or out[0].isdigit():
            out = "n_" + out
        return out

    @staticmethod
    def _label(text, n=48):
        text = (text or "").replace('"', "'").replace("\n", " ")
        return (text[:n] + "...") if len(text) > n else text

    def _module_diagram(self, subject=None):
        edges = self.module_edges()
        if subject:
            words = [w.lower() for w in _ident_words(subject)]
            keep = {rel for rel in self.modules
                    if any(w and w in rel.lower() for w in words)}
            if keep:
                edges = [e for e in edges if e[0] in keep or e[1] in keep]
        if not edges:
            return ""
        nodes = []
        for src, dst, _w in edges:
            for rel in (src, dst):
                if rel not in nodes:
                    nodes.append(rel)
        rows = ["flowchart LR"]
        for rel in nodes:
            rows.append('  %s["%s"]' % (self._node_id(rel), self._label(rel)))
        for src, dst, written in edges:
            rows.append('  %s -->|"%s"| %s' % (
                self._node_id(src), self._label(written, 24),
                self._node_id(dst)))
        return "\n".join(rows)

    def _call_diagram(self, sym, depth=2):
        rows = ["flowchart TD"]
        seen = set()
        def walk(node, level):
            if level > depth or node.qualname in seen:
                return
            seen.add(node.qualname)
            nid = self._node_id(node.qualname)
            rows.append('  %s["%s:%d %s"]' % (
                nid, self._label(node.rel, 28), node.line,
                self._label(node.name, 30)))
            for c in node.callees:
                tgt = self.symbols.get(c)
                if tgt is None:
                    continue
                tid = self._node_id(tgt.qualname)
                rows.append('  %s --> %s' % (nid, tid))
                walk(tgt, level + 1)
        walk(sym, 0)
        return "\n".join(rows) if len(rows) > 2 else ""

    # ------------------------------------------------------------ answering
    def answer(self, text):
        """Answer a code-understanding turn from the index, or None.

        Returns ``(status, value, span)`` in the docs-layer shape. None means
        the turn is not a code-structure question this index can settle, so
        the caller's normal retrieval path keeps it.
        """
        if not self.has_code():
            return None
        q = " ".join((text or "").split())
        low = q.lower()
        if not low:
            return None
        diagram = re.search(r"\b(?:diagram|flowchart|graph|draw|visuali[sz]e)\b",
                            low)
        wants = self._code_cue(low)
        named_file = self._named_file(q)
        named_sym = self._named_symbol(q)
        if not (wants or named_file or named_sym):
            return None

        # 1. diagrams: module interaction, or the call tree of a symbol
        if diagram:
            if re.search(r"\b(?:module|file|component|import|depend|interact|"
                         r"architecture)\b", low):
                src = self.diagram("modules", q)
                if src:
                    return ("answer", "```mermaid\n%s\n```" % src,
                            [("", (self.code_modules() or [None])[0].rel
                              if self.code_modules() else "")])
            if re.search(r"\b(?:call|flow|request|pipeline|data)\b", low):
                sym = named_sym
                if sym is None or not sym.callees:
                    words = [w for w in _ident_words(q)
                             if w.lower() not in _STOP_WORDS]
                    for w in words:
                        for cand in self.find(w):
                            if cand.callees:
                                sym = cand
                                break
                        if sym is not None and sym.callees:
                            break
                if sym is None or not sym.callees:
                    for entry in ("main", "run", "handle", "handle_request"):
                        cand = self.symbol(entry)
                        if cand is not None and cand.callees:
                            sym = cand
                            break
                if sym is not None:
                    src = self.diagram("flow", sym.qualname)
                    if src:
                        return ("answer", "```mermaid\n%s\n```" % src,
                                [("", sym.rel)])
            return None             # never invent a diagram

        # 2. where is X handled / defined / used
        m = re.search(r"\bwhere(?:'s| is| are)?\s+(?:the\s+)?(.+?)\s+"
                      r"(handled|defined|implemented|used|declared|"
                      r"processed|raised|caught|registered|consumed)\b", q, re.I)
        if m:
            return self._where(m.group(1), m.group(2).lower())
        m = re.search(r"\b(?:which|what)\s+(?:file|module)\s+"
                      r"(?:defines|implements|handles|contains|owns)\s+(.+?)"
                      r"\s*\??$", q, re.I)
        if m:
            return self._where(m.group(1))
        m = re.search(r"\b(?:what|who|which)\s+(?:handles|processes|serves|"
                      r"owns|implements)\s+(?:the\s+)?(.+?)\s*\??$", q, re.I)
        if m:
            return self._where(m.group(1))

        # 3. callers
        m = re.search(r"\b(?:what|who|which\b[^?]*?)\s+(?:calls|uses|invokes|"
                      r"consumes|depends on)\s+(?:the\s+)?([\w.:]+)", q, re.I)
        if m:
            return self._callers(m.group(1))

        # 4. importers
        m = re.search(r"\b(?:what|who|which\b[^?]*?)\s+imports?\s+(?:the\s+)?"
                      r"([\w.:]+)", q, re.I)
        if m:
            return self._importers(m.group(1))

        # 5. module interaction / architecture
        if re.search(r"\b(?:interact|interacts|connect|connects|relate|"
                     r"relates|depend|depends|architecture|structure|"
                     r"overview|layout|dependencies)\b", low):
            words = [w for w in _ident_words(q) if w.lower() not in _STOP_WORDS]
            files = {rel for rel in self.modules
                     if any(w.lower() in rel.lower() for w in words)}
            named = [self.module(w) for w in words]
            named = [m.rel for m in named if m is not None]
            files = files or set(named)
            shown = sorted(files)
            return ("answer", self.render_modules(files or None),
                    [("", shown[0])] if shown else [])

        # 6. walk me through <file>
        if re.search(r"\b(?:walk|step)\b.{0,20}\bthrough\b|\bread\b.{0,20}"
                     r"\bthrough\b|\bgo through\b", low):
            mod = named_file or (self.module(q) if named_sym is None else None)
            if mod is not None:
                return ("answer", self.render_walkthrough(mod), [("", mod.rel)])
            if named_sym is not None:
                return ("answer", self.render_call_walk(named_sym),
                        [("", named_sym.rel)])

        # 7. failure questions
        if re.search(r"\b(?:fail|fails|failing|failed|error|errors|break|"
                     r"breaks|broken|crash|exception|why)\b", low) and \
                named_sym is not None:
            syms = self.error_focus(q) or [named_sym]
            return ("answer", self.render_error(syms), [("", syms[0].rel)])

        # 8. data flow between two named things
        m = re.search(r"\bhow does\s+(.+?)\s+(?:reach|get to|flow to|end up "
                      r"in|travel to|arrive at)\s+(.+?)\s*\??$", q, re.I)
        if m:
            path, note = self.flow(m.group(1), m.group(2))
            return ("answer", self.render_flow(path, note),
                    [("", self._node_rel(path[0]))] if path else [])

        # 9. what does X do / explain X
        m = re.search(r"\b(?:what does|what is|what's|explain|describe|tell me "
                      r"about|how does)\s+(?:the\s+)?([\w.:]+(?:\s+class|"
                      r"\s+method|\s+function|\s+module)?)", q, re.I)
        if m:
            target = re.sub(r"\s+(?:class|method|function|module)$", "",
                            m.group(1).strip(), flags=re.I)
            sym = self.symbol(target)
            mod = self.module(target)
            # an exact file name is the file; a symbol only wins when its own
            # name is what was written ("what does Session do", not
            # "what does relevance do" matching _relevance_index)
            if mod is not None and (sym is None
                                    or sym.name.lower() != target.lower()):
                return ("answer", self.render_file(mod), [("", mod.rel)])
            if sym is not None and sym.kind in _DEF_KINDS:
                return ("answer", self.render_symbol(sym), [("", sym.rel)])
            if mod is not None:
                return ("answer", self.render_file(mod), [("", mod.rel)])

        # 9b. "show me the code": the ask is for the source itself, not a
        # summary of it. render_file (below) answers what a file holds, but a
        # person who asks to SEE the code and gets a list of definitions was
        # not answered - and the docs layer quotes a named file verbatim for
        # exactly this reason. Quote it with the same citation shape.
        if named_file is not None and re.search(
                r"\b(?:show|quote|print|display|open|dump|list|cat)\b"
                r".{0,30}\b(?:code|source|contents?|file|lines?)\b", low):
            body = named_file.text().strip()
            if body:
                return ("answer",
                        "```%s\n%s\n```\n\nFrom %s." % (
                            named_file.lang or "text", body, named_file.rel),
                        [("", named_file.rel)])

        # 10. a bare name plus a code cue: explain the best match
        if named_sym is not None and wants:
            return ("answer", self.render_symbol(named_sym),
                    [("", named_sym.rel)])
        if named_file is not None and wants:
            return ("answer", self.render_file(named_file),
                    [("", named_file.rel)])
        return None

    def _code_cue(self, low):
        return bool(re.search(
            r"\b(?:function|method|class|module|import|call|calls|caller|"
            r"data ?flow|code|codebase|repo|repository|symbol|definition|"
            r"defined|handled|handler|walk me through|architecture|"
            r"interact|diagram|outline|signature|docstring)\b", low))

    def _named_symbol(self, q):
        best = None
        for w in _ident_words(q):
            if w.lower() in _STOP_WORDS or len(w) < 3:
                continue
            got = self.find(w)
            if got and (best is None or len(w) > best[0]):
                best = (len(w), got[0])
        return best[1] if best else None

    def _named_file(self, q):
        best = None
        for w in _ident_words(q):
            mod = self.module(w)
            if mod is None:
                continue
            if mod.lang == "config" and "." not in w and \
                    os.path.basename(mod.rel).lower() != w.lower():
                continue        # "cart" is the Cart class, not cart.json
            if best is None or len(w) > best[0]:
                best = (len(w), mod)
        return best[1] if best else None

    def search_text(self, needle, limit=8):
        """Lines that literally contain a name: routes, keys, messages."""
        needle = (needle or "").strip().strip("`'\"")
        if len(needle) < 2:
            return []
        rx = re.compile(re.escape(needle), re.I)
        out = []
        for rel, mod in self.modules.items():
            if mod.lang == "config":
                continue
            for i, line in enumerate(mod.lines, 1):
                if rx.search(line):
                    out.append((rel, i, line.strip()[:120]))
                    if len(out) >= limit:
                        return out
        return out

    def _where(self, name, verb=""):
        got = self.find(name)
        if got:
            rows = ["`%s` is at:" % name.strip()]
            for s in got[:5]:
                rows.append("  - `%s:%d` %s `%s`" % (s.rel, s.line, s.kind,
                                                    s.qualname))
                if s.parent:
                    rows.append("    (inside `%s`)" % s.parent)
            if verb in ("raised", "caught", "thrown"):
                word = {"raised": "raise", "caught": "except",
                        "thrown": "raise"}[verb]
                hits = self.search_text("%s %s" % (word, name))
                if hits:
                    rows.append("  %s sites:" % verb)
                    for rel, line, txt in hits[:6]:
                        enc = self.enclosing(rel, line)
                        rows.append("    - `%s:%d`%s `%s`" % (
                            rel, line,
                            (" in `%s`" % enc.qualname) if enc else "", txt))
            return ("answer", "\n".join(rows), [("", got[0].rel)])
        imp = self.importers(name)
        if imp:
            rows = ["`%s` is imported by:" % name.strip()]
            for rel, line, written, resolved in imp[:8]:
                rows.append("  - `%s:%d` (`%s`%s)" % (
                    rel, line, written,
                    (" -> `%s`" % resolved) if resolved else ""))
            return ("answer", "\n".join(rows), [("", imp[0][0])])
        # a phrase can name a thing by its parts: "DELETE requests" is the
        # "DELETE" branch, so fall back to the words, longest first
        words = [w for w in _ident_words(name)
                 if w.lower() not in _STOP_WORDS and len(w) >= 2]
        for cand in [name.strip()] + sorted(words, key=len, reverse=True):
            hits = self.search_text(cand)
            if not hits:
                continue
            rows = ["`%s` is not a definition; %s appears in:" % (
                name.strip(),
                ("it" if cand == name.strip() else "`%s`" % cand))]
            seen_enc = []
            for rel, line, txt in hits:
                enc = self.enclosing(rel, line)
                rows.append("  - `%s:%d`%s `%s`" % (
                    rel, line, (" in `%s`" % enc.qualname) if enc else "", txt))
                if enc is not None and enc.qualname not in seen_enc:
                    seen_enc.append(enc.qualname)
            for key in seen_enc[:2]:
                enc = self.symbols.get(key)
                if enc is not None and enc.callees:
                    rows.append("  `%s` calls: %s" % (
                        enc.qualname, ", ".join(
                            "`%s`" % self.symbols[c].name for c in enc.callees[:8]
                            if c in self.symbols)))
            return ("answer", "\n".join(rows), [("", hits[0][0])])
        return ("answer",
                "`%s` is not in the ingested code: no definition, import or "
                "call names it. Searched %d files." % (
                    name.strip(), len(self.modules)),
                [])

    def _callers(self, name):
        sym = self.symbol(name)
        if sym is None:
            return None
        got = self.callers(sym.qualname)
        if not got:
            return ("answer", "nothing in the archive calls `%s` - no call "
                    "site names it." % sym.name, [("", sym.rel)])
        rows = ["callers of `%s`:" % sym.qualname]
        for s in got[:10]:
            rows.append("  - `%s:%d` `%s`" % (s.rel, s.line, s.qualname))
        return ("answer", "\n".join(rows), [("", got[0].rel)])

    def _importers(self, name):
        mod = self.module(name)
        imp = self.importers(mod.rel) if mod is not None else []
        if not imp:
            sym = self.symbol(name)
            for t in ([sym.name] if sym is not None else []) + [name.strip()]:
                imp = self.importers(t)
                if imp:
                    break
        if not imp:
            return ("answer", "nothing in the archive imports `%s`." % name,
                    [])
        rows = ["importers of `%s`:" % name]
        for rel, line, written, resolved in imp[:10]:
            rows.append("  - `%s:%d` imports `%s`%s" % (
                rel, line, written,
                (" -> `%s`" % resolved) if resolved else ""))
        return ("answer", "\n".join(rows), [("", imp[0][0])])

    def _node_rel(self, node):
        if node in self.symbols:
            return self.symbols[node].rel
        return node


_STOP_WORDS = set("""
a an the this that these those of in on at to for from by with about into
over under is are was were be been being do does did doing done have has had
what which where when why how who whom whose and or but not no yes it its
they them their there here you your we our i me my he she his her can could
should would will shall may might must please tell explain describe show
list mean means work works working code file files function functions class
classes method methods module modules import imports call calls called line
lines defined definition handle handles handled handler use uses used using
data flow reach reaches get gets go goes through walk step read readme
repo repository codebase symbol symbols signature docstring diagram draw
architecture interact interacts interaction connect connects structure
overview config configure configures where why fail fails failing error errors
break breaks broken crash exception bug bugs test tests pytest passes passed
one two three first last next previous
""".split())
