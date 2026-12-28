"""code_symbols: definitions and imports per language.

The symbol half of the code lane, split from code_lang so each file stays
under the repository's size invariant. Names and lines are what the parser or
a masked-text pattern actually matched; 'regex' means nesting is not known.
"""
from core_py.loud import fell_back as _fell_back
import ast
import json
import re

import code_lang
from code_lang import _mask, detect, lang_of


# ---------- symbols ----------

def _line_of(text, pos):
    return text.count("\n", 0, pos) + 1


def _ast_defs(code):
    defs, imports, notes = [], [], []
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as exc:
        return defs, imports, ["does not parse: %s" % exc]
    doc = (ast.get_docstring(tree) or "").strip().splitlines()
    if doc:
        notes.append("docstring: " + doc[0][:120])

    def walk(node, scope=None):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                defs.append({"kind": "class", "name": child.name,
                             "line": child.lineno})
                walk(child, child.name)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "method" if scope else "function"
                defs.append({"kind": kind, "name": child.name,
                             "line": child.lineno,
                             "scope": scope or "",
                             "args": len(child.args.args)})
                walk(child, scope)
            elif isinstance(child, ast.Import):
                for alias in child.names:
                    imports.append({"name": alias.name,
                                    "line": child.lineno})
            elif isinstance(child, ast.ImportFrom):
                mod = child.module or "."
                for alias in child.names:
                    imports.append({"name": "%s.%s" % (mod, alias.name),
                                    "line": child.lineno})
            else:
                walk(child, scope)

    walk(tree)
    return defs, imports, notes


_PATTERNS = {
    "javascript": [
        (r"\b(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*"
         r"([A-Za-z_$][\w$]*)", "function", 1),
        (r"\b(?:export\s+(?:default\s+)?)?class\s+([A-Za-z_$][\w$]*)",
         "class", 1),
        (r"\b(?:export\s+)?(?:interface|enum)\s+([A-Za-z_$][\w$]*)",
         "type", 1),
        (r"\b(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*=", "type", 1),
        (r"\b(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
         r"(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>",
         "function", 1),
        (r"\b(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
         r"(?:async\s+)?function", "function", 1),
    ],
    "typescript": [
        (r"\b(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*"
         r"([A-Za-z_$][\w$]*)", "function", 1),
        (r"\b(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+"
         r"([A-Za-z_$][\w$]*)", "class", 1),
        (r"\b(?:export\s+)?(?:interface|enum|namespace)\s+"
         r"([A-Za-z_$][\w$]*)", "type", 1),
        (r"\b(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*[=<]", "type", 1),
        (r"\b(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
         r"(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)"
         r"(?:\s*:\s*[^=]+)?\s*=>", "function", 1),
    ],
    "rust": [
        (r"\b(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?"
         r"(?:const\s+)?fn\s+([A-Za-z_]\w*)", "function", 1),
        (r"\b(?:pub(?:\([^)]*\))?\s+)?(?:struct|union)\s+(\w+)",
         "struct", 1),
        (r"\b(?:pub(?:\([^)]*\))?\s+)?enum\s+(\w+)", "enum", 1),
        (r"\b(?:pub(?:\([^)]*\))?\s+)?trait\s+(\w+)", "trait", 1),
        (r"\bimpl(?:<[^>]*>)?\s+(?:[\w:<>]+\s+for\s+)?(\w+)", "impl", 1),
        (r"\b(?:pub\s+)?mod\s+(\w+)", "module", 1),
    ],
    "go": [
        (r"(?m)^func\s+(?:\([^)]*\)\s*)?(\w+)", "function", 1),
        (r"(?m)^type\s+(\w+)\s+(\w+)", "type", 1),
        (r"(?m)^(?:var|const)\s+(\w+)", "variable", 1),
    ],
    "c": [
        (r"\b(?:struct|union|enum)\s+(\w+)", "type", 1),
        (r"\btypedef\b[^;]*?\b(\w+)\s*;", "type", 1),
        (r"(?m)^[ \t]*(?:static\s+|inline\s+|extern\s+|const\s+|unsigned\s+|"
         r"signed\s+|long\s+|short\s+)*[A-Za-z_][\w \t\*]*?\b"
         r"([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{", "function", 1),
    ],
    "cpp": [
        (r"\b(?:class|struct|union|enum(?:\s+class)?)\s+(\w+)",
         "type", 1),
        (r"\bnamespace\s+(\w+)", "namespace", 1),
        (r"(?m)^[ \t]*(?:template\s*<[^>]*>\s*)?(?:virtual\s+|static\s+|"
         r"inline\s+|constexpr\s+|explicit\s+)*[A-Za-z_~][\w:<>,&* \t]*?"
         r"([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{",
         "function", 1),
    ],
    "java": [
        (r"\b(?:public|protected|private)?\s*(?:static\s+)?(?:final\s+)?"
         r"(?:abstract\s+)?(?:class|interface|enum|record)\s+(\w+)",
         "type", 1),
        (r"\b(?:public|protected|private)\s+[^;{}()=]*?\s(\w+)\s*"
         r"\([^;{}]*\)\s*(?:throws [\w, .]+)?\s*\{", "method", 1),
    ],
    "kotlin": [
        (r"\b(?:data\s+|sealed\s+|abstract\s+|open\s+)?"
         r"(?:class|interface|object|enum\s+class)\s+(\w+)", "type", 1),
        (r"\bfun\s+(?:<[^>]*>\s*)?(?:[\w.]+\.)?(\w+)\s*\(",
         "function", 1),
        (r"\b(?:val|var)\s+(\w+)", "property", 1),
    ],
    "sql": [
        (r"(?is)\bCREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+)?"
         r"(TABLE|VIEW|INDEX|FUNCTION|TRIGGER|SCHEMA|TYPE)\s+"
         r"(?:IF\s+NOT\s+EXISTS\s+)?([\w.\"]+)", "definition", 2),
        (r"(?is)\bALTER\s+TABLE\s+([\w.\"]+)", "alter", 1),
        (r"(?is)\b(?:FROM|JOIN|INTO|UPDATE)\s+([A-Za-z_][\w.]*)",
         "reference", 1),
    ],
    "shell": [
        (r"(?m)^\s*(?:function\s+)?([A-Za-z_]\w*)\s*\(\)\s*\{?",
         "function", 1),
        (r"(?m)^\s*(?:export\s+)?([A-Za-z_]\w*)=", "variable", 1),
    ],
}

_IMPORTS = {
    "javascript": [(r"\bimport\s+[^;'\"]*from\s*['\"]([^'\"]+)", 1),
                   (r"\brequire\s*\(\s*['\"]([^'\"]+)", 1)],
    "typescript": [(r"\bimport\s+[^;'\"]*from\s*['\"]([^'\"]+)", 1),
                   (r"\brequire\s*\(\s*['\"]([^'\"]+)", 1)],
    "rust": [(r"\buse\s+([\w:]+)", 1)],
    "go": [(r"\bimport\s+(?:\(\s*)??\"([^\"]+)\"", 1),
           (r"(?m)^\s*\"([\w./-]+)\"\s*$", 1)],
    "c": [(r"#\s*include\s*[<\"]([^>\"]+)", 1)],
    "cpp": [(r"#\s*include\s*[<\"]([^>\"]+)", 1)],
    "java": [(r"\bimport\s+([\w.*]+)\s*;", 1)],
    "kotlin": [(r"\bimport\s+([\w.*]+)", 1)],
    "shell": [(r"(?m)^\s*(?:source|\.)\s+(\S+)", 1)],
    "python": [],
}

_NOT_DEFS = {"if", "for", "while", "switch", "catch", "return", "sizeof",
             "else", "do", "try", "case", "new", "delete", "throw", "when"}


def _regex_defs(code, lang):
    masked = _mask(code, lang)
    defs, imports, notes = [], [], []
    for rx, kind, group in _PATTERNS.get(lang, []):
        for m in re.finditer(rx, masked):
            name = m.group(group).strip()
            if not name or name.lower() in _NOT_DEFS:
                continue
            if kind == "definition":
                name = "%s %s" % (m.group(1).upper(), name)
            defs.append({"kind": kind, "name": name,
                         "line": _line_of(masked, m.start())})
    for rx, group in _IMPORTS.get(lang, []):
        for m in re.finditer(rx, masked):
            imports.append({"name": m.group(group),
                            "line": _line_of(masked, m.start())})
    return defs, imports, notes


def _html_facts(code):
    from html.parser import HTMLParser

    defs, imports, notes = [], [], []

    class _P(HTMLParser):
        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            line = self.getpos()[0]
            if attrs.get("id"):
                defs.append({"kind": "element", "name": "#" + attrs["id"],
                             "line": line, "tag": tag})
            for key in ("href", "src"):
                if attrs.get(key):
                    imports.append({"name": attrs[key], "line": line,
                                    "kind": key})
            if tag == "script" and attrs.get("src"):
                notes.append("script: " + attrs["src"][:100])
            if tag == "title" and not notes:
                notes.append("title element")

    parser = _P()
    try:
        parser.feed(code)
        parser.close()
    except Exception as exc:
        _fell_back()
        notes.append("parse stopped: %s" % exc)
    return defs, imports, notes


def _data_facts(code, lang):
    defs, imports, notes = [], [], []
    try:
        if lang == "json":
            data = json.loads(code)
        elif lang == "yaml":
            data = (code_lang.yaml.safe_load(code)
                    if code_lang.yaml is not None else None)
        elif lang == "toml":
            data = (code_lang.tomllib.loads(code)
                    if code_lang.tomllib is not None else None)
        else:
            data = None
    except Exception as exc:
        _fell_back()
        return defs, imports, ["does not parse: %s" % exc]
    if isinstance(data, dict):
        for key in list(data)[:40]:
            defs.append({"kind": "key", "name": str(key), "line": 0})
        notes.append("%d top-level key(s)" % len(data))
    elif isinstance(data, list):
        notes.append("%d item(s)" % len(data))
    return defs, imports, notes


def _markdown_facts(code):
    defs, imports, notes = [], [], []
    for i, line in enumerate(code.splitlines(), 1):
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            defs.append({"kind": "heading", "name": m.group(2).strip()[:120],
                         "line": i, "level": len(m.group(1))})
            continue
        m = re.match(r"^\s*```\s*([\w+#-]*)", line)
        if m:
            defs.append({"kind": "code-fence",
                         "name": m.group(1) or "plain", "line": i})
        for link in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)", line):
            imports.append({"name": link.group(2), "line": i,
                            "kind": "link"})
    notes.append("%d heading(s)" % sum(1 for d in defs
                                       if d["kind"] == "heading"))
    return defs, imports, notes


def _notebook_facts(code):
    defs, imports, notes = [], [], []
    try:
        data = json.loads(code)
    except ValueError as exc:
        return defs, imports, ["does not parse: %s" % exc]
    cells = data.get("cells") or []
    meta = data.get("metadata") or {}
    lang = (meta.get("language_info") or {}).get("name") \
        or (meta.get("kernelspec") or {}).get("language") or "python"
    notes.append("kernel: %s, %d cell(s)" % (lang, len(cells)))
    for i, cell in enumerate(cells):
        if not isinstance(cell, dict):
            continue
        kind = cell.get("cell_type") or "?"
        src = cell.get("source") or ""
        src = "".join(src) if isinstance(src, list) else str(src)
        first = next((s.strip() for s in src.splitlines()
                      if s.strip()), "")
        defs.append({"kind": "cell", "name": "%s %d: %s"
                     % (kind, i, first[:80]), "line": 0, "cell": i})
        if kind == "code":
            sub = symbols(src, lang)
            for d in sub["defs"]:
                d = dict(d)
                d["cell"] = i
                defs.append(d)
            imports += sub["imports"]
    return defs, imports, notes




def _css_facts(code):
    masked = _mask(code, "css")
    defs = []
    for m in re.finditer(r"([^{}]+)\{", masked):
        sel = m.group(1).strip().splitlines()
        if sel:
            defs.append({"kind": "selector", "name": sel[-1].strip()[:100],
                         "line": _line_of(masked, m.start())})
    for m in re.finditer(r"@[\w-]+", masked):
        defs.append({"kind": "at-rule", "name": m.group(0),
                     "line": _line_of(masked, m.start())})
    for m in re.finditer(r"(--[\w-]+)\s*:", masked):
        defs.append({"kind": "variable", "name": m.group(1),
                     "line": _line_of(masked, m.start())})
    return defs, [], ["%d selector(s)" % sum(1 for d in defs
                                            if d["kind"] == "selector")]


def symbols(code, target=""):
    """Definitions and imports for `code` as `target`.

    Returns {'lang', 'engine', 'defs', 'imports', 'notes'}. 'regex' means a
    masked-text pattern match: names and lines are real, nesting is not.
    """
    lang = lang_of(target) if target else detect("", code)["lang"]
    if lang == "python":
        defs, imports, notes = _ast_defs(code)
        engine = "ast"
    elif lang in ("html",):
        defs, imports, notes = _html_facts(code)
        engine = "parser"
    elif lang in ("json", "yaml", "toml"):
        defs, imports, notes = _data_facts(code, lang)
        engine = "parser"
    elif lang == "markdown":
        defs, imports, notes = _markdown_facts(code)
        engine = "scanner"
    elif lang == "notebook":
        defs, imports, notes = _notebook_facts(code)
        engine = "parser"
    elif lang == "css":
        defs, imports, notes = _css_facts(code)
        engine = "regex"
    elif lang in _PATTERNS:
        defs, imports, notes = _regex_defs(code, lang)
        engine = "regex"
    else:
        defs, imports, notes = [], [], ["no symbol engine"]
        engine = "none"
    return {"lang": lang, "engine": engine, "defs": defs[:200],
            "imports": imports[:100], "notes": notes}




#: Languages with an extractor, for the support matrix.
_SYMBOL_LANGS = frozenset(_PATTERNS) | {
    "python", "html", "json", "yaml", "toml", "markdown", "notebook", "css"}


def supports(lang):
    """True when symbols() has an extractor for this language."""
    return lang in _SYMBOL_LANGS
