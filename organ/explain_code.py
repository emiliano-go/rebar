"""The code recipe: a file, symbol or class explained from its own bytes.

Python is read with ``ast`` (signatures, docstrings, calls, methods); other
languages get a brace-matched outline, and a symbol search falls back to
ripgrep when only a name was given. Every quoted line comes from the file, and
the card is finalised by the copy gate before it is returned.
"""
from __future__ import annotations

import ast
import json
import os
import re

try:
    from .explain_card import (
        Card, Row, Section, Source, _SYMBOL_STOP, _block, _callers, _display, _file_token,
        _git_summary, _lang, _lines, _py_grep, _read_text, _rg)
except ImportError:  # flat: organ/ on sys.path
    from explain_card import (
        Card, Row, Section, Source, _SYMBOL_STOP, _block, _callers, _display, _file_token,
        _git_summary, _lang, _lines, _py_grep, _read_text, _rg)


# ------------------------------------------------------------------ code recipe

def _symbol_hint(text, file_token):
    """The symbol the prompt names, or "" for a whole-file request."""
    body = str(text or "").replace(file_token, " ") if file_token else str(text or "")
    patterns = (
        r"what does (?:the )?[`'\"]?([A-Za-z_]\w*)[`'\"]?(?:\s+(?:class|function|method))?\s+do\b",
        r"where (?:is|does) [`'\"]?([A-Za-z_]\w*)[`'\"]?\s+(?:defined|live|come from)",
        r"(?:the|a) ([A-Za-z_]\w*) (?:class|function|method)\b",
        r"`([A-Za-z_]\w*)`",
        r"explain (?:the )?[`'\"]?([A-Za-z_]\w*)[`'\"]?\s*(?:class|function|method)?\b",
    )
    for pattern in patterns:
        match = re.search(pattern, body, re.I)
        if match:
            word = match.group(1)
            if word.lower() not in _SYMBOL_STOP:
                return word
    return ""


def _py_defs(tree, source):
    """Top-level and class-level definitions as dicts, source order."""
    out = []

    def visit(node, depth, owner):
        for child in getattr(node, "body", []):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append({"name": child.name, "kind": "function",
                            "node": child, "owner": owner, "depth": depth})
            elif isinstance(child, ast.ClassDef):
                out.append({"name": child.name, "kind": "class",
                            "node": child, "owner": owner, "depth": depth})
                visit(child, depth + 1, child.name)
    visit(tree, 0, "")
    return out


def _py_signature(node, lines):
    """The def/class header, verbatim, without the body."""
    first = min([node.lineno] + [d.lineno for d in
                                getattr(node, "decorator_list", []) or []])
    start = first - 1
    body = getattr(node, "body", None) or []
    end = (body[0].lineno - 1) if body and body[0].lineno > node.lineno else node.lineno
    chunk = _block(lines, start, max(end, node.lineno))
    # a one-line def ("def f(x): return x") keeps its own line
    if not chunk.strip():
        chunk = lines[start] if start < len(lines) else ""
    return chunk.rstrip()


def _py_docstring(node):
    try:
        doc = ast.get_docstring(node, clean=False)
    except Exception:
        doc = None
    return doc or ""


def _leading_comments(lines, lineno):
    """[(line number, text)] for the contiguous comments above a definition."""
    out = []
    i = lineno - 2
    while i >= 0 and lines[i].strip().startswith("#"):
        out.append((i + 1, lines[i]))
        i -= 1
    return list(reversed(out))


def _call_names(node):
    """[(name, lineno, count)] for the calls made inside a definition."""
    seen = {}
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        func = child.func
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
        else:
            continue
        if name in ("print", "len", "str", "int", "float", "range", "enumerate",
                    "zip", "min", "max", "sum", "sorted", "list", "dict", "set",
                    "tuple", "isinstance", "getattr", "setattr", "super"):
            continue
        entry = seen.setdefault(name, [0, child.lineno])
        entry[0] += 1
        entry[1] = min(entry[1], child.lineno)
    return [(name, line, count)
            for name, (count, line) in sorted(seen.items(),
                                             key=lambda kv: (-kv[1][0], kv[1][1], kv[0]))]


def _import_lines(tree, lines):
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)) and node.lineno <= len(lines):
            out.append((node.lineno, lines[node.lineno - 1].strip()))
    out.sort()
    return out


def _detail_python(path, source, lines, tree, symbol, root, card):
    defs = _py_defs(tree, source)
    match = None
    if symbol:
        exact = [d for d in defs if d["name"] == symbol]
        match = exact[0] if exact else None
        if match is None:
            loose = [d for d in defs if d["name"].lower() == symbol.lower()]
            match = loose[0] if loose else None
    if match is None:
        return False
    node = match["node"]
    name, kind = match["name"], match["kind"]
    card.title = "Explain: %s (%s)" % (name, kind)
    sig = _py_signature(node, lines)
    if sig:
        span = (node.lineno, getattr(node, "end_lineno", node.lineno) or node.lineno)
        card.add("Signature", [Row(sig, Source(kind="file", label=path,
                                              path=_display(path, root),
                                              line=span[0]), block=True,
                                   lang="python")])
    doc = _py_docstring(node)
    comments = _leading_comments(lines, node.lineno)
    if doc or comments:
        rows = []
        for cline, comment in comments:
            rows.append(Row(comment.strip(), Source(
                kind="file", label=path, path=_display(path, root),
                line=cline)))
        if doc:
            first = doc.strip().splitlines()[0]
            rows.append(Row(first, Source(kind="file", label=path,
                                          path=_display(path, root),
                                          line=node.body[0].lineno)))
            card.remember(doc)
        card.add("Docstring / top comments", rows)
    calls = _call_names(node)
    if calls:
        rows = [Row(name, Source(kind="file", label=path,
                                 path=_display(path, root), line=line))
                for name, line, _count in calls[:8]]
        card.add("Key calls / dependencies", rows)
    if kind == "class":
        methods = [d for d in defs if d["owner"] == name]
        rows = []
        for method in methods[:12]:
            mdoc = _py_docstring(method["node"]).strip().splitlines()
            src = Source(kind="file", label=path, path=_display(path, root),
                         line=method["node"].lineno)
            rows.append(Row(method["name"], src))
            if mdoc:
                rows.append(Row(mdoc[0], src))
        if rows:
            card.add("Methods", rows)
    lines_of_def = range(node.lineno, (getattr(node, "end_lineno", node.lineno) or node.lineno) + 1)
    callers = _callers(name, root, exclude=(path, lines_of_def))
    if callers:
        rows = []
        for cpath, cline, ctext in callers:
            card.remember(ctext)
            rows.append(Row(ctext.strip(), Source(
                kind="file", label=cpath, path=_display(cpath, root), line=cline)))
        card.add("Callers (first five)", rows)
    commit = _git_summary(path, root)
    if commit:
        card.remember(commit)
        card.add("Recent git commit", [Row(commit, Source(
            kind="git", label="git log", path=_display(path, root)))])
    return True


def _py_outline(path, source, lines, tree, root, card):
    card.title = "Explain: %s" % _display(path, root)
    doc = ast.get_docstring(tree, clean=False)
    if doc:
        first = doc.strip().splitlines()[0]
        card.remember(doc)
        card.add("Module docstring", [Row(first, Source(
            kind="file", label=path, path=_display(path, root), line=1))])
    imports = _import_lines(tree, lines)
    if imports:
        card.add("Imports", [Row(text, Source(
            kind="file", label=path, path=_display(path, root), line=line))
            for line, text in imports[:12]])
    defs = [d for d in _py_defs(tree, source) if d["depth"] == 0]
    for item in defs[:12]:
        node = item["node"]
        sig = _py_signature(node, lines)
        head = "`%s` (%s)" % (item["name"], item["kind"])
        card.sections.append(Section(head, [Row(sig, Source(
            kind="file", label=path, path=_display(path, root),
            line=node.lineno), block=True, lang="python")]))
        doc = _py_docstring(node).strip().splitlines()
        if doc:
            card.remember(doc[0])
            card.sections[-1].rows.append(Row(doc[0], Source(
                kind="file", label=path, path=_display(path, root),
                line=node.body[0].lineno)))
    return bool(defs) or bool(doc)


_RS_ITEM = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(struct|enum|trait|impl|fn|mod|const|type|"
    r"class|def|function|interface)\s+([A-Za-z_]\w*)")
_RS_KEYWORD = re.compile(r"\b(?:struct|enum|trait|impl|fn|mod|class|def|function)\s+([A-Za-z_]\w*)")


def _generic_items(lines):
    """[(kind, name, start, end)] by brace matching, for non-Python files."""
    items = []
    for i, line in enumerate(lines):
        match = _RS_ITEM.match(line)
        if not match:
            continue
        kind, name = match.group(1), match.group(2)
        depth, end, opened = 0, i, False
        for j in range(i, len(lines)):
            depth += lines[j].count("{") - lines[j].count("}")
            if "{" in lines[j]:
                opened = True
            if opened and depth <= 0:
                end = j
                break
        else:
            end = i
        items.append({"kind": kind, "name": name, "start": i, "end": end})
    return items


def _rust_symbol(lines, items, symbol):
    """The best block for a symbol: a type's own block plus its impl."""
    exact = [it for it in items if it["name"] == symbol]
    if not exact:
        return None
    primary = exact[0]
    blocks = [primary]
    if primary["kind"] in ("struct", "enum", "trait", "class"):
        blocks += [it for it in items
                   if it["kind"] == "impl" and it["name"] == symbol]
    start = min(b["start"] for b in blocks)
    end = max(b["end"] for b in blocks)
    return start, end, primary["kind"]


def _generic_detail(path, source, lines, symbol, root, card):
    items = _generic_items(lines)
    if symbol:
        found = _rust_symbol(lines, items, symbol)
        if not found:
            return False
        start, end, kind = found
        card.title = "Explain: %s (%s)" % (symbol, kind)
        header = lines[start].strip()
        card.add("Signature", [Row(header, Source(
            kind="file", label=path, path=_display(path, root), line=start + 1),
            block=True, lang=_lang(path))])
        comments = _leading_comments(lines, start + 1)
        if comments:
            card.add("Docstring / top comments", [Row(c.strip(), Source(
                kind="file", label=path, path=_display(path, root), line=line))
                for line, c in comments])
        methods = [it for it in items
                   if it["start"] > start and it["end"] <= end
                   and it["kind"] in ("fn", "def", "function")]
        if methods:
            card.add("Methods / members", [Row(it["name"], Source(
                kind="file", label=path, path=_display(path, root),
                line=it["start"] + 1)) for it in methods[:12]])
        calls = []
        for i in range(start, end + 1):
            for name in re.findall(r"\b([A-Za-z_]\w*)\s*\(", lines[i]):
                if name not in (symbol, "if", "for", "while", "match", "return",
                                "Some", "None", "Self", "self"):
                    calls.append((name, i + 1))
        seen = set()
        rows = []
        for name, line in calls:
            if name in seen:
                continue
            seen.add(name)
            rows.append(Row(name, Source(kind="file", label=path,
                                         path=_display(path, root), line=line)))
            if len(rows) >= 8:
                break
        if rows:
            card.add("Key calls / dependencies", rows)
        callers = _callers(symbol, root, exclude=(path, range(start + 1, end + 2)))
        if callers:
            rows = []
            for cpath, cline, ctext in callers:
                card.remember(ctext)
                rows.append(Row(ctext.strip(), Source(
                    kind="file", label=cpath, path=_display(cpath, root),
                    line=cline)))
            card.add("Callers (first five)", rows)
        commit = _git_summary(path, root)
        if commit:
            card.remember(commit)
            card.add("Recent git commit", [Row(commit, Source(
                kind="git", label="git log", path=_display(path, root)))])
        return True
    # whole file outline
    card.title = "Explain: %s" % _display(path, root)
    for item in items[:12]:
        sig = lines[item["start"]].strip()
        card.add("%s `%s` (%s)" % (item["kind"], item["name"], _lang(path) or "code"),
                 [Row(sig, Source(kind="file", label=path,
                                  path=_display(path, root),
                                  line=item["start"] + 1),
                      block=True, lang=_lang(path))])
    return bool(items)


def _json_outline(path, source, root, card):
    try:
        data = json.loads(source)
    except ValueError:
        return False
    card.title = "Explain: %s" % _display(path, root)
    if not isinstance(data, dict):
        card.add("Value", [Row(type(data).__name__, Source(
            kind="file", label=path, path=_display(path, root), line=1))])
        return True
    rows = []
    for key, value in list(data.items())[:15]:
        line = next((i for i, ln in enumerate(_lines(source), 1)
                     if ('"%s"' % key) in ln), None)
        rows.append(Row(key, Source(kind="file", label=path,
                                    path=_display(path, root), line=line)))
    card.add("Top-level keys", rows)
    return True


def _code_card(text, root=None, symbol=None):
    root = root or os.getcwd()
    token, path = _file_token(text, root)
    symbol = symbol or _symbol_hint(text, token)
    card = Card(title="Explain", kind="code")
    if not path:
        if symbol:
            return _symbol_search(text, symbol, root)
        card.abstained = True
        card.reason = "no local file or symbol was named"
        card.trace["tried"] = ["looked for a code-file path in the request",
                               "looked for a symbol name"]
        return card
    source = _read_text(path)
    card.remember(source)
    lines = _lines(source)
    if not source.strip():
        card.abstained = True
        card.reason = "the file is empty or unreadable"
        return card
    ok = False
    if path.endswith(".py"):
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            card.add("Parse error", [Row(lines[exc.lineno - 1] if exc.lineno and
                                         exc.lineno <= len(lines) else str(exc),
                                         Source(kind="file", label=path,
                                                path=_display(path, root),
                                                line=exc.lineno))])
            return card.finalize()
        if symbol:
            ok = _detail_python(path, source, lines, tree, symbol, root, card)
            if not ok:
                card.title = "Explain: %s" % _display(path, root)
                card.add("Note", prose="`%s` was not found in this file; the "
                         "outline follows." % symbol)
        if not ok:
            ok = _py_outline(path, source, lines, tree, root, card)
    elif path.endswith((".json", ".jsonl")):
        ok = _json_outline(path, source, root, card)
    else:
        ok = _generic_detail(path, source, lines, symbol, root, card)
    if not ok:
        card.abstained = True
        card.reason = "no definition or outline could be read from %s" % _display(path, root)
    return card.finalize()


def _definition_rows(symbol, root, limit=5):
    """[(path, line, text)] where a symbol is defined in the workspace."""
    pattern = (r"\b(?:def|class|fn|struct|enum|trait|function|impl)\s+%s\b"
               % re.escape(symbol))
    rows = _rg(pattern, root, fixed=False, word=False, limit=limit)
    if not rows:
        rows = _py_grep(pattern, root, limit=limit)
    return rows


def _symbol_search(text, symbol, root):
    """A bare symbol: find its definition in the workspace, then explain it."""
    card = Card(title="Explain: %s" % symbol, kind="code")
    rows = _definition_rows(symbol, root)
    if not rows:
        card.abstained = True
        card.reason = "`%s` was not found in the workspace" % symbol
        card.trace["tried"] = ["ripgrep/python search for a definition of %s" % symbol]
        return card
    path, _line, _text = rows[0]
    return _code_card("%s %s" % (path, symbol), root=root, symbol=symbol)

