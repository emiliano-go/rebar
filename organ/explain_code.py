"""The code recipe: a file, symbol or class explained from its own bytes.

Python is read with ``ast`` (signatures, docstrings, calls, methods); other
languages get a brace-matched outline, and a symbol search falls back to
ripgrep when only a name was given. Every quoted line comes from the file, and
the card is finalised by the copy gate before it is returned.
"""
from __future__ import annotations

from core_py import attest
from core_py.voice_lines import say
from core_py.loud import fell_back as _fell_back

import ast
import json
import os
import re

try:
    from .explain_card import (
        Card, Row, Section, Source, _SYMBOL_STOP, _block, _callers, _display, _file_token,
        _git_summary, _lang, _lines, _read_text, search)
except ImportError:  # flat: organ/ on sys.path
    from explain_card import (
        Card, Row, Section, Source, _SYMBOL_STOP, _block, _callers, _display, _file_token,
        _git_summary, _lang, _lines, _read_text, search)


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
        _fell_back()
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
        card.add(say(None, "explain.signature"), [Row(sig, Source(kind="file", label=path,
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
        card.add(say(None, "explain.docstring_top_comments"), rows)
    calls = _call_names(node)
    if calls:
        rows = [Row(name, Source(kind="file", label=path,
                                 path=_display(path, root), line=line))
                for name, line, _count in calls[:8]]
        card.add(say(None, "explain.key_calls_dependencies"), rows)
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
            card.add(say(None, "explain.methods"), rows)
    lines_of_def = range(node.lineno, (getattr(node, "end_lineno", node.lineno) or node.lineno) + 1)
    callers = _callers(name, root, exclude=(path, lines_of_def))
    if callers:
        rows = []
        for cpath, cline, ctext in callers:
            card.remember(ctext)
            rows.append(Row(ctext.strip(), Source(
                kind="file", label=cpath, path=_display(cpath, root), line=cline)))
        card.add(say(None, "explain.callers_first_five"), rows)
    commit = _git_summary(path, root)
    if commit:
        card.remember(commit)
        card.add(say(None, "explain.recent_git_commit"), [Row(commit, Source(
            kind="git", label="git log", path=_display(path, root)))])
    return True


def _py_outline(path, source, lines, tree, root, card):
    card.title = "Explain: %s" % _display(path, root)
    doc = ast.get_docstring(tree, clean=False)
    if doc:
        first = doc.strip().splitlines()[0]
        card.remember(doc)
        card.add(say(None, "explain.module_docstring"), [Row(first, Source(
            kind="file", label=path, path=_display(path, root), line=1))])
    imports = _import_lines(tree, lines)
    if imports:
        card.add(say(None, "explain.imports"), [Row(text, Source(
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
        card.add(say(None, "explain.signature"), [Row(header, Source(
            kind="file", label=path, path=_display(path, root), line=start + 1),
            block=True, lang=_lang(path))])
        comments = _leading_comments(lines, start + 1)
        if comments:
            card.add(say(None, "explain.docstring_top_comments"), [Row(c.strip(), Source(
                kind="file", label=path, path=_display(path, root), line=line))
                for line, c in comments])
        methods = [it for it in items
                   if it["start"] > start and it["end"] <= end
                   and it["kind"] in ("fn", "def", "function")]
        if methods:
            card.add(say(None, "explain.methods_members"), [Row(it["name"], Source(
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
            card.add(say(None, "explain.key_calls_dependencies"), rows)
        callers = _callers(symbol, root, exclude=(path, range(start + 1, end + 2)))
        if callers:
            rows = []
            for cpath, cline, ctext in callers:
                card.remember(ctext)
                rows.append(Row(ctext.strip(), Source(
                    kind="file", label=cpath, path=_display(cpath, root),
                    line=cline)))
            card.add(say(None, "explain.callers_first_five"), rows)
        commit = _git_summary(path, root)
        if commit:
            card.remember(commit)
            card.add(say(None, "explain.recent_git_commit"), [Row(commit, Source(
                kind="git", label="git log", path=_display(path, root)))])
        return True
    # whole file outline
    card.title = "Explain: %s" % _display(path, root)
    for item in items[:12]:
        sig = lines[item["start"]].strip()
        card.add(say(None, "explain.outline", what=attest.read("document", str(item["kind"])), name=attest.read("document", str(item["name"])), kind=attest.read("document", str(_lang(path) or "code"))),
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
        card.add(say(None, "explain.value"), [Row(type(data).__name__, Source(
            kind="file", label=path, path=_display(path, root), line=1))])
        return True
    rows = []
    for key, value in list(data.items())[:15]:
        line = next((i for i, ln in enumerate(_lines(source), 1)
                     if ('"%s"' % key) in ln), None)
        rows.append(Row(key, Source(kind="file", label=path,
                                    path=_display(path, root), line=line)))
    card.add(say(None, "explain.top_level_keys"), rows)
    return True


def _code_card(text, root=None, symbol=None):
    root = root or os.getcwd()
    token, path = _file_token(text, root)
    symbol = symbol or _symbol_hint(text, token)
    card = Card(title=say(None, "explain.explain"), kind="code")
    if not path:
        if symbol:
            return _symbol_search(text, symbol, root)
        card.abstained = True
        card.reason = say(None, "explain.no_local_file_or_symbol_was_named")
        card.trace["tried"] = [say(None, "explain.looked_for_a_code_file_path_in"),
                               say(None, "explain.looked_for_a_symbol_name")]
        return card
    source = _read_text(path)
    card.remember(source)
    lines = _lines(source)
    if not source.strip():
        card.abstained = True
        card.reason = say(None, "explain.the_file_is_empty_or_unreadable")
        return card
    ok = False
    if path.endswith(".py"):
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            card.add(say(None, "explain.parse_error"), [Row(lines[exc.lineno - 1] if exc.lineno and
                                         exc.lineno <= len(lines) else str(exc),
                                         Source(kind="file", label=path,
                                                path=_display(path, root),
                                                line=exc.lineno))])
            return card.finalize()
        if symbol:
            ok = _detail_python(path, source, lines, tree, symbol, root, card)
            if not ok:
                card.title = "Explain: %s" % _display(path, root)
                card.add(say(None, "explain.note"), prose=say(None, "explain.was_not_found_in_this_file_the", what=attest.read("document", str(symbol))))
        if not ok:
            ok = _py_outline(path, source, lines, tree, root, card)
    elif path.endswith((".json", ".jsonl")):
        ok = _json_outline(path, source, root, card)
    else:
        ok = _generic_detail(path, source, lines, symbol, root, card)
    if not ok:
        card.abstained = True
        card.reason = say(None, "explain.no_definition_or_outline_could_be_read", what=attest.read("document", str(_display(path, root))))
    return card.finalize()


def _definition_rows(symbol, root, limit=5):
    """[(path, line, text)] where a symbol is defined in the workspace."""
    pattern = (r"\b(?:def|class|fn|struct|enum|trait|function|impl)\s+%s\b"
               % re.escape(symbol))
    return search(pattern, root, limit=limit)


def _symbol_search(text, symbol, root):
    """A bare symbol: find its definition in the workspace, then explain it."""
    card = Card(title=say(None, "explain.explain_2", what=attest.read("document", str(symbol))), kind="code")
    rows = _definition_rows(symbol, root)
    if not rows:
        card.abstained = True
        card.reason = say(None, "explain.was_not_found_in_the_workspace", what=attest.read("document", str(symbol)))
        card.trace["tried"] = [say(None, "explain.ripgrep_python_search_for_a_definition_of", what=attest.read("document", str(symbol)))]
        return card
    path, _line, _text = rows[0]
    return _code_card("%s %s" % (path, symbol), root=root, symbol=symbol)

