"""Model-side repo-review agent over harness-provided MCP tools.

The harness only supplies tool definitions and executes the calls this model
asks for.  This module owns the *multi-step* part: clone, list the tree, read
source files one at a time, then answer with a grounded architecture review.
State is kept on the controller between HTTP requests so any harness that
speaks the ordinary OpenAI tool-call protocol can drive it.

It is intentionally source-first: no docs or pre-built index are required.
Every statement in the final review is derived from filenames, imports and
symbols actually read through the tools.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import ast
from core_py.voice_lines import say
import hashlib
import json
import os
import re
import sys

extract_target = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.turn_intent', 'extract_target')

# Compatibility alias for callers that still import the old private helper.
_target_from_text = extract_target
_MAX_FILES = 12

_CODE_EXTS = (
    ".py", ".rs", ".go", ".js", ".jsx", ".ts", ".tsx", ".java", ".kt",
    ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".rb", ".php", ".swift",
    ".sh", ".toml", ".json", ".yml", ".yaml",
)
_SKIP_PARTS = {
    ".git", "node_modules", "vendor", "dist", "build", "target",
    "__pycache__", "coverage", ".next", ".venv", "venv", "docs", "doc",
}


def _fn(tool):
    if not isinstance(tool, dict):
        return None
    f = tool.get("function")
    if isinstance(f, dict) and f.get("name"):
        return f
    if tool.get("name"):
        return tool
    return None


def _tool_name(tool):
    f = _fn(tool)
    return str((f or {}).get("name") or "")


def _props(tool):
    f = _fn(tool) or {}
    schema = f.get("parameters") or f.get("inputSchema") or {}
    props = schema.get("properties") if isinstance(schema, dict) else None
    return props if isinstance(props, dict) else {}


def _text_of(tool):
    f = _fn(tool) or {}
    return ("%s %s" % (f.get("name") or "", f.get("description") or "")).lower()


def _find_tool(tools, role):
    best = None
    best_score = 0
    for tool in tools or []:
        f = _fn(tool)
        if f is None:
            continue
        name = str(f.get("name") or "").lower()
        desc = str(f.get("description") or "").lower()
        text = "%s %s" % (name, desc)
        props = set(_props(tool))
        score = 0
        if role == "clone":
            if "clone" in name:
                score += 10
            elif "clone" in desc:
                score += 6
            if props & {"url", "repo_url", "repository_url", "remote_url", "uri",
                        "repository", "repo", "source"}:
                score += 3
        elif role == "tree":
            if name.endswith("_tree") or name in ("tree", "ls", "list_files",
                                                  "list_directory"):
                score += 10
            if any(w in desc for w in ("list files", "file tree", "tree of",
                                       "list directory", "directory tree")):
                score += 6
            if "read" in name or "read" in desc:
                score -= 3
            if "clone" in name:
                score -= 5
        elif role == "read":
            if any(w in name for w in ("repo_read", "read_file", "read_text",
                                       "get_file", "file_read", "cat_file")):
                score += 10
            if any(w in desc for w in ("read one", "read a file", "file contents",
                                       "read file", "read text file")):
                score += 6
            if "write" in name or "delete" in name:
                score -= 5
        if score > best_score:
            best, best_score = tool, score
    return best


def _pick(props, aliases):
    for alias in aliases:
        if alias in props:
            return alias
    lower = {str(k).lower(): k for k in props}
    for alias in aliases:
        if alias in lower:
            return lower[alias]
    return None


def _call_id(state, name, args):
    raw = "%s|%s|%s|%s" % (state.get("key", ""), state.get("step", 0),
                            name, json.dumps(args, sort_keys=True))
    return "call_rebar_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _call(tool, args, state):
    name = _tool_name(tool)
    state["step"] = int(state.get("step", 0)) + 1
    return {"id": _call_id(state, name, args), "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def _clone_args(tool, target):
    props = _props(tool)
    if "owner" in props and "repo" in props and "/" in target:
        owner, repo = target.strip("/").split("/", 1)
        return {"owner": owner, "repo": repo}
    key = _pick(props, ("url", "repo_url", "repository_url", "remote_url",
                        "uri", "remote", "repository", "repo", "source"))
    if key:
        return {key: target}
    # Last resort: a single free-form string parameter.
    for name, spec in props.items():
        if isinstance(spec, dict) and spec.get("type") == "string":
            return {name: target}
    return {"url": target}


def _path_args(tool, path):
    props = _props(tool)
    key = _pick(props, ("path", "repo_path", "repository_path", "directory",
                        "dir", "root", "workspace", "repository", "repo"))
    if key:
        return {key: path}
    for name, spec in props.items():
        if isinstance(spec, dict) and spec.get("type") == "string":
            return {name: path}
    return {}


def _read_args(tool, path, rel):
    props = _props(tool)
    if "path" in props and "file" in props:
        return {"path": path, "file": rel}
    repo_key = _pick(props, ("repo_path", "repository_path", "directory",
                             "dir", "root", "workspace", "repository", "repo"))
    file_key = _pick(props, ("file", "file_path", "filename", "filepath",
                             "relative_path", "name"))
    if file_key:
        out = {file_key: rel}
        if repo_key:
            out[repo_key] = path
        return out
    single = _pick(props, ("path", "file", "file_path", "filename", "filepath",
                           "relative_path"))
    if single:
        return {single: os.path.join(path, rel)}
    for name, spec in props.items():
        if isinstance(spec, dict) and spec.get("type") == "string":
            return {name: os.path.join(path, rel)}
    return {}


def _message_text(msg):
    if not isinstance(msg, dict):
        return str(msg or "")
    c = msg.get("content")
    if isinstance(c, str):
        return c.strip()
    if isinstance(c, list):
        parts = []
        for part in c:
            if isinstance(part, dict) and part.get("type") in ("text", "output_text"):
                parts.append(str(part.get("text") or ""))
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts).strip()
    if isinstance(c, dict):
        return json.dumps(c, ensure_ascii=False)
    return str(c or "").strip()


def _tool_results(messages, pending):
    """Collect results for the currently pending call ids, preserving order."""
    ids = list(pending)
    found = {}
    trailing = []
    for msg in messages or []:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        cid = msg.get("tool_call_id")
        if cid in pending:
            found[cid] = msg
        else:
            trailing.append(msg)
    # Harnesses without tool_call_id carry results in call order.
    for cid in ids:
        if cid not in found and trailing:
            found[cid] = trailing.pop(0)
    return found


def _result_error(text):
    low = (text or "").strip().lower()
    return low.startswith("error") or low.startswith("the tool came back empty")


def _clone_path(text):
    raw = (text or "").strip()
    for candidate in (raw,):
        try:
            obj = json.loads(candidate)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            for key in ("path", "directory", "repo_path", "local_path",
                        "workspace", "dest"):
                if obj.get(key):
                    return str(obj[key])
        if isinstance(obj, str) and obj.strip():
            return obj.strip()
    m = re.search(r'(?:^|["\s])path["\s:=]+["\']?([^"\'\s,}]+)', raw, re.I)
    if m:
        return m.group(1)
    if "\n" in raw:
        for line in raw.splitlines():
            line = line.strip()
            if line and not line.lower().startswith(("error", "{", "[")):
                return line
    return raw if raw and " " not in raw else ""


def _parse_files(text):
    raw = (text or "").strip()
    try:
        obj = json.loads(raw)
    except ValueError:
        obj = None
    if isinstance(obj, list):
        return [str(x) for x in obj if isinstance(x, (str, int))]
    if isinstance(obj, dict):
        for key in ("files", "tree", "entries", "paths", "items"):
            if isinstance(obj.get(key), list):
                return [str(x) for x in obj[key] if isinstance(x, (str, int))]
    out = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("...") or line.startswith("("):
            continue
        line = re.sub(r"^[-*]\s+", "", line)
        line = re.sub(r"^\d+:\s*", "", line)
        if " " not in line and ("/" in line or "." in line):
            out.append(line)
    return out


def _select_files(files):
    found = []
    for raw in files:
        rel = str(raw or "").strip().replace("\\", "/")
        while rel.startswith("./"):
            rel = rel[2:]
        rel = rel.lstrip("/")
        if not rel or rel.endswith("/"):
            continue
        path_parts = [p for p in rel.split("/") if p]
        # The tool output may include dotfiles; "hidden" config trees are not
        # architecture source, and stripping their leading dot used to make
        # the later read fail (".devcontainer/x" -> "devcontainer/x").
        if any(p.startswith(".") for p in path_parts):
            continue
        parts = set(path_parts)
        if parts & _SKIP_PARTS:
            continue
        base = os.path.basename(rel)
        if base.lower().startswith(("readme", "license", "changelog")):
            continue
        if not rel.lower().endswith(_CODE_EXTS):
            continue
        found.append(rel)
    source = [f for f in found if not f.startswith("tests/")
              and "/tests/" not in f and not os.path.basename(f).startswith("test_")]
    def priority(rel):
        base = os.path.basename(rel)
        score = 0
        if base == "__init__.py":
            score += 5
        if "/" in rel:
            score += 3
        if base in ("setup.py", "bench.py") or base.startswith("bench"):
            score -= 2
        if rel.endswith((".toml", ".json", ".yaml", ".yml")):
            score -= 1
        return -score
    source.sort(key=priority)
    tests = [f for f in found if f not in source]
    return (source + tests)[:_MAX_FILES]


def _chain(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _chain(node.value)
        return (base + "." + node.attr) if base else node.attr
    if isinstance(node, ast.Call):
        return _chain(node.func)
    return ""


def _calls_strings(node):
    calls, strings = [], []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            chain = _chain(sub.func)
            if chain and chain not in calls:
                calls.append(chain)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if sub.value and len(sub.value) < 120 and sub.value not in strings:
                strings.append(sub.value)
    return calls, strings


def _parse_file(rel, text):
    imports, classes, functions = [], [], []
    methods, calls, strings = {}, {}, {}
    fields, state_attrs = {}, []
    entry = False
    # Tool output often arrives with `123: ` line-number prefixes; strip them
    # before parsing so the AST and regexes see the source, not the display.
    clean = re.sub(r"(?m)^\s*\d+:\s?", "", text or "")
    if rel.endswith(".py"):
        try:
            tree = ast.parse(clean)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    imports.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    imports.append(("." * int(node.level or 0)) + (node.module or ""))
                elif isinstance(node, ast.ClassDef):
                    classes.append(node.name)
                    method_names = []
                    is_dc = any("dataclass" in (ast.unparse(d) or "")
                                for d in node.decorator_list)
                    dc_fields = []
                    for child in node.body:
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            key = "%s.%s" % (node.name, child.name)
                            method_names.append(child.name)
                            calls[key], strings[key] = _calls_strings(child)
                        elif is_dc and isinstance(child, ast.AnnAssign):
                            if isinstance(child.target, ast.Name):
                                dc_fields.append(child.target.id)
                    methods[node.name] = method_names
                    if dc_fields:
                        fields[node.name] = dc_fields
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Assign):
                            for tgt in sub.targets:
                                if (isinstance(tgt, ast.Attribute)
                                        and isinstance(tgt.value, ast.Name)
                                        and tgt.value.id == "self"
                                        and isinstance(sub.value,
                                                       (ast.Dict, ast.List, ast.Set))):
                                    kind = {ast.Dict: "dict", ast.List: "list",
                                            ast.Set: "set"}[type(sub.value)]
                                    pair = (tgt.attr, kind)
                                    if pair not in state_attrs:
                                        state_attrs.append(pair)
                        elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Attribute):
                            tgt = sub.target
                            if (isinstance(tgt.value, ast.Name)
                                    and tgt.value.id == "self"
                                    and isinstance(sub.value,
                                                   (ast.Dict, ast.List, ast.Set))):
                                kind = {ast.Dict: "dict", ast.List: "list",
                                        ast.Set: "set"}[type(sub.value)]
                                pair = (tgt.attr, kind)
                                if pair not in state_attrs:
                                    state_attrs.append(pair)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions.append(node.name)
                    calls[node.name], strings[node.name] = _calls_strings(node)
                elif isinstance(node, ast.If):
                    src = ast.get_source_segment(clean, node) or ""
                    if "__name__" in src and "__main__" in src:
                        entry = True
        except SyntaxError:
            pass
    if not imports:
        imports = re.findall(
            r"(?m)^\s*(?:import\s+([\w.:]+)|from\s+([\w.:]+)\s+import)", clean)
        imports = [a or b for a, b in imports]
    if not classes:
        classes = re.findall(r"\b(?:class|struct|interface)\s+([A-Za-z_]\w*)", clean)
    if not functions:
        functions = re.findall(
            r"\b(?:def|fn|function|func)\s+([A-Za-z_]\w*)\s*\(", clean)
    entry = entry or bool(re.search(r"\b(?:if\s+__name__|fn\s+main\s*\(|"
                                    r"func\s+main\s*\(|function\s+main\s*\()", clean))
    return {"imports": imports, "classes": classes, "functions": functions,
            "entry": entry, "text": clean, "methods": methods, "calls": calls,
            "strings": strings, "fields": fields, "state_attrs": state_attrs}


def _internal_deps(rel, parsed, files):
    stems = {}
    for other in files:
        stem = os.path.splitext(os.path.basename(other))[0]
        if stem and stem != "__init__":
            stems.setdefault(stem, []).append(other)
    deps = []
    own_stem = os.path.splitext(os.path.basename(rel))[0]
    for imp in parsed.get("imports") or []:
        mod = str(imp).lstrip(".")
        if not mod:
            continue
        parts = mod.split(".")
        for token in parts[-2:] if len(parts) > 1 else parts:
            for path in stems.get(token, []):
                if path != rel and path not in deps:
                    deps.append(path)
    # Same-package relative imports often name the module directly.
    for m in re.finditer(r"\b(?:from|import)\s+([A-Za-z_]\w*)", parsed.get("text") or ""):
        for path in stems.get(m.group(1), []):
            if path != rel and path not in deps:
                deps.append(path)
    return deps


def _role(rel, parsed):
    low = rel.lower()
    text = (parsed.get("text") or "").lower()
    if "test" in low:
        return "tests"
    if parsed.get("entry"):
        return "entry point"
    if any(w in text for w in ("dataclass", "namedtuple", "enum")):
        return "domain model"
    if any(w in low for w in ("store", "db", "database", "repository", "cache")):
        return "storage"
    if any(w in text for w in ("route", "endpoint", "request", "response",
                               "handle(", "handler")):
        return "API / transport"
    if any(w in low for w in ("service", "usecase", "logic", "manager")):
        return "service / orchestration"
    if "model" in low:
        return "domain model"
    return "supporting module"


def _words(items):
    xs = [str(x) for x in items if str(x)]
    if not xs:
        return ""
    if len(xs) == 1:
        return xs[0]
    if len(xs) == 2:
        return xs[0] + " and " + xs[1]
    return ", ".join(xs[:-1]) + ", and " + xs[-1]


def _persistence_kind(parsed):
    text = " ".join(p.get("text", "") for p in parsed.values()).lower()
    if re.search(r"\b(?:sqlite3?|psycopg\d?|pymysql|redis|sqlalchemy|pymongo|"
                 r"tinydb|duckdb|lmdb)\b", text):
        return "database"
    if re.search(r"json\.dump|write_text\(|write_bytes\(|"
                 r"\bopen\([^)]*[\"'](?:w|a|x)", text):
        return "file"
    return ""


def _package_names(files):
    """Likely import package names, preferring real ``__init__.py`` dirs."""
    counts = {}
    for rel in files:
        if rel.endswith("/__init__.py"):
            name = os.path.basename(os.path.dirname(rel))
            counts[name] = counts.get(name, 0) + 1
    if counts:
        return sorted(counts, key=lambda n: (-counts[n], n))
    return sorted({
        rel.split("/", 1)[0] for rel in files
        if "/" in rel and rel.split("/", 1)[0] not in (
            "tests", "test", "src", "lib", "app")
    })


def _public_symbols(parsed, rel):
    p = parsed.get(rel) or {}
    out = []
    for cls in p.get("classes") or []:
        if not cls.startswith("_") and cls not in out:
            out.append(cls)
    for fn in p.get("functions") or []:
        if not fn.startswith("_") and fn not in out:
            out.append(fn)
    return out


def _compose_simple_review(state, files, contents):
    parsed = {rel: _parse_file(rel, contents.get(rel, "")) for rel in files}
    deps = {rel: _internal_deps(rel, parsed[rel], files) for rel in files}
    ordered_classes = [c for rel in files for c in parsed[rel]["classes"]]
    class_rel = {}
    for rel in files:
        for cls in parsed[rel]["classes"]:
            class_rel.setdefault(cls, rel)

    def role_of(cls):
        rel = class_rel.get(cls)
        return _role(rel, parsed[rel]) if rel else ""

    api_cls = next((c for c in ordered_classes
                    if role_of(c) in ("API / transport", "API")), None)
    storage_cls = next((c for c in ordered_classes
                        if role_of(c) == "storage"
                        or parsed[class_rel[c]]["state_attrs"]), None)
    service_cls = next((c for c in ordered_classes
                        if role_of(c) == "service / orchestration"), None)
    model_cls = next((c for c in ordered_classes
                      if parsed[class_rel[c]]["fields"]), None)
    entry_rels = [rel for rel in files if parsed[rel]["entry"]]
    test_rels = [rel for rel in files if _role(rel, parsed[rel]) == "tests"]
    packages = _package_names(files)
    persistence = _persistence_kind(parsed)

    intro = "This is a %s project%s." % (
        "Python" if any(r.endswith(".py") for r in files) else "software",
        (" built around the `%s` package" % packages[0]) if packages else "")
    parts = []
    if model_cls:
        fields = parsed[class_rel[model_cls]]["fields"].get(model_cls, [])
        parts.append("`%s` defines what one record looks like%s" % (
            class_rel[model_cls],
            (" (" + _words(["`%s`" % f for f in fields[:6]]) + ")") if fields else ""))
    if storage_cls:
        attrs = parsed[class_rel[storage_cls]]["state_attrs"]
        kind = attrs[0][1] if attrs else "state"
        what = {"dict": "a plain Python dictionary",
                "list": "a plain Python list",
                "set": "a Python set"}.get(kind, "private fields")
        if persistence == "file":
            parts.append("`%s` keeps the data in %s and saves it to a file"
                         % (class_rel[storage_cls], what))
        elif persistence == "database":
            parts.append("`%s` keeps the data in %s backed by a database"
                         % (class_rel[storage_cls], what))
        else:
            parts.append("`%s` keeps the data in memory in %s" % (
                class_rel[storage_cls], what))
    if service_cls:
        methods = [m for m in parsed[class_rel[service_cls]]["methods"].get(
            service_cls, []) if m != "__init__"]
        parts.append("`%s` holds the main rules%s" % (
            class_rel[service_cls],
            (" (" + _words(["`%s`" % m for m in methods[:6]]) + ")")
            if methods else ""))
    if api_cls and api_cls != service_cls:
        rel = class_rel[api_cls]
        p = parsed[rel]
        dispatch = next((m for m in ("handle", "route", "dispatch", "serve",
                                     "process")
                         if m in p["methods"].get(api_cls, [])),
                        next(iter(p["methods"].get(api_cls, [])), "route"))
        routes = [s for s in p["strings"].get("%s.%s" % (api_cls, dispatch), [])
                  if s.startswith("/")][:4]
        route_tail = (" for routes " + _words(["`%s`" % r for r in routes])
                      if routes else "")
        parts.append("`%s` is the front door: `%s` receives requests%s and "
                     "passes the work to the service"
                     % (rel, dispatch, route_tail))
    if parts:
        intro += " The code is split into a few clear parts: " + "; ".join(parts) + "."
    else:
        main_files = [rel for rel in files
                      if not _role(rel, parsed[rel]) == "tests"][:2]
        library_bits = []
        for rel in main_files:
            syms = _public_symbols(parsed, rel)
            if syms:
                library_bits.append("`%s` exposes %s" % (
                    rel, _words(["`%s`" % s for s in syms[:6]])))
            else:
                library_bits.append("`%s` contains the main code" % rel)
        if library_bits:
            intro += (" This is a library-style project: "
                      + "; ".join(library_bits) + ".")
        else:
            intro += " It is built from %d reviewed source files." % len(files)
    if entry_rels:
        intro += " `%s` is the starting point that connects them." % entry_rels[0]
    paragraph_one = "**In plain English** — " + intro

    how = []
    if entry_rels:
        rel = entry_rels[0]
        p = parsed[rel]
        keys = [k for k in p["calls"] if k == "main" or k.endswith(".main")]
        classes = []
        for key in (keys or list(p["calls"])):
            for chain in p["calls"].get(key, []):
                leaf = chain.split(".")[-1]
                for cls, crel in class_rel.items():
                    if crel in deps.get(rel, []) and leaf == cls and cls not in classes:
                        classes.append(cls)
        if classes:
            how.append("`%s` starts the program and sets up %s." % (
                rel, _words(["`%s`" % c for c in classes])))
        else:
            how.append("`%s` is where the program starts." % rel)
    if api_cls:
        p = parsed[class_rel[api_cls]]
        dispatch = next((m for m in ("handle", "route", "dispatch", "serve",
                                     "process")
                         if m in p["methods"].get(api_cls, [])),
                        next(iter(p["methods"].get(api_cls, [])), "route"))
        how.append("A request comes in through `%s.%s`; it decides what the "
                   "caller wants and hands the work to the service."
                   % (api_cls, dispatch))
    if service_cls:
        methods = [m for m in parsed[class_rel[service_cls]]["methods"].get(
            service_cls, []) if m != "__init__"]
        if methods:
            how.append("The service does the actual work through %s."
                       % _words(["`%s`" % m for m in methods[:6]]))
    persistence = _persistence_kind(parsed)
    if storage_cls:
        if persistence == "file":
            how.append("`%s` holds the current data, and the code saves it to "
                       "a file." % storage_cls)
        elif persistence == "database":
            how.append("`%s` holds the current data, and the code keeps it in "
                       "a database." % storage_cls)
        else:
            how.append("`%s` holds the current data; it is not written to a "
                       "database or file, so it disappears when the program stops."
                       % storage_cls)
    if how:
        paragraph_two = "**What happens when it runs** — " + " ".join(how)
    else:
        paragraph_two = ""

    limits = []
    persistence = _persistence_kind(parsed)
    if storage_cls and not persistence:
        limits.append("there is no database, so a restart loses the data")
    methods_all = [m for cls in ordered_classes
                   for m in parsed[class_rel[cls]]["methods"].get(cls, [])]
    if methods_all and not any(re.search(r"delete|remove|drop|destroy", m, re.I)
                               for m in methods_all):
        limits.append("there is no delete operation yet")
    if api_cls and not any(re.search(r"flask|fastapi|django|starlette|aiohttp",
                                     rel, re.I) for rel in files):
        limits.append("the API is hand-written rather than a web framework")
    # Drop the framework note when it is really just a file with no web code.
    limits = [x for x in limits if not (x.startswith("the API is hand-written")
                                        and not api_cls)]
    tail = ""
    if limits:
        tail += " It is intentionally minimal: " + _words(limits) + "."
    if test_rels:
        names = [fn for rel in test_rels for fn in parsed[rel]["functions"]
                 if fn.startswith("test")]
        tail += " The test%s in %s check%s the main flow." % (
            "" if len(test_rels) == 1 else "s",
            _words(["`%s`" % r for r in test_rels[:4]]),
            "s" if len(test_rels) == 1 else "")
    tail += " This explanation comes from reading the source; there were no docs."
    paragraph_three = "**What it is like to work with** —" + tail
    return "\n\n".join(p for p in (paragraph_one, paragraph_two,
                                   paragraph_three) if p).strip()


def _compose_review(state, files, contents):
    """Write a prose explanation from the source actually read."""
    if state.get("style") == "simple":
        return _compose_simple_review(state, files, contents)
    parsed = {rel: _parse_file(rel, contents.get(rel, "")) for rel in files}
    deps = {rel: _internal_deps(rel, parsed[rel], files) for rel in files}
    ordered_classes = [c for rel in files for c in parsed[rel]["classes"]]
    class_rel = {}
    func_rel = {}
    method_owner = {}
    for rel in files:
        p = parsed[rel]
        for cls in p["classes"]:
            class_rel.setdefault(cls, rel)
        for fn in p["functions"]:
            func_rel.setdefault(fn, rel)
        for cls, names in p["methods"].items():
            for name in names:
                method_owner.setdefault(name, []).append("%s.%s" % (cls, name))

    def resolve(chain):
        parts = str(chain).split(".")
        leaf = parts[-1]
        if len(parts) == 1:
            if leaf in class_rel:
                return leaf
            if leaf in func_rel:
                return leaf
            owners = method_owner.get(leaf, [])
            return owners[0] if len(owners) == 1 else None
        owners = method_owner.get(leaf, [])
        if len(owners) == 1:
            return owners[0]
        if leaf in class_rel:
            return leaf
        return None

    def targets_of(rel, key):
        out = []
        for chain in parsed[rel]["calls"].get(key, []):
            target = resolve(chain)
            if target and target != key and target not in out:
                out.append(target)
        return out

    def role_of_class(cls):
        rel = class_rel.get(cls)
        return _role(rel, parsed[rel]) if rel else ""

    api_cls = next((c for c in ordered_classes
                    if role_of_class(c) in ("API / transport", "API")), None)
    storage_cls = next((c for c in ordered_classes
                        if role_of_class(c) == "storage"
                        or parsed[class_rel[c]]["state_attrs"]), None)
    service_cls = next((c for c in ordered_classes
                        if role_of_class(c) == "service / orchestration"), None)
    model_cls = next((c for c in ordered_classes
                      if parsed[class_rel[c]]["fields"]), None)

    paragraphs = []
    packages = sorted({
        rel.split("/", 1)[0] for rel in files
        if "/" in rel and rel.split("/", 1)[0] not in ("tests", "test")
    })
    packages = _package_names(files) or packages
    intro = ("This repository is a %s codebase%s (%d reviewed source file%s; "
             "no docs were used)." % (
                 "Python" if any(r.endswith(".py") for r in files) else "source",
                 (" built around the `%s` package" % packages[0]) if packages else "",
                 len(files), "" if len(files) == 1 else "s"))
    parts = []
    if model_cls:
        parts.append("`%s` (`%s`) as the data model"
                     % (model_cls, class_rel.get(model_cls, "")))
    if storage_cls:
        parts.append("`%s` (`%s`) as the storage layer"
                     % (storage_cls, class_rel.get(storage_cls, "")))
    if service_cls:
        parts.append("`%s` (`%s`) as the business/service layer"
                     % (service_cls, class_rel.get(service_cls, "")))
    if api_cls:
        parts.append("`%s` (`%s`) as the transport/API boundary"
                     % (api_cls, class_rel.get(api_cls, "")))
    if parts:
        intro += " Its core is built from " + _words(parts) + "."
    else:
        intro += " Its structure is inferred from the modules and imports below."
    paragraphs.append("**Overview** — " + intro)

    entry_rels = [rel for rel in files if parsed[rel]["entry"]]
    entry_parts = []
    entry_rel = entry_rels[0] if entry_rels else ""
    if entry_rel:
        p = parsed[entry_rel]
        keys = [k for k in p["calls"] if k == "main" or k.endswith(".main")]
        if not keys:
            keys = list(p["calls"])
        tgts = []
        for key in keys:
            for target in targets_of(entry_rel, key):
                if target not in tgts:
                    tgts.append(target)
        wired = [t for t in tgts if t in class_rel]
        called = [t for t in tgts if "." in t and t not in wired]
        tail = []
        if wired:
            tail.append("constructs " + _words(["`%s`" % c for c in wired]))
        if called:
            tail.append("calls " + _words(["`%s`" % c for c in called[:4]]))
        entry_parts.append("`%s` is the entry point" % entry_rel)
        if tail:
            entry_parts.append("its `main` " + " and ".join(tail))
    flow_sentences = []
    if entry_parts:
        flow_sentences.append("; ".join(entry_parts) + ".")
    if api_cls:
        rel = class_rel[api_cls]
        p = parsed[rel]
        dispatch = next((m for m in ("handle", "route", "dispatch", "serve",
                                     "process")
                         if m in p["methods"].get(api_cls, [])),
                        next(iter(p["methods"].get(api_cls, [])), None))
        if dispatch:
            key = "%s.%s" % (api_cls, dispatch)
            tgts = targets_of(rel, key)
            delegates = [t for t in tgts if t not in class_rel]
            constructed = [t for t in tgts if t in class_rel]
            strings = p["strings"].get(key, [])
            routes = [s for s in strings if s.startswith("/")][:4]
            verbs = [s for s in strings
                     if s in ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD")]
            bits = []
            if routes or verbs:
                check = "method/path checks"
                labels = []
                if verbs:
                    labels.append("verbs " + _words(verbs))
                if routes:
                    labels.append("routes " + _words(["`%s`" % r for r in routes]))
                bits.append("dispatches on %s (%s)" % (check, "; ".join(labels)))
            if delegates:
                bits.append("delegates to " + _words(
                    ["`%s`" % t for t in delegates[:5]]))
            if constructed:
                bits.append("constructs " + _words(
                    ["`%s`" % t for t in constructed[:4]]))
            if bits:
                flow_sentences.append(
                    "`%s.%s` is the transport boundary: it %s."
                    % (api_cls, dispatch, " and ".join(bits)))
    if service_cls:
        rel = class_rel[service_cls]
        p = parsed[rel]
        method_parts = []
        for name in p["methods"].get(service_cls, []):
            if name == "__init__":
                continue
            tgts = targets_of(rel, "%s.%s" % (service_cls, name))
            ctors = [t for t in tgts if t in class_rel]
            calls = [t for t in tgts if t not in ctors]
            if tgts:
                phrase = "`%s`" % name
                if ctors:
                    phrase += " constructs " + _words(["`%s`" % c for c in ctors])
                if calls:
                    phrase += (" and calls " if ctors else " calls ") + _words(
                        ["`%s`" % c for c in calls[:5]])
                method_parts.append(phrase)
        if method_parts:
            flow_sentences.append(
                "`%s` implements the service rules: %s."
                % (service_cls, "; ".join(method_parts)))
    if flow_sentences:
        paragraphs.append("**How it works** — " + " ".join(flow_sentences))
    if not (api_cls and service_cls and storage_cls):
        main_files = [rel for rel in files
                      if _role(rel, parsed[rel]) != "tests"][:4]
        module_bits = []
        for rel in main_files:
            syms = _public_symbols(parsed, rel)
            if syms:
                module_bits.append("`%s` defines %s" % (
                    rel, _words(["`%s`" % s for s in syms[:7]])))
            else:
                module_bits.append("`%s` provides supporting code" % rel)
        if module_bits:
            paragraphs.append(
                "**Modules and API** — The reviewed code is organized around "
                "modules rather than a full API/service/storage stack. "
                + "; ".join(module_bits) + ".")

    component_parts = []
    if storage_cls:
        rel = class_rel[storage_cls]
        p = parsed[rel]
        attrs = p["state_attrs"]
        methods = [m for m in p["methods"].get(storage_cls, []) if m != "__init__"]
        sentence = "`%s` owns the mutable state" % storage_cls
        if attrs:
            sentence += " via " + _words(["`%s` (%s)" % (a, k) for a, k in attrs])
        if methods:
            sentence += ", exposed through " + _words(
                ["`%s`" % m for m in methods[:6]])
        component_parts.append(sentence + ".")
    if model_cls:
        fields = parsed[class_rel[model_cls]]["fields"].get(model_cls, [])
        if fields:
            component_parts.append(
                "`%s` is the record shape: a dataclass with fields %s."
                % (model_cls, _words(["`%s`" % f for f in fields[:8]])))
    # Class-level dependency direction from module imports.
    dep_bits = []
    for cls in ordered_classes:
        rel = class_rel[cls]
        targets = []
        for dep_rel in deps.get(rel, []):
            for dep_cls in parsed[dep_rel]["classes"]:
                if dep_cls != cls and dep_cls not in targets:
                    targets.append(dep_cls)
        if targets:
            dep_bits.append("`%s` depends on %s" % (
                cls, _words(["`%s`" % t for t in targets[:5]])))
    if dep_bits:
        component_parts.append("Dependency direction: " + "; ".join(dep_bits) + ".")
    test_rels = [rel for rel in files if _role(rel, parsed[rel]) == "tests"]
    if test_rels:
        names = []
        for rel in test_rels:
            for fn in parsed[rel]["functions"]:
                if fn.startswith("test"):
                    names.append("`%s`" % fn)
        suffix = (" (%s)" % _words(names[:5])) if names else ""
        component_parts.append("Tests live in %s%s and exercise the same stack."
                               % (_words(["`%s`" % t for t in test_rels[:4]]),
                                  suffix))
    else:
        component_parts.append("No test file appears in the reviewed source set.")
    paragraphs.append("**Components and state** — " + " ".join(component_parts))

    # External/stdlib imports, for the design paragraph.
    internal_names = set(_package_names(files))
    for rel in files:
        if "/" in rel:
            internal_names.add(rel.split("/", 1)[0])
    stdlib, third_party = [], []
    for rel in files:
        for imp in parsed[rel]["imports"]:
            raw = str(imp)
            local = raw.startswith(".")
            raw = raw.lstrip(".")
            if not raw:
                continue
            top = raw.split(".", 1)[0]
            if local or top in internal_names:
                continue
            if top in getattr(sys, "stdlib_module_names", set()):
                if top not in stdlib:
                    stdlib.append(top)
            elif top not in third_party:
                third_party.append(top)
    design = []
    if third_party:
        design.append("Third-party imports: " + _words(["`%s`" % x for x in third_party[:8]]) + ".")
    elif stdlib:
        design.append("Only standard-library modules are imported (%s)."
                      % _words(["`%s`" % x for x in sorted(stdlib)[:10]]))
    if storage_cls:
        persistence = _persistence_kind(parsed)
        if not persistence:
            design.append("State is process-memory only; no database driver or "
                          "file write appears in the reviewed source, so a "
                          "restart loses it.")
        elif persistence == "file":
            design.append("The reviewed source writes state to a file, so it "
                          "survives a restart.")
        else:
            design.append("The reviewed source uses a database for state.")
    methods_all = [m for cls in ordered_classes
                   for m in parsed[class_rel[cls]]["methods"].get(cls, [])]
    if methods_all and not any(re.search(r"delete|remove|drop|destroy", m, re.I)
                               for m in methods_all):
        design.append("There is no deletion path in the reviewed methods.")
    if any(re.search(r"id\s*=\s*len\([^\n]*?\)\s*\+\s*1",
                     parsed[r]["text"]) for r in files):
        design.append("New IDs are derived from the current item count, which "
                      "would need revisiting once deletion exists.")
    if api_cls and not any(re.search(r"flask|fastapi|django|starlette|aiohttp",
                                     x, re.I) for x in third_party):
        design.append("The API uses hand-written method/path checks rather than "
                      "a web framework.")
    if not entry_rels:
        design.append("No explicit entry point was found in the reviewed files.")
    paragraphs.append("**Design notes** — " + " ".join(design or [
        "The repository was read directly through the tools; no docs were used."]))

    assessment = []
    if api_cls and service_cls and storage_cls:
        assessment.append(
            "Overall this is a small layered design: `%s` owns transport, "
            "`%s` owns rules, `%s` owns state, and `%s` defines the record. "
            "To extend it, add a service method and expose it from `%s`; to "
            "persist it, replace `%s` with a persistent implementation."
            % (api_cls, service_cls, storage_cls,
               model_cls or "the data model", api_cls, storage_cls))
    else:
        assessment.append(
            "The structure above is inferred from imports, symbols and calls in "
            "the files actually read; review the paths before relying on it.")
    paragraphs.append("**Assessment** — " + " ".join(assessment))
    return "\n\n".join(paragraphs).strip()


def _state_store(ctl):
    store = getattr(ctl, "_repo_agent_states", None)
    if isinstance(store, dict):
        return store
    store = {}
    try:
        setattr(ctl, "_repo_agent_states", store)
    except Exception:
        _fell_back()
        pass
    return store


def _key(text, messages):
    sid = None
    try:
        from api_text import session_id_of
        sid = session_id_of(messages)
    except Exception:
        _fell_back()
        sid = None
    if sid:
        return "sid:" + str(sid)
    return "text:" + hashlib.sha1(
        (text or "").strip().encode("utf-8", "replace")).hexdigest()


def active_state(ctl, text, messages):
    """The in-flight state for this turn, if one matches its pending results."""
    key = _key(text, messages)
    store = _state_store(ctl)
    state = store.get(key)
    if state is None:
        for other in list(store.values()):
            if _tool_results(messages, other.get("pending") or {}):
                state = other
                break
    if state is not None and state.get("stage") == "done":
        return None
    if state is not None and text and state.get("target") \
            and extract_target(text) != state["target"]:
        return None
    return state


def last_review(ctl):
    """The most recent completed review, kept for style-only follow-ups."""
    state = getattr(ctl, "_repo_agent_last", None)
    if isinstance(state, dict) and state.get("stage") == "done":
        return state
    return None


def _recompose(ctl, state, intent, key=None):
    if intent:
        state["style"] = intent.get("style", state.get("style", "technical"))
    contents = state.get("contents") or {}
    files = [f for f in state.get("files") or [] if f in contents]
    if not files:
        files = state.get("files") or []
    answer = _compose_review(state, files, contents)
    try:
        setattr(ctl, "_repo_agent_last", state)
        if key:
            _state_store(ctl)[key] = state
    except Exception:
        _fell_back()
        pass
    return {"content": answer, "tool_calls": None,
            "trace": "Repo review restyled after %d file read(s)." % len(files)}


def turn(ctl, text, tools, messages, intent=None):
    """Advance one step of a repo-review task, or return None to fall through."""
    if intent is None:
        try:
            turn_intent = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'turn_intent')
            intent = turn_intent.route(
                ctl, text, tools, messages,
                mcp_available=bool(tools))
        except Exception:
            _fell_back()
            intent = None
    key = _key(text, messages)
    store = _state_store(ctl)
    state = store.get(key)
    if state is None:
        # Some harnesses send only the tool result, without the original user
        # text. Match the result to the pending call instead of requiring the
        # conversation key to be recomputable from this request.
        for other_key, other in list(store.items()):
            if _tool_results(messages, other.get("pending") or {}):
                key, state = other_key, other
                break
    if state is None:
        if not intent or intent.get("intent") != "repo_review":
            return None
        # A style-only follow-up ("make it simpler") reuses the completed
        # review rather than cloning or reading the repository again.
        if intent.get("evidence") == "style_followup" \
                and (intent.get("style") in ("simple", "technical")):
            last = last_review(ctl)
            if last is not None:
                return _recompose(ctl, last, intent)
            return None
        clone_tool = _find_tool(tools, "clone")
        if clone_tool is None:
            return None
        target = _target_from_text(text)
        state = {"key": key, "target": target, "path": "", "files": [],
                 "contents": {}, "pending": {}, "stage": "clone",
                 "step": 0, "trace": [],
                 "style": (intent or {}).get("style", "technical")}
        call = _call(clone_tool, _clone_args(clone_tool, target), state)
        state["pending"] = {call["id"]: "clone"}
        store[key] = state
        return {"content": "", "tool_calls": [call],
               "trace": "Repo review: requesting clone of %s." % target}
    if intent:
        state["style"] = intent.get("style", state.get("style", "technical"))
    if state.get("stage") == "done":
        if intent and intent.get("style") in ("simple", "technical"):
            return _recompose(ctl, state, intent, key=key)
        return None
    # A stale state from another user message must not swallow a new task.
    if text and state.get("target") and _target_from_text(text) != state["target"]:
        store.pop(key, None)
        return None
    pending = state.get("pending") or {}
    results = _tool_results(messages, pending)
    if not results:
        return None
    stage = state.get("stage")
    if stage == "clone":
        cid, kind = next(iter(pending.items()))
        result = results.get(cid)
        text_out = _message_text(result) if result is not None else ""
        if not text_out or _result_error(text_out):
            store.pop(key, None)
            return {"content": say(None, "repo.clone_failed",
                                  output=text_out or "no result"), "tool_calls": None,
                    "trace": "Clone failed; stopped."}
        path = _clone_path(text_out)
        if not path:
            store.pop(key, None)
            return {"content": say(None, "repo.no_path", output=text_out[:400]), "tool_calls": None,
                    "trace": "Clone result had no path; stopped."}
        state["path"] = path
        tree_tool = _find_tool(tools, "tree")
        if tree_tool is None:
            state["stage"] = "final"
        else:
            call = _call(tree_tool, _path_args(tree_tool, path), state)
            state["pending"] = {call["id"]: "tree"}
            state["stage"] = "tree"
            store[key] = state
            return {"content": "", "tool_calls": [call],
                    "trace": "Repo cloned at %s; listing the tree." % path}
    if stage == "tree":
        cid, kind = next(iter(pending.items()))
        result = results.get(cid)
        text_out = _message_text(result) if result is not None else ""
        files = _select_files(_parse_files(text_out))
        state["files"] = files
        if not files:
            store.pop(key, None)
            return {"content": say(None, "repo.no_files", output=text_out[:400]), "tool_calls": None,
                    "trace": "Tree had no source files; stopped."}
        read_tool = _find_tool(tools, "read")
        if read_tool is None:
            state["stage"] = "final"
        else:
            rel = files[0]
            call = _call(read_tool, _read_args(read_tool, state["path"], rel), state)
            state["pending"] = {call["id"]: ("read", rel)}
            state["stage"] = "read"
            store[key] = state
            return {"content": "", "tool_calls": [call],
                    "trace": "Tree has %d source files; reading %s." % (len(files), rel)}
    if stage == "read":
        cid, spec = next(iter(pending.items()))
        result = results.get(cid)
        text_out = _message_text(result) if result is not None else ""
        rel = spec[1] if isinstance(spec, tuple) and len(spec) > 1 else ""
        if rel and not _result_error(text_out):
            state["contents"][rel] = text_out
        done = len(state["contents"])
        if done < len(state["files"]):
            read_tool = _find_tool(tools, "read")
            if read_tool is not None:
                nxt = state["files"][done]
                call = _call(read_tool, _read_args(read_tool, state["path"], nxt), state)
                state["pending"] = {call["id"]: ("read", nxt)}
                store[key] = state
                return {"content": "", "tool_calls": [call],
                        "trace": "Read %d/%d files; reading %s." % (
                            done, len(state["files"]), nxt)}
        state["stage"] = "final"
    if state.get("stage") == "final":
        state["stage"] = "done"
        try:
            setattr(ctl, "_repo_agent_last", state)
        except Exception:
            _fell_back()
            pass
        out = _recompose(ctl, state, intent, key=key)
        out["trace"] = "Repo review complete after %d file read(s)." % len(
            [f for f in state.get("files") or [] if f in (state.get("contents") or {})])
        return out
    return None
