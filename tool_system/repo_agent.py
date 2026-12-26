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

import ast
import hashlib
import json
import os
import re

_TASK_RE = re.compile(
    r"\bclone\b[\s\S]{0,220}\b(?:architect\w*|overview|structure|layers?|"
    r"codebase|repo(?:sitory)?|source)\b", re.I)
_URL_RE = re.compile(r"(?:https?://|file://|ssh://|git@)[^\s`'\"<>]+")
_PATH_RE = re.compile(r"(?<![\w])(?:~|\.{1,2})?/[\w.@+/-]+")
_OWNER_REPO_RE = re.compile(r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)\b")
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


def _target_from_text(text):
    m = _URL_RE.search(text or "")
    if m:
        return m.group(0).rstrip(".,);:")
    m = _PATH_RE.search(text or "")
    if m:
        return m.group(0).rstrip(".,);:")
    m = _OWNER_REPO_RE.search(text or "")
    if m:
        return m.group(1)
    return ""


def wants_repo_review(text):
    return bool(_TASK_RE.search(text or "")) and bool(_target_from_text(text))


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
        rel = str(raw or "").strip().replace("\\", "/").lstrip("./")
        if not rel or rel.endswith("/"):
            continue
        parts = set(rel.split("/"))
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
    tests = [f for f in found if f not in source]
    return (source + tests)[:_MAX_FILES]


def _parse_file(rel, text):
    imports, classes, functions = [], [], []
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
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions.append(node.name)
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
            "entry": entry, "text": clean}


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


def _compose_review(state, files, contents):
    parsed = {rel: _parse_file(rel, contents.get(rel, "")) for rel in files}
    deps = {rel: _internal_deps(rel, parsed[rel], files) for rel in files}
    lines = [
        "Architecture overview of `%s` (reviewed %d source file%s; no docs used):"
        % (state.get("path") or "", len(files), "" if len(files) == 1 else "s"),
        "",
        "**Modules and responsibilities**",
    ]
    for rel in files:
        p = parsed[rel]
        bits = []
        if p["classes"]:
            bits.append("classes: " + ", ".join("`%s`" % c for c in p["classes"][:4]))
        if p["functions"]:
            bits.append("functions: " + ", ".join("`%s`" % f for f in p["functions"][:5]))
        if rel in deps and deps[rel]:
            bits.append("uses " + ", ".join("`%s`" % d for d in deps[rel][:5]))
        detail = (" — " + "; ".join(bits)) if bits else ""
        lines.append("- `%s` — **%s**%s" % (rel, _role(rel, p), detail))
    edges = []
    for rel in files:
        if deps.get(rel):
            edges.append("`%s` → %s" % (
                rel, ", ".join("`%s`" % d for d in deps[rel])))
    if edges:
        lines.extend(["", "**Dependency flow**"] + ["- " + e for e in edges[:16]])
    entries = [rel for rel in files if parsed[rel]["entry"]]
    tests = [rel for rel in files if _role(rel, parsed[rel]) == "tests"]
    lines.extend(["", "**Wiring and tests**"])
    if entries:
        lines.append("- Entry point(s): " + ", ".join("`%s`" % e for e in entries) + ".")
    else:
        lines.append("- No explicit entry point was found in the reviewed files.")
    if tests:
        lines.append("- Test coverage: " + ", ".join("`%s`" % t for t in tests) + ".")
    else:
        lines.append("- No test file appeared in the reviewed source set.")
    lines.extend([
        "",
        "**Assessment** — the structure is inferred only from the files read "
        "through the tools; review the cited paths before relying on it.",
    ])
    return "\n".join(lines).strip()


def _state_store(ctl):
    store = getattr(ctl, "_repo_agent_states", None)
    if isinstance(store, dict):
        return store
    store = {}
    try:
        setattr(ctl, "_repo_agent_states", store)
    except Exception:
        pass
    return store


def _key(text, messages):
    sid = None
    try:
        from api_text import session_id_of
        sid = session_id_of(messages)
    except Exception:
        sid = None
    if sid:
        return "sid:" + str(sid)
    return "text:" + hashlib.sha1(
        (text or "").strip().encode("utf-8", "replace")).hexdigest()


def turn(ctl, text, tools, messages):
    """Advance one step of a repo-review task, or return None to fall through."""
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
        if not wants_repo_review(text):
            return None
        clone_tool = _find_tool(tools, "clone")
        if clone_tool is None:
            return None
        target = _target_from_text(text)
        state = {"key": key, "target": target, "path": "", "files": [],
                 "contents": {}, "pending": {}, "stage": "clone",
                 "step": 0, "trace": []}
        call = _call(clone_tool, _clone_args(clone_tool, target), state)
        state["pending"] = {call["id"]: "clone"}
        store[key] = state
        return {"content": "", "tool_calls": [call],
                "trace": "Repo review: requesting clone of %s." % target}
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
            return {"content": "I could not clone the repository: %s"
                               % (text_out or "no result"), "tool_calls": None,
                    "trace": "Clone failed; stopped."}
        path = _clone_path(text_out)
        if not path:
            store.pop(key, None)
            return {"content": "The clone tool returned no usable path: %s"
                               % text_out[:400], "tool_calls": None,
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
            return {"content": "The repository has no readable source files "
                               "(tree: %s)." % text_out[:400], "tool_calls": None,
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
        contents = state.get("contents") or {}
        files = [f for f in state.get("files") or [] if f in contents]
        if not files:
            files = state.get("files") or []
        answer = _compose_review(state, files, contents)
        store.pop(key, None)
        return {"content": answer, "tool_calls": None,
                "trace": "Repo review complete after %d file read(s)." % len(files)}
    return None
