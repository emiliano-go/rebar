"""Observed-state read-only probes for filesystem-like environments.

The policy never reads hidden initial_config.  It only calls a read-only
tool through the live agent environment, records the observed result, and
uses the returned paths to resolve a final file operation.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import json
import os
import re

from bfcl_mt_agent import Call

_MUTATING = {
    "create", "write", "delete", "remove", "move", "copy", "update", "set",
    "add", "cancel", "book", "place", "send", "post", "lock", "unlock",
    "start", "fill", "press", "purchase", "register", "authenticate",
    "login", "logout", "save", "mkdir", "touch", "rm", "rmdir", "mv", "cp",
}
_READ_ONLY = {"ls", "find", "pwd", "cat", "grep", "wc", "head", "tail",
              "sort", "diff", "stat", "read_file", "list_files"}


def _properties(method):
    return getattr(method, "properties", None) or {}


def _read_only(method):
    name = str(getattr(method, "name", "") or "").lower()
    if name in _READ_ONLY:
        return True
    desc = str(getattr(method, "description", "") or "").lower()
    words = set(re.findall(r"[a-z_]+", desc))
    if words & _MUTATING:
        return False
    return any(w in words for w in ("list", "find", "search", "read",
                                    "display", "show", "return"))


def _quoted_file(text):
    qs = re.findall(r"['\"]([^'\"]{1,120})['\"]", str(text or ""))
    for q in qs:
        if "." in q and "/" not in q and " " not in q:
            return q
    m = re.search(r"\b([A-Za-z0-9_./-]+\.[A-Za-z0-9]+)\b", str(text or ""))
    return m.group(1) if m else None


def discover(agent, text):
    """Run at most one safe read-only probe; return an observation dict."""
    if os.environ.get("REBAR_MT_PROBE", "1").strip() == "0":
        return None
    if not getattr(agent, "env", None):
        return None
    cat = getattr(agent, "catalogue", None) or {}
    file_name = _quoted_file(text)
    probe = None
    if file_name and "find" in cat and _read_only(cat["find"]):
        props = _properties(cat["find"])
        args = {}
        if "path" in props:
            args["path"] = "."
        if "name" in props:
            args["name"] = file_name
        if args:
            probe = Call("find", args, why="read_only_probe")
    if probe is None and "ls" in cat and _read_only(cat["ls"]):
        if re.search(r"\b(files?|director(y|ies)|folder|list|hidden)\b",
                     str(text or ""), re.I):
            props = _properties(cat["ls"])
            args = {}
            if "a" in props:
                args["a"] = bool(re.search(r"hidden", str(text or ""), re.I))
            probe = Call("ls", args, why="read_only_probe")
    if probe is None:
        return None
    try:
        result = agent.env.execute([probe.render()])[0]
    except Exception:
        _fell_back()
        return None
    try:
        agent._note_execution(probe, result)
    except Exception:
        _fell_back()
        pass
    data = result
    if isinstance(result, str):
        try:
            data = json.loads(result)
        except Exception:
            _fell_back()
            data = result
    matches = data.get("matches") if isinstance(data, dict) else None
    if not isinstance(matches, list):
        matches = []
    matches = [str(x) for x in matches]
    try:
        if matches:
            agent._mt_observed_matches = matches
    except Exception:
        _fell_back()
        pass
    return {"call": probe, "result": result, "matches": matches}


def _path_parts(matches, file_name):
    for m in matches:
        p = str(m).replace("\\", "/")
        if p.startswith("./"):
            p = p[2:]
        parts = [x for x in p.split("/") if x and x != "."]
        if parts and (not file_name or parts[-1] == file_name):
            return parts[:-1], parts[-1]
    for m in matches:
        p = str(m).replace("\\", "/").lstrip("./")
        parts = [x for x in p.split("/") if x and x != "."]
        if parts:
            return parts[:-1], parts[-1]
    return [], None


def resolve_calls(agent, text, calls, probe):
    """Attach observed cwd navigation to a file-reading plan."""
    if not probe or not probe.get("matches"):
        return calls
    file_name = _quoted_file(text)
    dirs, base = _path_parts(probe["matches"], file_name)
    if not base:
        return calls
    cat = getattr(agent, "catalogue", None) or {}
    if "cd" not in cat and dirs:
        return calls
    out = []
    if dirs and "cd" in cat:
        for d in dirs:
            props = _properties(cat["cd"])
            args = {"folder": d} if "folder" in props else {"path": d}
            out.append(Call("cd", args, why="observed_path"))
    changed = False
    for call in calls:
        method = cat.get(call.name)
        props = _properties(method) if method is not None else {}
        if method is not None and "file_name" in props:
            args = dict(call.args or {})
            args["file_name"] = base
            out.append(Call(call.name, args, why=call.why or "observed_file"))
            changed = True
        else:
            out.append(call)
    if not changed:
        return calls
    return out
