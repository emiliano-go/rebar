#!/usr/bin/env python3
"""Minimal stdio MCP server for testing clone + source exploration.

Tools:
  repo_clone  clone a git URL/path into REPO_MCP_WORK
  repo_tree   list tracked files
  repo_read   read a tracked file with line numbers
  repo_search search tracked text

No docs, no pre-index, no shell expansion. Standard library only.
"""
import json
import os
import shutil
import subprocess
import sys

WORK = os.path.abspath(os.environ.get("REPO_MCP_WORK", "/tmp/rebar-repo-mcp"))
os.makedirs(WORK, exist_ok=True)

TOOLS = [
    {
        "name": "repo_clone",
        "description": "Clone a git repository (URL or local path) into a local directory and return its path.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "git URL or local repository path"},
                "dest": {"type": "string", "description": "optional directory name under the work root"},
            },
            "required": ["url"],
            "additionalProperties": False,
        },
    },
    {
        "name": "repo_tree",
        "description": "List files in a cloned repository (no docs/index needed).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "repository directory returned by repo_clone"},
                "max_files": {"type": "integer", "minimum": 1, "maximum": 2000},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "repo_read",
        "description": "Read one text file from a cloned repository with line numbers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "repository directory"},
                "file": {"type": "string", "description": "path relative to the repository root"},
                "start_line": {"type": "integer", "minimum": 1},
                "max_chars": {"type": "integer", "minimum": 200, "maximum": 100000},
            },
            "required": ["path", "file"],
            "additionalProperties": False,
        },
    },
    {
        "name": "repo_search",
        "description": "Search tracked files in a cloned repository for a literal string.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "repository directory"},
                "query": {"type": "string", "description": "literal text to find"},
                "max_hits": {"type": "integer", "minimum": 1, "maximum": 500},
            },
            "required": ["path", "query"],
            "additionalProperties": False,
        },
    },
]


def _repo_root(path):
    root = os.path.abspath(os.path.expanduser(str(path or "")))
    if not os.path.isdir(root):
        raise ValueError("not a directory: %s" % root)
    if not os.path.isdir(os.path.join(root, ".git")):
        raise ValueError("not a git checkout: %s" % root)
    return root


def _safe_dest(dest, url):
    if dest:
        rel = str(dest).strip()
        if not rel or os.path.isabs(rel):
            raise ValueError("dest must be a relative directory name")
        target = os.path.abspath(os.path.join(WORK, rel))
        if os.path.commonpath([WORK, target]) != WORK:
            raise ValueError("dest escapes the work root")
        return target
    base = os.path.basename(str(url).rstrip("/")) or "repo"
    if base.endswith(".git"):
        base = base[:-4]
    base = "".join(c if c.isalnum() or c in "._-" else "_" for c in base) or "repo"
    target = os.path.join(WORK, base)
    n = 2
    while os.path.exists(target):
        target = os.path.join(WORK, "%s-%d" % (base, n))
        n += 1
    return target


def _git(args, cwd=None, timeout=120):
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    proc = subprocess.run(["git"] + list(args), cwd=cwd, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "git failed").strip()[:2000])
    return proc.stdout


def _clone(args):
    url = str(args.get("url") or "").strip()
    if not url or url.startswith("-"):
        raise ValueError("url must be a git URL or local path")
    target = _safe_dest(args.get("dest"), url)
    if os.path.isdir(os.path.join(target, ".git")):
        files = _git(["ls-files"], cwd=target).splitlines()
        return {"path": target, "files": len(files), "cached": True}
    os.makedirs(os.path.dirname(target), exist_ok=True)
    _git(["clone", "--quiet", "--depth", "1", url, target])
    files = _git(["ls-files"], cwd=target).splitlines()
    return {"path": target, "files": len(files), "cached": False}


def _tree(args):
    root = _repo_root(args.get("path"))
    limit = int(args.get("max_files") or 1000)
    files = _git(["ls-files"], cwd=root).splitlines()
    return "\n".join(files[:limit]) + (
        "\n... (%d more)" % (len(files) - limit) if len(files) > limit else "")


def _read(args):
    root = _repo_root(args.get("path"))
    rel = str(args.get("file") or "").replace("\\", "/").lstrip("/")
    target = os.path.abspath(os.path.join(root, rel))
    if os.path.commonpath([root, target]) != root or not os.path.isfile(target):
        raise ValueError("file not found inside repository: %s" % rel)
    start = max(1, int(args.get("start_line") or 1))
    limit = int(args.get("max_chars") or 30000)
    with open(target, encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
    out = []
    used = 0
    for n, line in enumerate(lines[start - 1:], start):
        piece = "%5d: %s" % (n, line)
        if used + len(piece) > limit:
            out.append("... truncated at %d chars" % limit)
            break
        out.append(piece)
        used += len(piece)
    return "".join(out)


def _search(args):
    root = _repo_root(args.get("path"))
    query = str(args.get("query") or "")
    if not query:
        raise ValueError("query must not be empty")
    limit = int(args.get("max_hits") or 80)
    files = _git(["ls-files"], cwd=root).splitlines()
    hits = []
    for rel in files:
        target = os.path.join(root, rel)
        try:
            if os.path.getsize(target) > 2_000_000:
                continue
            with open(target, encoding="utf-8", errors="replace") as fh:
                for n, line in enumerate(fh, 1):
                    if query in line:
                        hits.append("%s:%d:%s" % (rel, n, line.rstrip()[:300]))
                        if len(hits) >= limit:
                            return "\n".join(hits)
        except (OSError, UnicodeError):
            continue
    return "\n".join(hits) if hits else "no matches"


def _call(name, args):
    if name == "repo_clone":
        result = _clone(args)
        text = json.dumps(result, ensure_ascii=False)
    elif name == "repo_tree":
        text = _tree(args)
    elif name == "repo_read":
        text = _read(args)
    elif name == "repo_search":
        text = _search(args)
    else:
        raise ValueError("unknown tool: %s" % name)
    return {"content": [{"type": "text", "text": text}]}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        rid = msg.get("id")
        method = msg.get("method")
        if method == "initialize":
            result = {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "repo-mcp-smoke", "version": "0.1.0"},
            }
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            params = msg.get("params") or {}
            try:
                result = _call(params.get("name"), params.get("arguments") or {})
            except Exception as exc:
                result = {
                    "content": [{"type": "text", "text": "ERROR: %s" % exc}],
                    "isError": True,
                }
        elif method == "ping":
            result = {}
        else:
            if rid is not None:
                sys.stdout.write(json.dumps({
                    "jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32601, "message": "no method %r" % method},
                }) + "\n")
                sys.stdout.flush()
            continue
        if rid is not None:
            sys.stdout.write(json.dumps(
                {"jsonrpc": "2.0", "id": rid, "result": result},
                ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
