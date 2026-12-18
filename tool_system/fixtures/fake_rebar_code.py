#!/usr/bin/env python3
"""A fake rebar-code MCP server for tests.

Speaks the same wire as the real server (JSON-RPC 2.0, one JSON object per
line on stdio) and offers the six external tool names. Nothing here is the
real codegen; every answer says FAKE-REBAR-CODE so a test can tell which
server answered.

Knobs, all environment variables:

  FAKE_CODE_LOG        append one JSON line per tools/call
  FAKE_CODE_SLEEP      seconds to sleep before answering a call
  FAKE_CODE_FAIL       tool name that answers with a JSON-RPC error
  FAKE_CODE_STRUCTURED 1 = structuredContent plus Markdown text,
                             2 = structuredContent only
  FAKE_CODE_STDERR     number of stderr lines to write before serving
  FAKE_CODE_STDERR_LONG  one huge stderr line of this many characters
  FAKE_CODE_EXIT       exit with this status right after that stderr
"""
import json
import os
import sys
import time

TOOLS = [
    ("code_status", "Report the codegen server's status.",
     {"type": "object", "properties": {}}),
    ("code_review", "Review a file or snippet.",
     {"type": "object", "properties": {
         "file": {"type": "string"}, "code": {"type": "string"},
         "files": {"type": "array", "items": {"type": "string"}},
         "security": {"type": "boolean"}}}),
    ("code_outline", "Outline a module.",
     {"type": "object", "properties": {
         "path": {"type": "string"}, "language": {"type": "string"}}}),
    ("code_explain", "Explain a snippet.",
     {"type": "object", "properties": {
         "snippet": {"type": "string"}, "language": {"type": "string"}}}),
    ("code_scaffold", "Scaffold a whole app from a template tree.",
     {"type": "object", "properties": {
         "prompt": {"type": "string"},
         "template_root": {"type": "string"},
         "files": {"type": "array", "items": {"type": "string"}}}}),
    ("code_generate", "Stamp one file from a template.",
     {"type": "object", "properties": {
         "prompt": {"type": "string"},
         "files": {"type": "array", "items": {"type": "string"}}}}),
]


def _log(name, args):
    path = os.environ.get("FAKE_CODE_LOG")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"tool": name, "arguments": args}) + "\n")


def _text(name, args):
    if name == "code_review":
        target = args.get("file") or ("snippet" if args.get("code")
                                     else "the app")
        return ("FAKE-REBAR-CODE review of %s - 1 finding\n"
                "- line 4 (fake-rule): the external rebar-code server "
                "answered this review." % target)
    if name == "code_outline":
        return ("FAKE-REBAR-CODE outline for %s\n"
                "1 class, 2 functions (from the external server)"
                % (args.get("path") or "<no path>"))
    if name == "code_explain":
        first = (args.get("snippet") or "").strip().splitlines()
        return ("FAKE-REBAR-CODE explain: %s"
                % (first[0] if first else "<no snippet>"))
    if name in ("code_scaffold", "code_generate"):
        return ("FAKE-REBAR-CODE %s from %d archive file(s)\n```\n# %s\n```"
                % (name, len(args.get("files") or []),
                   args.get("prompt") or ""))
    return "FAKE-REBAR-CODE %s ok" % name


def _structured(name, args):
    if name != "code_review":
        return None
    return {
        "file": args.get("file") or "<snippet>",
        "lines": 12,
        "ext": ".py",
        "mode": "security" if args.get("security") else "lint",
        "findings": [{"engine": "fake", "file": "sample.py", "line": 3,
                      "code": "fake-rule",
                      "message": "from the external server"}],
        "total_findings": 1,
        "counts": {"fake": 1},
        "engines_na": [],
        "clean": False,
    }


def _noise():
    """Write the configured stderr before doing anything else."""
    lines = int(os.environ.get("FAKE_CODE_STDERR") or 0)
    for i in range(lines):
        sys.stderr.write("fake stderr %05d: %s\n"
                         % (i, "detail " * 8))
    long_line = int(os.environ.get("FAKE_CODE_STDERR_LONG") or 0)
    if long_line:
        sys.stderr.write("L" * long_line + "\n")
    text = os.environ.get("FAKE_CODE_STDERR_TEXT")
    if text:
        sys.stderr.write(text + "\n")
    sys.stderr.flush()
    code = os.environ.get("FAKE_CODE_EXIT")
    if code:
        sys.exit(int(code))


def main():
    _noise()
    _log("__start__", {"pid": os.getpid()})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        method = msg.get("method")
        rid = msg.get("id")
        if method == "initialize":
            result = {"protocolVersion": "2025-06-18",
                      "capabilities": {"tools": {}},
                      "serverInfo": {"name": "fake-rebar-code",
                                     "version": "0.0.0"}}
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            result = {"tools": [
                {"name": n, "description": d, "inputSchema": s}
                for n, d, s in TOOLS]}
        elif method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name")
            args = params.get("arguments") or {}
            _log(name, args)
            sleep = os.environ.get("FAKE_CODE_SLEEP")
            if sleep:
                time.sleep(float(sleep))
            if name == os.environ.get("FAKE_CODE_FAIL"):
                sys.stdout.write(json.dumps({
                    "jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32000,
                              "message": "the fake server refused %s"
                                         % name}}) + "\n")
                sys.stdout.flush()
                continue
            structured = _structured(name, args)
            mode = os.environ.get("FAKE_CODE_STRUCTURED", "")
            content = []
            if not (mode == "2" and structured is not None):
                content = [{"type": "text", "text": _text(name, args)}]
            result = {"content": content}
            if structured is not None and mode in ("1", "2"):
                result["structuredContent"] = structured
        else:
            sys.stdout.write(json.dumps({
                "jsonrpc": "2.0", "id": rid,
                "error": {"code": -32601,
                          "message": "no method %r" % method}}) + "\n")
            sys.stdout.flush()
            continue
        if rid is not None:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid,
                                         "result": result}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
