#!/usr/bin/env python3
"""Catalog compatibility harness for MCP servers.

Connects a catalog of stdio MCP servers exactly the way Rebar's host does,
then reports what each one actually speaks: negotiated protocol version,
tool count and pages, schema quirks, duplicate tool names, server stderr,
logging notifications and list_changed notifications.  Optionally calls one
tool per server and reports the content-block shape that came back.

Usage:
  python mcp_catalog_compat.py --catalog integrations/mcp-servers.json.example
  python mcp_catalog_compat.py --server time=/path/to/mcp-server-time \
      --server everything="/path/node_modules/.bin/mcp-server-everything"
  python mcp_catalog_compat.py --catalog cat.json --call echo:{"message":"hi"}
  python mcp_catalog_compat.py --catalog cat.json --json report.json

Exit status is 0 when every server connected and listed tools, 1 otherwise.
The catalog may be the settings shape ([{name, command, env, allow}]), the
Claude-style {"mcpServers": {name: {command, args, env}}} shape, or a plain
{name: {command, args, env}} mapping.
"""
from core_py.loud import fell_back as _fell_back
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mcp_host  # noqa: E402


def _command(cfg):
    cmd = cfg.get("command")
    if isinstance(cmd, list):
        return [str(x) for x in cmd]
    args = [str(x) for x in cfg.get("args") or []]
    return ([cmd] if cmd else []) + args


def load_catalog(path):
    with open(path) as fh:
        data = json.load(fh)
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict) and isinstance(data.get("mcpServers"), dict):
        entries = [dict(cfg, name=name) for name, cfg in data["mcpServers"].items()]
    elif isinstance(data, dict):
        entries = [dict(cfg, name=name) for name, cfg in data.items()]
    else:
        raise SystemExit("catalog %s is not a server list" % path)
    out = []
    for cfg in entries:
        if not isinstance(cfg, dict):
            continue
        if cfg.get("disabled"):
            continue
        out.append({"name": cfg.get("name") or "server",
                    "command": _command(cfg),
                    "env": cfg.get("env") or {},
                    "allow": cfg.get("allow")})
    return out


def probe(cfg, call, timeout):
    """Connect one server and describe its native behavior."""
    report = {"server": cfg["name"], "command": cfg["command"],
              "connected": False, "tools": 0, "errors": []}
    host = mcp_host.Host([cfg], timeout=timeout)
    try:
        host.connect_all()
        client = host.clients[cfg["name"]]
        report.update({
            "connected": True,
            "protocol_version": client.protocol_version,
            "server_info": client.server_info,
            "tools": len(host.specs),
            "tool_names": sorted(host.specs),
            "stderr_tail": client.stderr_tail[-5:],
            "log_tail": client.log_tail[-5:],
            "list_changed": list(client.list_changed),
        })
        schemas = [(spec.get("function") or {}).get("parameters") or {}
                   for spec in host.specs.values()]
        report["schema_quirks"] = {
            "missing_input_schema": sum(1 for s in schemas if not s),
            "non_object_schema": sum(1 for s in schemas
                                     if s and s.get("type") not in (None, "object")),
            "no_properties": sum(1 for s in schemas if not s.get("properties")),
            "has_ref": sum(1 for s in schemas if "$ref" in s),
        }
        report["duplicate_tool_names"] = len(host.routes) - len(
            {orig for (_srv, orig) in host.routes.values()})
        if call:
            name, _, raw = call.partition(":")
            try:
                args = json.loads(raw) if raw.strip() else {}
            except ValueError as e:
                report["call"] = {"name": name,
                                  "error": "bad JSON args: %s" % e}
                args = None
            if args is not None:
              try:
                result = host.call(name, args)
                report["call"] = {"name": name, "isError": result["isError"],
                                  "content": result["content"][:400],
                                  "content_chars": len(result["content"]),
                                  "structured": result.get("structuredContent")
                                  is not None}
              except Exception as e:
                report["call"] = {"name": name, "error": str(e)}
    except Exception as e:
        report["errors"].append(str(e))
    finally:
        try:
            host.close()
        except Exception:
            _fell_back()
            pass
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", action="append", default=[])
    ap.add_argument("--server", action="append", default=[],
                    help="name=command (command is shlex-split)")
    ap.add_argument("--call", default=None, help="tool or tool:{json args}")
    ap.add_argument("--timeout", type=float, default=20)
    ap.add_argument("--json", default=None, help="write the report here")
    args = ap.parse_args(argv)

    servers = []
    for path in args.catalog:
        servers.extend(load_catalog(path))
    import shlex
    for spec in args.server:
        name, _, cmd = spec.partition("=")
        servers.append({"name": name, "command": shlex.split(cmd), "env": {}})
    if not servers:
        ap.error("give --catalog or --server")

    reports = []
    print("%-14s %-8s %-10s %6s  %s"
          % ("server", "connect", "protocol", "tools", "notes"))
    for cfg in servers:
        r = probe(cfg, args.call, args.timeout)
        reports.append(r)
        notes = []
        if r.get("list_changed"):
            notes.append("list_changed=%s" % ",".join(r["list_changed"]))
        if r.get("duplicate_tool_names"):
            notes.append("dup-tool-names=%d" % r["duplicate_tool_names"])
        if r.get("call", {}).get("error"):
            notes.append("call-error=%s" % r["call"]["error"][:60])
        if r.get("call"):
            notes.append("call=%s isError=%s" % (
                r["call"].get("name"), r["call"].get("isError")))
        if r.get("stderr_tail"):
            notes.append("stderr=%d line(s)" % len(r["stderr_tail"]))
        for err in r["errors"]:
            notes.append("error=%s" % err[:100])
        print("%-14s %-8s %-10s %6d  %s"
              % (r["server"], "ok" if r["connected"] else "FAIL",
                 r.get("protocol_version", "-"), r["tools"],
                 "; ".join(notes) or "-"))
        quirks = r.get("schema_quirks") or {}
        if any(quirks.values()):
            print("  schema quirks: %s" % json.dumps(quirks, sort_keys=True))
        if r.get("call"):
            print("  call result: %s" % json.dumps(r["call"])[:500])
        for line in r.get("stderr_tail") or []:
            print("  stderr: %s" % line[:200])

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(reports, fh, indent=1, sort_keys=True, default=str)
        print("report: %s" % args.json)
    return 0 if all(r["connected"] and r["tools"] for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
