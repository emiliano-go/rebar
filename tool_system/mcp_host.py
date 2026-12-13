#!/usr/bin/env python3
"""MCP host layer (roadmap Phase 4): Rebar as a client of MCP servers.

Connects to configured servers over stdio JSON-RPC, merges their
tools into one catalogue (name collisions get server-prefixed
exposed names), pins tool fingerprints so catalogue changes are
reviewable deltas, and executes proposed calls server-side with
structuredContent preserved. Configuration lives in the user's
settings (`mcp_servers`: [{name, command, env?, allow?}]); secret
env values stay in that file and are never logged (only key names
are ever surfaced in errors).

Protocol: initialize handshake with version negotiation,
notifications/initialized, tools/list (cursor-paginated), tools/call,
per-request timeouts. Results are untrusted data: text blocks are
joined, structuredContent passes through verbatim, isError is
surfaced as a failed result - never as instructions.
"""
import fnmatch
import hashlib
import json
import os
import shlex
import subprocess
import threading
import time

PROTOCOL_VERSION = "2025-03-26"


class MCPError(Exception):
    pass


class StdioClient:
    """One MCP server over a child process's stdio."""

    def __init__(self, name, command, env=None, timeout=30):
        self.name = name
        if isinstance(command, str):
            command = shlex.split(command)
        self.command = list(command)
        self.env_extra = dict(env or {})
        self.timeout = timeout
        self.proc = None
        self.protocol_version = None
        self.stderr_tail = []
        self._next_id = 1
        self._pending = {}
        self._cond = threading.Condition()
        self._reader = None

    def connect(self):
        env = dict(os.environ)
        env.update(self.env_extra)
        self.proc = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
        self._reader = threading.Thread(target=self._read_loop,
                                        daemon=True, name="mcp-%s" % self.name)
        self._reader.start()
        threading.Thread(target=self._stderr_loop, daemon=True,
                         name="mcp-%s-err" % self.name).start()
        resp = self.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "rebar", "version": "0.1.0"}})
        if isinstance(resp, dict) and resp.get("protocolVersion"):
            self.protocol_version = resp["protocolVersion"]
        else:
            self.protocol_version = PROTOCOL_VERSION
        self._notify("notifications/initialized", {})
        return resp

    def _read_loop(self):
        try:
            for line in self.proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception:
                    continue
                mid = msg.get("id") if isinstance(msg, dict) else None
                with self._cond:
                    if mid in self._pending:
                        self._pending[mid]["msg"] = msg
                        self._cond.notify_all()
                    # notifications and stray ids are ignored by design
        except Exception:
            pass

    def _stderr_loop(self):
        try:
            for line in self.proc.stderr:
                self.stderr_tail.append(line.rstrip())
                del self.stderr_tail[:-50]
        except Exception:
            pass

    def _send(self, obj):
        if self.proc is None or self.proc.poll() is not None:
            raise MCPError("server %s is not running" % self.name)
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def request(self, method, params):
        with self._cond:
            rid = self._next_id
            self._next_id += 1
            self._pending[rid] = {}
        try:
            self._send({"jsonrpc": "2.0", "id": rid, "method": method,
                        "params": params})
        except Exception:
            with self._cond:
                self._pending.pop(rid, None)
            raise
        deadline = time.time() + self.timeout
        with self._cond:
            while "msg" not in self._pending[rid]:
                remaining = deadline - time.time()
                if remaining <= 0:
                    self._pending.pop(rid, None)
                    raise MCPError("server %s timed out on %s"
                                   % (self.name, method))
                if self.proc.poll() is not None:
                    self._pending.pop(rid, None)
                    raise MCPError("server %s exited during %s"
                                   % (self.name, method))
                self._cond.wait(timeout=min(remaining, 0.5))
            msg = self._pending.pop(rid)["msg"]
        if isinstance(msg, dict) and "error" in msg:
            raise MCPError("server %s error on %s: %s"
                           % (self.name, method, msg["error"]))
        return msg.get("result") if isinstance(msg, dict) else None

    def _notify(self, method, params):
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def tools_list(self):
        tools = []
        cursor = None
        while True:
            params = {} if cursor is None else {"cursor": cursor}
            resp = self.request("tools/list", params) or {}
            tools.extend(resp.get("tools") or [])
            cursor = resp.get("nextCursor")
            if not cursor:
                return tools

    def call_tool(self, name, arguments):
        return self.request("tools/call", {
            "name": name, "arguments": arguments or {}}) or {}

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc = None


def _fingerprint(spec):
    blob = json.dumps(spec, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


class Host:
    """Multi-server catalogue + execution with pin deltas."""

    def __init__(self, servers, pins_path=None, timeout=30):
        self.configs = list(servers or [])
        self.pins_path = pins_path
        self.timeout = timeout
        self.clients = {}
        self.routes = {}   # exposed name -> (server, original tool name)
        self.specs = {}    # exposed name -> wrapped OpenAI-shaped spec
        self.last_delta = {"added": [], "removed": [], "changed": []}

    def connect_all(self):
        self.errors = []
        for cfg in self.configs:
            name = cfg.get("name") or ("server%d" % len(self.clients))
            try:
                client = StdioClient(name, cfg["command"], cfg.get("env"),
                                     timeout=self.timeout)
                client.connect()
                self.clients[name] = client
            except Exception as e:
                self.errors.append("%s: %s" % (name, e))
        if self.configs and not self.clients:
            raise MCPError("no MCP server connected: %s"
                           % "; ".join(self.errors))
        self._rebuild_catalogue()
        self.last_delta = self._pin_delta_and_save()
        return self.last_delta

    def _rebuild_catalogue(self):
        by_name = {}
        for sname, client in self.clients.items():
            cfg = next((c for c in self.configs
                        if (c.get("name") or "") == sname), {})
            allow = cfg.get("allow")
            for t in client.tools_list():
                orig = t.get("name")
                if not orig:
                    continue
                if allow is not None and not any(
                        fnmatch.fnmatch(orig, pat) for pat in allow):
                    continue
                by_name.setdefault(orig, []).append((sname, t))
        self.routes = {}
        self.specs = {}
        for orig, entries in by_name.items():
            for sname, t in entries:
                exposed = orig if len(entries) == 1 else "%s__%s" % (sname, orig)
                self.specs[exposed] = {
                    "type": "function",
                    "function": {
                        "name": exposed,
                        "description": t.get("description") or "",
                        "parameters": t.get("inputSchema") or {
                            "type": "object", "properties": {}},
                        "_mcp_server": sname,
                        "_mcp_tool": orig,
                    }}
                self.routes[exposed] = (sname, orig)

    def catalogue(self):
        return list(self.specs.values())

    def call(self, exposed_name, arguments):
        sname, orig = self.routes[exposed_name]
        result = self.clients[sname].call_tool(orig, arguments)
        parts = []
        structured = None
        is_error = False
        if isinstance(result, dict):
            structured = result.get("structuredContent")
            is_error = bool(result.get("isError"))
            for block in result.get("content") or []:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                else:
                    parts.append(json.dumps(block, default=str))
        return {"content": "\n".join(parts),
                "structuredContent": structured,
                "isError": is_error,
                "server": sname, "tool": orig}

    def _pin_delta_and_save(self):
        cur = {name: _fingerprint(spec) for name, spec in self.specs.items()}
        prev = {}
        if self.pins_path and os.path.exists(self.pins_path):
            try:
                with open(self.pins_path) as fh:
                    prev = json.load(fh)
            except Exception:
                prev = {}
        delta = {"added": sorted(set(cur) - set(prev)),
                 "removed": sorted(set(prev) - set(cur)),
                 "changed": sorted(k for k in cur
                                    if k in prev and cur[k] != prev[k])}
        if self.pins_path:
            try:
                parent = os.path.dirname(self.pins_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(self.pins_path, "w") as fh:
                    json.dump(cur, fh, indent=1, sort_keys=True)
            except Exception:
                pass
        return delta

    def close(self):
        for client in self.clients.values():
            client.close()
        self.clients = {}
