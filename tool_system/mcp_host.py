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
from core_py.loud import fell_back as _fell_back
import fnmatch
import hashlib
import json
import os
import shlex
import subprocess
import threading
import time

# Latest protocol this client actually implements: cursor pagination,
# structured tool output and resource links.  A newer server may answer with
# its own latest version, which is kept in StdioClient.protocol_version; the
# 2026-07-28 spec is not implemented here yet.
PROTOCOL_VERSION = "2025-06-18"

# A child MCP server is untrusted input. One JSON-RPC message is one line, and
# a line is read with a limit so a server that never sends a newline cannot
# grow this process's memory without bound. The same cap is applied to stderr,
# where only a short tail is kept anyway.
MAX_LINE = int(os.environ.get("REBAR_MCP_MAX_CHILD_LINE",
                              str(8 * 1024 * 1024)))
# tools/list is cursor-paginated by the server. A server that repeats one
# cursor would otherwise keep this client in the loop forever.
MAX_TOOL_PAGES = int(os.environ.get("REBAR_MCP_MAX_TOOL_PAGES", "100"))
MAX_TOOLS = int(os.environ.get("REBAR_MCP_MAX_TOOLS", "10000"))
STDERR_LINE = 2000

# A spawned MCP server gets the environment it needs to run, not the parent's
# secrets. Anything server-specific belongs in its configured env block.
_CHILD_ENV_KEYS = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM",
    "TMPDIR", "TEMP", "TMP", "LANG", "LANGUAGE",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR", "DISPLAY", "WAYLAND_DISPLAY",
    "DBUS_SESSION_BUS_ADDRESS",
    "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT",
)


def _child_env(extra=None):
    """Minimal environment for a child MCP server plus its configured values."""
    env = {key: os.environ[key] for key in _CHILD_ENV_KEYS
           if key in os.environ}
    for key, value in os.environ.items():
        if key.startswith("LC_"):
            env[key] = value
    env.update(extra or {})
    return env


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
        self.server_info = {}
        self.instructions = ""
        self.stderr_tail = []
        self.log_tail = []
        self.list_changed = []
        self._next_id = 1
        self._pending = {}
        self._cond = threading.Condition()
        self._write_lock = threading.Lock()
        self._reader = None

    def connect(self):
        env = _child_env(self.env_extra)
        # JSON-RPC over stdio is UTF-8 on the wire (MCP spec). Decoding with
        # the locale encoding instead would kill the reader thread on the
        # first non-ASCII result under a C/ASCII locale and surface as a
        # misleading timeout; invalid bytes are replaced, never fatal.
        self.proc = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, env=env,
            encoding="utf-8", errors="replace")
        self._reader = threading.Thread(target=self._read_loop,
                                        daemon=True, name="mcp-%s" % self.name)
        self._reader.start()
        threading.Thread(target=self._stderr_loop, daemon=True,
                         name="mcp-%s-err" % self.name).start()
        try:
            resp = self.request("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "rebar", "version": "0.1.0"}})
            resp = resp if isinstance(resp, dict) else {}
            self.protocol_version = (resp.get("protocolVersion")
                                     or PROTOCOL_VERSION)
            self.server_info = resp.get("serverInfo") or {}
            self.instructions = resp.get("instructions") or ""
            self._notify("notifications/initialized", {})
        except BaseException:
            # A child whose handshake failed is unreachable: no caller holds
            # a client for it, so nothing would ever close it. Reap it here.
            self.close()
            raise
        return resp

    def _read_loop(self):
        try:
            while True:
                line = self.proc.stdout.readline(MAX_LINE + 1)
                if not line:
                    break
                if len(line) > MAX_LINE:
                    # discard the tail of this line without keeping it
                    while line and not line.endswith("\n"):
                        line = self.proc.stdout.readline(MAX_LINE + 1)
                    continue
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception:
                    _fell_back()
                    continue
                if not isinstance(msg, dict):
                    continue
                if msg.get("method") is not None:
                    if msg.get("id") is not None:
                        self._answer_server_request(msg)
                    else:
                        self._note_notification(msg)
                    continue
                mid = msg.get("id")
                with self._cond:
                    if mid in self._pending:
                        self._pending[mid]["msg"] = msg
                        self._cond.notify_all()
                    # A response for an id nobody waits on (a timed-out
                    # request) is ignored by design.
        except Exception:
            _fell_back()
            pass

    def _answer_server_request(self, msg):
        """Answer requests the server sends to this client.

        Ignoring them leaves the server blocked until its own timeout, so
        ping is answered and every capability this client does not implement
        gets an explicit JSON-RPC error instead of silence.
        """
        method = msg.get("method")
        mid = msg.get("id")
        if method == "ping":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {}}
        elif method == "roots/list":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"roots": []}}
        else:
            resp = {"jsonrpc": "2.0", "id": mid,
                    "error": {"code": -32601,
                              "message": "Method not found: %s" % method}}
        try:
            self._send(resp)
        except Exception:
            _fell_back()
            pass

    def _note_notification(self, msg):
        method = msg.get("method") or ""
        params = msg.get("params") or {}
        if method == "notifications/message":
            entry = {"level": params.get("level"),
                     "logger": params.get("logger"),
                     "data": str(params.get("data"))[:STDERR_LINE]}
            self.log_tail.append(entry)
            del self.log_tail[:-50]
            return
        if method.endswith("/list_changed"):
            kind = method[len("notifications/"):-len("/list_changed")]
            if kind not in self.list_changed:
                self.list_changed.append(kind)

    def _stderr_loop(self):
        try:
            while True:
                line = self.proc.stderr.readline(MAX_LINE + 1)
                if not line:
                    break
                if len(line) > MAX_LINE:
                    while line and not line.endswith("\n"):
                        line = self.proc.stderr.readline(MAX_LINE + 1)
                    line = "(stderr line over %d bytes)" % MAX_LINE
                self.stderr_tail.append(line.rstrip()[:STDERR_LINE])
                del self.stderr_tail[:-50]
        except Exception:
            _fell_back()
            pass

    def _send(self, obj):
        # Several turns can share one server.  The reader demultiplexes by
        # request id, but a JSON line written by two threads at once would
        # interleave on the pipe and corrupt both requests, so the write
        # side is serialized while requests themselves stay overlapped.
        with self._write_lock:
            if self.proc is None or self.proc.poll() is not None:
                raise MCPError("server %s is not running" % self.name)
            self.proc.stdin.write(json.dumps(obj) + "\n")
            self.proc.stdin.flush()

    def request(self, method, params):
        # A closed client has no process to answer; say so as an MCP error
        # instead of failing later with an AttributeError on None.
        proc = self.proc
        if proc is None:
            raise MCPError("server %s is not running" % self.name)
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
                if proc.poll() is not None:
                    self._pending.pop(rid, None)
                    raise MCPError("server %s exited during %s"
                                   % (self.name, method))
                self._cond.wait(timeout=min(remaining, 0.5))
            msg = self._pending.pop(rid)["msg"]
        if isinstance(msg, dict) and "error" in msg:
            detail = str(msg["error"])
            if len(detail) > 300:
                detail = detail[:297] + "..."
            raise MCPError("server %s error on %s: %s"
                           % (self.name, method, detail))
        return msg.get("result") if isinstance(msg, dict) else None

    def _notify(self, method, params):
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def tools_list(self):
        tools = []
        cursor = None
        for _page in range(max(1, MAX_TOOL_PAGES)):
            params = {} if cursor is None else {"cursor": cursor}
            resp = self.request("tools/list", params) or {}
            batch = resp.get("tools") or []
            if not isinstance(batch, list):
                raise MCPError("server %s returned a non-list tools field"
                               % self.name)
            tools.extend(batch)
            if len(tools) > MAX_TOOLS:
                raise MCPError("server %s lists more than %d tools; refusing "
                               "the catalogue" % (self.name, MAX_TOOLS))
            cursor = resp.get("nextCursor")
            if not cursor:
                return tools
        raise MCPError("server %s kept paginating tools/list past %d pages; "
                       "refusing the catalogue"
                       % (self.name, max(1, MAX_TOOL_PAGES)))

    def call_tool(self, name, arguments):
        return self.request("tools/call", {
            "name": name, "arguments": arguments or {}}) or {}

    def close(self):
        proc = self.proc
        if proc is None:
            return
        # Spec shutdown for stdio: close the child's input first so it can
        # exit on EOF, then escalate to SIGTERM and only then SIGKILL.
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            _fell_back()
            pass
        try:
            proc.wait(timeout=2)
        except Exception:
            _fell_back()
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                _fell_back()
                try:
                    proc.kill()
                except Exception:
                    _fell_back()
                    pass
                # Always reap: a killed child that is never waited for stays
                # a zombie and its pipes stay open.
                try:
                    proc.wait(timeout=5)
                except Exception:
                    _fell_back()
                    pass
        self.proc = None


def _content_text(block):
    """Render one MCP content block as text for the model.

    Binary payloads are described, never pasted: a base64 image in the
    context is both useless to a text model and a context bomb.  Resource
    text is kept because it is readable data the model can use.
    """
    if isinstance(block, str):
        return block
    if not isinstance(block, dict):
        return json.dumps(block, default=str)
    kind = block.get("type")
    if kind == "text":
        return str(block.get("text", ""))
    if kind in ("image", "audio"):
        data = block.get("data") or ""
        return "[%s %s, %d bytes]" % (
            kind, block.get("mimeType") or "unknown", len(data))
    if kind == "resource_link":
        return "[resource_link %s %s]" % (
            block.get("name") or "", block.get("uri") or "")
    if kind == "resource":
        res = block.get("resource") or {}
        uri = res.get("uri") or ""
        if res.get("text") is not None:
            return "[resource %s]\n%s" % (uri, res.get("text"))
        blob = res.get("blob") or ""
        return "[resource %s %s, %d bytes]" % (
            uri, res.get("mimeType") or "", len(blob))
    # Unknown block: keep its metadata, drop any raw payload field.
    safe = {k: v for k, v in block.items() if k not in ("data", "blob")}
    return json.dumps(safe, default=str)


def _fingerprint(spec):
    blob = json.dumps(spec, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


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
        self.closed = False

    def connect_all(self):
        self.errors = []
        # Two configured servers under one name would both be spawned and the
        # second client would silently replace the first in `clients`: the
        # replaced child is then unreachable and `close()` can never reap it.
        # Routing is by name, so a duplicate is a configuration error, not
        # something to merge - refuse it before anything is spawned.
        names = []
        for i, cfg in enumerate(self.configs):
            name = cfg.get("name") or ("server%d" % i)
            if name in names or name in self.clients:
                raise MCPError("duplicate MCP server name %r in configuration"
                               % name)
            names.append(name)
        self.closed = False
        for i, cfg in enumerate(self.configs):
            name = names[i]
            try:
                client = StdioClient(name, cfg["command"], cfg.get("env"),
                                     timeout=self.timeout)
                client.connect()
                self.clients[name] = client
            except Exception as e:
                _fell_back()
                self.errors.append("%s: %s" % (name, e))
        if self.configs and not self.clients:
            raise MCPError("no MCP server connected: %s"
                           % "; ".join(self.errors))
        try:
            self._rebuild_catalogue()
        except BaseException:
            # The clients connected but the catalogue they feed is unusable;
            # keeping them alive would leak one child per configured server.
            self.close()
            raise
        try:
            self.last_delta = self._pin_delta_and_save()
        except BaseException:
            self.close()
            raise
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

    def call(self, exposed_name, arguments, permit=None):
        if self.closed:
            raise MCPError("MCP host is closed; cannot call %s"
                           % exposed_name)
        if exposed_name not in self.routes:
            raise MCPError("unknown MCP tool %s" % exposed_name)
        sname, orig = self.routes[exposed_name]
        # The catalogue filter is a discovery gate, not a permanent grant:
        # configuration/profile can change after the tool list was built, and
        # a caller must still be checked at the moment of execution.
        cfg = next((c for c in self.configs
                    if (c.get("name") or "") == sname), {})
        allow = cfg.get("allow")
        if allow is not None and not any(
                fnmatch.fnmatch(orig, pat) for pat in allow):
            raise MCPError("MCP tool %s is no longer allowed on server %s"
                           % (orig, sname))
        if permit is not None:
            spec = self.specs.get(exposed_name) or {}
            fn = spec.get("function")
            if fn is None or not permit(fn):
                raise MCPError("MCP tool %s is blocked by the active access "
                               "profile" % exposed_name)
        result = self.clients[sname].call_tool(orig, arguments)
        parts = []
        structured = None
        is_error = False
        if isinstance(result, dict):
            structured = result.get("structuredContent")
            is_error = bool(result.get("isError"))
            content = result.get("content")
            if isinstance(content, list):
                blocks = content
            elif content is None:
                blocks = []
            else:
                blocks = [content]
            for block in blocks:
                parts.append(_content_text(block))
            # A server may return structuredContent only; the text form is
            # then the JSON, which is what later steps can bind from.
            if not parts and structured is not None:
                parts.append(json.dumps(structured, ensure_ascii=False,
                                        default=str))
        elif result is not None:
            parts.append(_content_text(result))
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
            except Exception as e:
                self.last_delta = {"added": [], "removed": [], "changed": []}
                raise MCPError("MCP pin file %s is unreadable (%s); refusing "
                               "the catalogue until it is repaired or removed"
                               % (self.pins_path, e))
            if not isinstance(prev, dict):
                self.last_delta = {"added": [], "removed": [], "changed": []}
                raise MCPError("MCP pin file %s is not a JSON object; refusing "
                               "the catalogue" % self.pins_path)
        delta = {"added": sorted(set(cur) - set(prev)),
                 "removed": sorted(set(prev) - set(cur)),
                 "changed": sorted(k for k in cur
                                    if k in prev and cur[k] != prev[k])}
        self.last_delta = delta
        if delta["changed"]:
            raise MCPError(
                "MCP tool definition changed: %s; refusing to load the "
                "catalogue. Review the server and remove or update its pin "
                "entry to proceed." % ", ".join(delta["changed"]))
        if self.pins_path:
            tmp = None
            try:
                parent = os.path.dirname(self.pins_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                tmp = "%s.tmp.%d" % (self.pins_path, os.getpid())
                with open(tmp, "w") as fh:
                    json.dump(cur, fh, indent=1, sort_keys=True)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.chmod(tmp, 0o600)
                os.replace(tmp, self.pins_path)
            except Exception as e:
                if tmp:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                raise MCPError("cannot save MCP pins to %s: %s"
                               % (self.pins_path, e))
        return delta

    def close(self):
        self.closed = True
        for client in self.clients.values():
            client.close()
        self.clients = {}
