"""The MCP client that reaches the REBAR tool server in rebar-mcp.

The model's engine no longer holds the tool implementations: they live in the
rebar-mcp repository and are served over MCP (JSON-RPC 2.0 on stdio). This
module is the only door between the two: one long-lived server subprocess per
client process, one request at a time, no re-connect per turn.

The server is `rebar_mcp_server.server` from rebar-mcp. Its location is
REBAR_MCP_HOME, else the installed package, else the sibling checkout. The
rules layer (core_py) stays here in rebar, so the child also gets this
checkout on PYTHONPATH - the dependency points from the tool server to the
rules, never the other way round.
"""
from core_py.loud import fell_back as _fell_back
from core_py import attest, observe
import atexit
import importlib.util
import json
import os
import re
import secrets
import subprocess
import sys
import threading

PROTOCOL = "2025-06-18"

# Names that look like credentials are not forwarded to the tool server. It
# needs workspace configuration, not the model's or a cloud provider's keys,
# and a stdio child is exactly the place a leaked key would be read back from.
# This is the same heuristic DSH's scrubbedParentEnv uses for its children.
_SENSITIVE_ENV = re.compile(r"KEY|PASSWORD|SECRET|TOKEN|CREDENTIAL|AUTH", re.I)
# Engine credentials are never workspace configuration, even though they
# carry the REBAR_ prefix that is otherwise preserved.
_ENGINE_ONLY_ENV = frozenset({"REBAR_API_KEY", "REBAR_API_KEYS"})
# Plain process facts a child needs to run at all.
_KEEP_ENV = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "PWD", "TERM", "TMPDIR",
    "TEMP", "TMP", "LANG", "LANGUAGE", "PYTHONPATH", "VIRTUAL_ENV",
    "SYSTEMROOT", "COMSPEC", "PATHEXT", "WINDIR",
})
# Prefixes that are workspace configuration (or locale/proxy routing), not
# credentials: REBAR_* is how this deployment passes its tool settings.
_KEEP_PREFIX = ("REBAR_", "LC_", "XDG_")
_KEEP_PROXY = frozenset({
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY",
    "http_proxy", "https_proxy", "no_proxy", "all_proxy",
})


def child_env(parent=None):
    """The environment the tool server child may see.

    Mirrors DSH's scrubbedParentEnv: credential-shaped names and DSH_* are
    dropped, while PATH/HOME/locale/proxy survive. REBAR_* names are kept
    because they are the workspace configuration the child reads (policy,
    registry, data root, ...), except the engine's own API keys which the
    child never needs. PYTHONPATH is set explicitly by the caller afterwards.
    """
    parent = os.environ if parent is None else parent
    env = {}
    for name, value in parent.items():
        if name.startswith("DSH_"):
            continue
        if name in _ENGINE_ONLY_ENV:
            continue
        keep = (name in _KEEP_ENV or name in _KEEP_PROXY
                or name.startswith(_KEEP_PREFIX))
        if not keep and _SENSITIVE_ENV.search(name):
            continue
        env[name] = value
    return env


class McpError(RuntimeError):
    """The tool server refused, crashed, or spoke something else."""


def _rebar_root():
    try:
        import core_py
        return os.path.dirname(os.path.dirname(os.path.abspath(
            core_py.__file__)))
    except Exception:
        _fell_back()
        return os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))


def mcp_home():
    """Where the rebar-mcp checkout/package lives."""
    env = os.environ.get("REBAR_MCP_HOME")
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    try:
        spec = importlib.util.find_spec("rebar_mcp_server")
    except Exception:
        _fell_back()
        spec = None
    if spec and spec.submodule_search_locations:
        pkg = list(spec.submodule_search_locations)[0]
        return os.path.dirname(os.path.abspath(pkg))
    sibling = os.path.join(os.path.dirname(_rebar_root()), "rebar-mcp")
    if os.path.isdir(sibling):
        return sibling
    raise McpError(
        "cannot find rebar-mcp: set REBAR_MCP_HOME or install rebar-tools "
        "(looked in %r)" % sibling)


class Client:
    """One MCP connection over stdio, shared by every ToolCtl in a process."""

    def __init__(self):
        self._proc = None
        self._lock = threading.RLock()
        self._next = 0
        self._prewarm_error = None
        self._prewarm_thread = None
        # Proves to the child that this process started it; a second client on
        # the same stdio pipe does not know it.
        self.caller_token = secrets.token_urlsafe(32)
        atexit.register(self.close)

    # -- process -----------------------------------------------------------
    def _env(self):
        home = mcp_home()
        root = _rebar_root()
        env = child_env()
        parts = [home, root, os.path.join(root, "tool_system")]
        # Keep the inherited tail, but one entry per path: the parent already
        # has this checkout on its path in a suite run, and a duplicate entry
        # in the child's sys.path is an import that can resolve to a stale
        # copy of the module it just loaded.
        for part in (env.get("PYTHONPATH") or "").split(os.pathsep):
            if part and part not in parts:
                parts.append(part)
        env["PYTHONPATH"] = os.pathsep.join(parts)
        env.setdefault("REBAR_MCP_HOME", home)
        # The child is reachable by anything that shares its stdio, so it
        # requires the caller token and treats each session as a capability.
        env["REBAR_MCP_STRICT"] = "1"
        env["REBAR_MCP_CALLER_TOKEN"] = self.caller_token
        # The engine's own proxy drives record writes and settings through the
        # raw ToolCtl methods; model-facing turns still go through handle()
        # and its confirmation gate.
        env.setdefault("REBAR_MCP_ALLOW_RAW_WRITES", "1")
        # the big loop stages a turn's writes in the engine and writes them at its end
        # calling one needs the method list, seeing that it exists needs the attribute list
        for setting in ("REBAR_MCP_METHOD_ALLOW", "REBAR_MCP_ATTR_ALLOW"):
            allowed = [n for n in env.get(setting, "").split(",") if n]
            env[setting] = ",".join(allowed + [
                "converse", "take_files", "stage_open", "staged_call", "stage_savepoint", "stage_rollback", "stage_changes",
                "stage_commit", "stage_discard", "web_turn_begin", "web_turn_end", "answer_value", "web_allowed", "documents_answer", "documents_find", "documents_named", "loop_lane", "judge_answer", "web_look", "warm_models", "_code_commands_look_like",
                "_strip_polite_wrapper", "_prepare_referents"])
        return env, home

    def _start(self):
        if self._prewarm_error is not None:
            raise McpError("the REBAR tool server failed to start: %s"
                           % self._prewarm_error)
        if self._proc is not None and self._proc.poll() is None:
            return
        env, _home = self._env()
        proc = None
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "rebar_mcp_server.server"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                env=env, text=True, bufsize=1)
            self._proc = proc
            self._request("initialize", {
                "protocolVersion": PROTOCOL,
                "capabilities": {},
                "clientInfo": {"name": "rebar", "version": "0.1.0"},
            })
            self._notify("notifications/initialized", {})
        except Exception as exc:
            if proc is not None:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    _fell_back()
                    pass
            self._proc = None
            self._prewarm_error = "%s: %s" % (type(exc).__name__, exc)
            raise McpError("the REBAR tool server failed to start: %s"
                           % self._prewarm_error) from exc

    def prewarm(self):
        """Start the subprocess in the background; do not block server startup."""
        with self._lock:
            if self._prewarm_error is not None:
                return
            if self._proc is not None and self._proc.poll() is None:
                return
            if self._prewarm_thread is not None and self._prewarm_thread.is_alive():
                return

            def run():
                try:
                    with self._lock:
                        self._start()
                except Exception as exc:
                    sys.stderr.write(
                        "rebar-api: tool server failed to start: %s\n" % exc)
                    sys.stderr.flush()

            self._prewarm_thread = threading.Thread(
                target=run, name="rebar-tool-prewarm", daemon=True)
            self._prewarm_thread.start()

    def close(self):
        proc, self._proc = self._proc, None
        self._prewarm_error = None
        self._prewarm_thread = None
        if proc is None:
            return
        try:
            proc.stdin.close()
        except Exception:
            _fell_back()
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            _fell_back()
            proc.kill()

    # -- wire --------------------------------------------------------------
    def _send(self, msg):
        if self._proc is None or self._proc.poll() is not None:
            raise McpError("the REBAR tool server is not running")
        # ensure_ascii, not pretty unicode: the child reads UTF-8 text, and a
        # lone surrogate (legal JSON escape, not encodable text) in a string
        # made this write raise UnicodeEncodeError and fail the whole turn.
        # Escaped, the line is always ASCII and the child's JSON reader gets
        # the same value back.
        self._proc.stdin.write(json.dumps(msg, ensure_ascii=True) + "\n")
        self._proc.stdin.flush()

    def _notify(self, method, params):
        with self._lock:
            self._send({"jsonrpc": "2.0", "method": method,
                        "params": params})

    def _request(self, method, params):
        with self._lock:
            if self._proc is None:
                # _start is already holding the lock when it sends initialize
                raise McpError("no server")
            self._next += 1
            rid = self._next
            self._send({"jsonrpc": "2.0", "id": rid, "method": method,
                        "params": params})
            while True:
                line = self._proc.stdout.readline()
                if not line:
                    raise McpError("the REBAR tool server exited (method %r)"
                                   % method)
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue  # not the wire: engine chatter, already on stderr
                if msg.get("id") != rid:
                    continue
                if "error" in msg:
                    err = msg["error"] or {}
                    raise McpError("%s: %s" % (err.get("code"),
                                              err.get("message")))
                return msg.get("result") or {}

    # -- MCP surface -------------------------------------------------------
    def call(self, name, arguments):
        params = {"name": name, "arguments": arguments or {}}
        meta = {"turn": observe.current_turn(),      # so the server's lines name the same turn
                "attest": attest.ledger() is not None}
        if any(meta.values()):
            params["_meta"] = meta
        res = self.request("tools/call", params)
        attest.unpack((res.get("_meta") or {}).get("attest"))
        if res.get("structuredContent") is not None:
            # the server already sent the object: no second parse of the text
            return res["structuredContent"]
        content = res.get("content") or []
        text = content[0].get("text") if content else ""
        if res.get("isError"):
            if isinstance(text, str) and text.startswith("AccessDenied:"):
                # the server's policy refusal, restored to its own type so a
                # caller can tell "denied" from "the tool broke"
                from core_py.rebar_access import AccessDenied
                raise AccessDenied("mcp", "call", note=text)
            raise McpError(text or "the tool call failed")
        try:
            return json.loads(text) if text else None
        except ValueError:
            return text

    def request(self, method, params):
        with self._lock:
            self._start()
            return self._request(method, params)

    def tools(self):
        return self.request("tools/list", {}).get("tools") or []


_CLIENT = None
_CLIENT_LOCK = threading.Lock()


def client():
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is None:
            _CLIENT = Client()
        return _CLIENT
