"""The MCP client that reaches the external rebar-code server.

Code mode used to execute in this repository (`tool_system/rebar_code.py`).
That file is now a compatibility copy: the code tools live in the rebar-code
repository and are served over MCP (JSON-RPC 2.0 on stdio), with the tools
named `code_status`, `code_review`, `code_outline`, `code_explain`,
`code_scaffold` and `code_generate`. This module is the only door between
rebar and that server: one long-lived server subprocess per client process,
one request at a time, a bounded wait per reply, and honest errors.

Where the server lives, in order:

  * `REBAR_CODE_CMD` - a full command line (split like a shell would)
  * `REBAR_CODE_SERVER` - the server executable/script
  * `REBAR_CODE_HOME/codegen/serve`, with `REBAR_CODE_HOME` defaulting to
    the sibling `rebar-code` checkout.

`REBAR_CODE_TIMEOUT` bounds one reply (default 30 s).
`REBAR_CODE_LOCAL=0` refuses the local compatibility copy entirely, so an
unavailable server is an honest refusal instead of an answer from the copy.
`REBAR_CODE=0` still disables code mode at the gates, before this module is
consulted.
"""
import atexit
import json
import os
import queue
import shlex
import shutil
import subprocess
import sys
import threading
import time

PROTOCOL = "2025-06-18"
DEFAULT_TIMEOUT = 30.0
_CLIENT = None
_CLIENT_LOCK = threading.Lock()


class RebarCodeError(RuntimeError):
    """The rebar-code server is missing, refused, timed out or crashed."""


def _rebar_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rebar_code_home():
    """Where the rebar-code checkout lives, or None when it is not there."""
    env = os.environ.get("REBAR_CODE_HOME")
    if env:
        return os.path.abspath(env)
    sibling = os.path.join(os.path.dirname(_rebar_root()), "rebar-code")
    return sibling if os.path.isdir(sibling) else None


def timeout():
    try:
        return max(0.1, float(os.environ.get("REBAR_CODE_TIMEOUT",
                                            DEFAULT_TIMEOUT)))
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT


def _launcher(path):
    """How to run a server file: its interpreter when it names one."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            first = fh.readline().strip()
    except OSError:
        return [path]
    if first.startswith("#!"):
        parts = shlex.split(first[2:].strip())
        if any("python" in os.path.basename(p) for p in parts[:2]):
            return [sys.executable, path]
        if parts:
            return parts + [path]
    return [sys.executable, path]


def server_command():
    """The argv that starts the rebar-code MCP server, or None."""
    cmd = os.environ.get("REBAR_CODE_CMD")
    if cmd:
        return shlex.split(cmd)
    server = os.environ.get("REBAR_CODE_SERVER")
    if server:
        return _launcher(server) if os.path.isfile(server) else \
            shlex.split(server)
    home = rebar_code_home()
    if home:
        serve = os.path.join(home, "codegen", "serve")
        if os.path.isfile(serve):
            return _launcher(serve)
    return None


def server_available():
    """True when a server command is configured and every file it names
    exists. Cheap: nothing is started and no import is attempted."""
    cmd = server_command()
    if not cmd:
        return False
    for tok in cmd:
        if os.sep in tok or tok.endswith(".py"):
            if not os.path.exists(tok):
                return False
    first = cmd[0]
    if os.sep in first:
        return os.path.isfile(first) and os.access(first, os.X_OK)
    return shutil.which(first) is not None


def local_fallback_allowed():
    """Whether the local compatibility copy may answer when no server is
    available. Explicit opt-out: REBAR_CODE_LOCAL=0."""
    return os.environ.get("REBAR_CODE_LOCAL", "1") != "0"


class Client:
    """One MCP connection over stdio, shared by every code-mode call."""

    def __init__(self, cmd=None):
        self._cmd = cmd
        self._proc = None
        self._lock = threading.RLock()
        self._next = 0
        self._lines = queue.Queue()
        self._stderr = []
        self._schemas = {}
        atexit.register(self.close)

    # -- process -----------------------------------------------------------
    def _command(self):
        return self._cmd or server_command()

    def _start(self):
        """Spawn and initialize. The lock is held by the caller."""
        if self._proc is not None and self._proc.poll() is None:
            return
        cmd = self._command()
        if not cmd:
            raise RebarCodeError(
                "no rebar-code server configured: set REBAR_CODE_HOME, "
                "REBAR_CODE_CMD or REBAR_CODE_SERVER")
        home = rebar_code_home()
        env = os.environ.copy()
        if home:
            env.setdefault("REBAR_CODE_HOME", home)
        self._lines = queue.Queue()
        self._stderr = []
        try:
            self._proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, bufsize=1,
                cwd=home if home and os.path.isdir(home) else None,
                env=env)
        except OSError as e:
            self._proc = None
            raise RebarCodeError("cannot start rebar-code (%s): %s"
                                 % (" ".join(cmd), e))
        proc = self._proc
        threading.Thread(target=self._read_stdout, args=(proc,),
                         daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(proc,),
                         daemon=True).start()
        try:
            self._request("initialize", {
                "protocolVersion": PROTOCOL,
                "capabilities": {},
                "clientInfo": {"name": "rebar", "version": "0.1.0"},
            })
            self._send({"jsonrpc": "2.0",
                        "method": "notifications/initialized",
                        "params": {}})
        except Exception:
            self._close_locked()
            raise

    def _read_stdout(self, proc):
        try:
            for line in proc.stdout:
                self._lines.put(line)
        except (ValueError, OSError):
            pass
        self._lines.put(None)

    def _read_stderr(self, proc):
        try:
            for line in proc.stderr:
                self._stderr.append(line.rstrip())
                if len(self._stderr) > 40:
                    del self._stderr[0]
        except (ValueError, OSError):
            pass

    def _close_locked(self, kill=False):
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if kill:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def close(self):
        with self._lock:
            self._close_locked()

    # -- wire --------------------------------------------------------------
    def _send(self, msg):
        proc = self._proc
        if proc is None or proc.poll() is not None:
            raise RebarCodeError("the rebar-code server is not running")
        try:
            proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise RebarCodeError("the rebar-code server stopped reading "
                                 "(%s)" % e)

    def _request(self, method, params):
        """One request/reply on the wire. The lock is held by the caller."""
        self._next += 1
        rid = self._next
        self._send({"jsonrpc": "2.0", "id": rid, "method": method,
                    "params": params})
        deadline = time.monotonic() + timeout()
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                self._close_locked(kill=True)
                raise RebarCodeError(
                    "rebar-code did not answer %s within %.1fs"
                    % (method, timeout()))
            try:
                line = self._lines.get(timeout=left)
            except queue.Empty:
                self._close_locked(kill=True)
                raise RebarCodeError(
                    "rebar-code did not answer %s within %.1fs"
                    % (method, timeout()))
            if line is None:
                rc = self._proc.returncode if self._proc else None
                tail = "\n".join(self._stderr[-5:])
                self._close_locked()
                raise RebarCodeError(
                    "the rebar-code server exited (method %r, code %s)%s"
                    % (method, rc, (": " + tail) if tail else ""))
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue  # not the wire: engine chatter
            if msg.get("id") != rid:
                continue
            if "error" in msg:
                err = msg["error"] or {}
                raise RebarCodeError("%s: %s" % (err.get("code"),
                                                err.get("message")))
            return msg.get("result") or {}

    # -- MCP surface -------------------------------------------------------
    def request(self, method, params):
        with self._lock:
            self._start()
            return self._request(method, params)

    def tools(self):
        return self.request("tools/list", {}).get("tools") or []

    def tool_schema(self, name):
        if name not in self._schemas:
            for t in self.tools():
                self._schemas[t.get("name")] = t.get("inputSchema") or {}
        return self._schemas.get(name)

    def call(self, name, arguments):
        res = self.request("tools/call", {"name": name,
                                         "arguments": arguments or {}})
        content = res.get("content") or []
        text = ""
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text += part.get("text") or ""
        if res.get("isError"):
            raise RebarCodeError(text or "the %s tool failed" % name)
        if res.get("structuredContent") is not None:
            out = res["structuredContent"]
            if isinstance(out, dict) and text and "markdown" not in out:
                out["markdown"] = text
            return out
        return text or None


def client():
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is None:
            _CLIENT = Client()
        return _CLIENT


def reset():
    """Drop the shared session.

    Tests change REBAR_CODE settings between cases, and the server command
    is read when the session starts."""
    global _CLIENT
    with _CLIENT_LOCK:
        old, _CLIENT = _CLIENT, None
    if old is not None:
        old.close()


# -- the code-mode surface -------------------------------------------------
# Tool names are the external contract; kinds are what the gates already know.
TOOL_FOR_KIND = {
    "status": "code_status",
    "review": "code_review",
    "outline": "code_outline",
    "explain": "code_explain",
    "scaffold": "code_scaffold",
    "generate": "code_generate",
}

# When the server's schema names a field differently, the first alias it
# actually declares wins. A schema with no properties accepts the canonical
# names unchanged.
_ARG_ALIASES = {
    "text": ("text", "query", "prompt", "request", "instruction", "input",
             "message"),
    "files": ("files", "paths", "archive", "file_list"),
    "path": ("path", "file", "target", "filename", "source_path"),
    "code": ("code", "source", "snippet", "content"),
    "language": ("language", "lang", "ext"),
    "security": ("security", "secure", "mode", "review_mode"),
}


def build_arguments(schema, desired):
    """Map the fields rebar has onto the fields the server declares."""
    props = (schema or {}).get("properties") or {}
    out = {}
    for key, value in desired.items():
        if value is None:
            continue
        if key in props:
            out[key] = value
            continue
        for alias in _ARG_ALIASES.get(key, ()):
            if alias in props:
                out[alias] = value
                break
        else:
            if not props or (schema or {}).get("additionalProperties", True):
                out[key] = value
    return out


def _answer_text(res):
    if isinstance(res, str):
        return res
    if isinstance(res, dict):
        for key in ("markdown", "text", "content", "answer", "value",
                    "summary"):
            value = res.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return None


_STRUCTURED_KEYS = (
    "file", "lines", "ext", "mode", "findings", "total_findings", "counts",
    "engines_na", "clean", "docstring", "imports", "classes", "functions",
    "renames", "files", "gate", "cegis", "warnings", "validated_ok",
    "validated_bad", "tokens_renamed", "total_lines", "new_name",
    "template", "strings", "skipped", "binaries", "dropped", "passes",
)


def shape_answer(kind, res, path=None):
    """External tool result -> the dict the code-mode renderer reads."""
    out = {"status": "done", "answer_source": "rebar-code"}
    out["tool"] = {"review": "review", "outline": "outline",
                   "explain": "explain",
                   "scaffold": "skeleton",
                   "generate": "skeleton"}.get(kind, kind)
    if kind in ("review", "outline", "explain"):
        out["action"] = kind
    elif kind in ("scaffold", "generate"):
        out["action"] = kind
    if isinstance(res, dict):
        for key in _STRUCTURED_KEYS:
            if key in res and res[key] is not None:
                out[key] = res[key]
        inner = res.get("result")
        if isinstance(inner, dict):
            for key in _STRUCTURED_KEYS:
                if key in inner and key not in out:
                    out[key] = inner[key]
    if kind == "review" and not out.get("file") and path:
        # the server may answer in prose only; the file it reviewed is still
        # the one this turn named, and the renderer's header needs it
        out["file"] = path
    text = _answer_text(res)
    if text:
        out["markdown"] = text
    elif not any(k in out for k in ("findings", "classes", "functions",
                                   "files", "gate")):
        out["markdown"] = "```json\n%s\n```" % json.dumps(
            res, indent=2, ensure_ascii=False, default=str)
    return out


def answer(kind, text="", files=None, path=None, code=None, language=None,
           security=False):
    """Call the external tool for this kind and shape its answer.

    Raises RebarCodeError when the server is not configured, times out,
    refuses or crashes - the caller decides what that means for the turn.
    """
    name = TOOL_FOR_KIND[kind]
    c = client()
    desired = {"text": text or None, "files": files or None,
               "path": path, "code": code, "language": language,
               "security": True if security else None}
    args = build_arguments(c.tool_schema(name), desired)
    return shape_answer(kind, c.call(name, args), path=path)


def code_mode(kind, text, files=None, path=None, code=None, language=None,
              security=False, local=None):
    """One code-mode request: external rebar-code when configured, else the
    explicit local compatibility copy (unless REBAR_CODE_LOCAL=0).

    Returns an answer dict, or None when there is nothing to answer with and
    the caller should fall through to the rest of the pipeline.
    """
    if server_available():
        try:
            return answer(kind, text=text, files=files, path=path, code=code,
                          language=language, security=security)
        except RebarCodeError as e:
            return {"status": "abstain", "reason": "no_tool", "tool": kind,
                    "detail": "rebar-code server: %s" % e}
    if local is None:
        return None
    if not local_fallback_allowed():
        return {"status": "abstain", "reason": "no_tool", "tool": kind,
                "detail": "no external rebar-code server is configured or "
                          "available, and REBAR_CODE_LOCAL=0 refuses the "
                          "local compatibility copy"}
    out = local()
    if not isinstance(out, (dict, str)):
        return None
    if isinstance(out, dict):
        out.setdefault("answer_source", "local")
    return out
