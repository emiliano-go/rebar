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
    the sibling `rebar-code` checkout of the shared repository's MAIN
    worktree (so a linked worktree under /var/tmp still finds the checkout
    next to the main one), then of this checkout's own parent.

`REBAR_CODE_TIMEOUT` bounds one reply (default 30 s).
`REBAR_CODE_LOCAL=0` refuses the local compatibility copy entirely, so an
unavailable server is an honest refusal instead of an answer from the copy.
`REBAR_CODE=0` still disables code mode at the gates, before this module is
consulted.

The server's stderr is captured with bounded memory: the last
`REBAR_CODE_STDERR_LINES` lines (default 200) in a ring, one line capped at
`STDERR_LINE_MAX` characters, and an optional spill file
(code-stderr.log with code=trace, capped at `REBAR_CODE_STDERR_LOG_MAX` bytes). An
error quotes the last `REBAR_CODE_STDERR_TAIL` lines (default 20) and says
how many earlier lines were dropped instead of losing them silently.
"""
from core_py import observe
from core_py.loud import fell_back as _fell_back
import atexit
import collections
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
DEFAULT_STDERR_LINES = 200
DEFAULT_STDERR_TAIL = 20
STDERR_LINE_MAX = 4096
DEFAULT_STDERR_LOG_MAX = 262144
_CLIENT = None
_CLIENT_LOCK = threading.Lock()
_MAIN_WORKTREE = {}


class RebarCodeError(RuntimeError):
    """The rebar-code server is missing, refused, timed out or crashed."""


def _rebar_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git_main_worktree(root):
    """The main worktree of the repository that contains root, or None.

    In a linked worktree (`git worktree add`) the checkout at root is not
    the repository's main worktree, and the sibling rebar-code checkout
    lives next to the main one. `git rev-parse --git-common-dir` names the
    shared git directory; its parent is the main worktree for an ordinary
    (non-bare) repository. A bare or unusual layout falls back to the first
    entry of `git worktree list --porcelain`."""
    root = os.path.abspath(root)
    if root in _MAIN_WORKTREE:
        return _MAIN_WORKTREE[root]
    if not os.path.exists(os.path.join(root, ".git")):
        # Not a checkout (installed package, copied tree): no git to ask.
        _MAIN_WORKTREE[root] = None
        return None
    found = None
    try:
        proc = subprocess.run(
            ["git", "-C", root, "rev-parse", "--git-common-dir"],
            capture_output=True, text=True, timeout=10)
        if proc.returncode == 0:
            common = proc.stdout.strip()
            if common:
                if not os.path.isabs(common):
                    common = os.path.join(root, common)
                common = os.path.abspath(common)
                if os.path.basename(common) == ".git":
                    found = os.path.dirname(common)
    except (OSError, subprocess.SubprocessError):
        pass
    if found is None:
        try:
            proc = subprocess.run(
                ["git", "-C", root, "worktree", "list", "--porcelain"],
                capture_output=True, text=True, timeout=10)
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if line.startswith("worktree "):
                        found = os.path.abspath(line[len("worktree "):])
                        break
        except (OSError, subprocess.SubprocessError):
            pass
    _MAIN_WORKTREE[root] = found
    return found


def discover_home(root=None):
    """The sibling rebar-code checkout for a rebar checkout, or None.

    The shared repository's main worktree comes first, then the checkout's
    own parent: a linked worktree can live anywhere (often under /var/tmp),
    while rebar-code sits next to the main checkout."""
    root = os.path.abspath(root or _rebar_root())
    seen = []
    for base in (_git_main_worktree(root), root):
        if not base or base in seen:
            continue
        seen.append(base)
        sibling = os.path.join(os.path.dirname(base), "rebar-code")
        if os.path.isdir(sibling):
            return sibling
    return None


def rebar_code_home():
    """Where the rebar-code checkout lives, or None when it is not there.

    `REBAR_CODE_HOME` wins; otherwise the sibling of the shared repository's
    main worktree, then the sibling of this checkout."""
    env = os.environ.get("REBAR_CODE_HOME")
    if env:
        return os.path.abspath(env)
    return discover_home()


def timeout():
    try:
        return max(0.1, float(os.environ.get("REBAR_CODE_TIMEOUT",
                                            DEFAULT_TIMEOUT)))
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT


def _bounded_int(raw, default, minimum=1):
    """A positive integer setting from raw text, or its default."""
    try:
        return max(minimum, int(raw))
    except (TypeError, ValueError):
        return default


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


class _StderrCapture:
    """Bounded stderr from the server process, with nothing lost silently.

    Memory is bounded twice: only the last `limit` lines are kept (a ring),
    and one line is capped at `line_max` characters, so a server that writes
    one huge line cannot grow the buffer either. An optional spill file
    keeps the early lines on disk, itself capped at `spill_max` bytes.
    `tail()` quotes what is kept and says how many lines are not shown.
    """

    def __init__(self, limit=None, spill=None, spill_max=None,
                 line_max=STDERR_LINE_MAX):
        self.limit = limit or _bounded_int(
            os.environ.get("REBAR_CODE_STDERR_LINES", DEFAULT_STDERR_LINES),
            DEFAULT_STDERR_LINES)
        self.line_max = line_max
        self.lines = collections.deque(maxlen=self.limit)
        self.seen = 0
        self.spill_path = spill
        self.spill_max = spill_max or _bounded_int(
            os.environ.get("REBAR_CODE_STDERR_LOG_MAX",
                           DEFAULT_STDERR_LOG_MAX),
            DEFAULT_STDERR_LOG_MAX)
        self._spill = None
        self._spill_written = 0
        self._spill_dropped = 0
        self._lock = threading.Lock()
        if spill:
            try:
                self._spill = open(spill, "w", encoding="utf-8",
                                   errors="replace")
            except OSError:
                self.spill_path = None

    def add(self, line):
        line = line.rstrip()
        if len(line) > self.line_max:
            line = (line[:self.line_max]
                    + " ...(line capped at %d chars)" % self.line_max)
        self.seen += 1
        self.lines.append(line)
        with self._lock:
            if self._spill is None:
                return
            data = line + "\n"
            size = len(data.encode("utf-8", "replace"))
            if self._spill_written + size > self.spill_max:
                self._spill_dropped += 1
                return
            try:
                self._spill.write(data)
                self._spill.flush()
                self._spill_written += size
            except (OSError, ValueError):
                self._spill = None

    def tail(self, n=None):
        kept = list(self.lines)
        lost = self.seen - len(kept)
        shown = kept[-n:] if n else kept
        hidden = len(kept) - len(shown)
        out = []
        if lost or hidden:
            out.append("[... %d earlier stderr line(s) not shown ...]"
                       % (lost + hidden))
        out.extend(shown)
        if self.spill_path:
            note = "(stderr spill: %s" % self.spill_path
            if self._spill_dropped:
                note += ", capped at %d bytes" % self.spill_max
            out.append(note + ")")
        return "\n".join(out)

    def close(self):
        with self._lock:
            if self._spill is not None:
                try:
                    self._spill.close()
                except OSError:
                    pass
                self._spill = None


class Client:
    """One MCP connection over stdio, shared by every code-mode call."""

    def __init__(self, cmd=None):
        self._cmd = cmd
        self._proc = None
        self._lock = threading.RLock()
        self._next = 0
        self._lines = queue.Queue()
        self._stderr = None
        self._stderr_thread = None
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
        self._stderr = _StderrCapture(
            spill=(os.path.join(observe.directory(), "code-stderr.log")
                   if observe.directory() and observe.enabled("trace", "code") else None))
        try:
            self._proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, bufsize=1,
                cwd=home if home and os.path.isdir(home) else None,
                env=env)
        except OSError as e:
            self._proc = None
            self._close_locked()
            raise RebarCodeError("cannot start rebar-code (%s): %s"
                                 % (" ".join(cmd), e))
        proc = self._proc
        threading.Thread(target=self._read_stdout, args=(proc,),
                         daemon=True).start()
        self._stderr_thread = threading.Thread(target=self._read_stderr,
                                               args=(proc,), daemon=True)
        self._stderr_thread.start()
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
                if self._stderr is not None:
                    self._stderr.add(line)
        except (ValueError, OSError):
            pass

    def _join_stderr(self, timeout=2.0):
        thread = self._stderr_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout)

    def _stderr_tail(self, n=None):
        if self._stderr is None:
            return ""
        return self._stderr.tail(n)

    def _error(self, message):
        """A client error that keeps the server's stderr context."""
        tail = self._stderr_tail(_bounded_int(
            os.environ.get("REBAR_CODE_STDERR_TAIL", DEFAULT_STDERR_TAIL),
            DEFAULT_STDERR_TAIL))
        return RebarCodeError("%s%s" % (message,
                                        (": " + tail) if tail else ""))

    def _close_locked(self, kill=False):
        proc, self._proc = self._proc, None
        if proc is not None:
            if kill:
                try:
                    proc.kill()
                except Exception:
                    _fell_back()
                    pass
            try:
                proc.stdin.close()
            except Exception:
                _fell_back()
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                _fell_back()
                try:
                    proc.kill()
                except Exception:
                    _fell_back()
                    pass
            self._join_stderr()
        if self._stderr is not None:
            self._stderr.close()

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
                raise self._error(
                    "rebar-code did not answer %s within %.1fs"
                    % (method, timeout()))
            try:
                line = self._lines.get(timeout=left)
            except queue.Empty:
                self._close_locked(kill=True)
                raise self._error(
                    "rebar-code did not answer %s within %.1fs"
                    % (method, timeout()))
            if line is None:
                self._join_stderr()
                rc = None
                if self._proc is not None:
                    try:
                        rc = self._proc.wait(timeout=2)
                    except Exception:
                        _fell_back()
                        rc = self._proc.poll()
                err = self._error(
                    "the rebar-code server exited (method %r, code %s)"
                    % (method, rc))
                self._close_locked()
                raise err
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
        if key == "security" and "mode" in props:
            # the server's mode is a string enum, not the boolean rebar holds:
            # forwarding True would fail the enum and quietly review as lint
            out["mode"] = "security" if value else "lint"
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
    # The generated artifacts themselves. The server sends them (its output
    # schema promises them), and dropping them made the external executor's
    # answer unusable next to the local one's: a caller could see how many
    # files were stamped but never what they contained, so it could neither
    # use nor verify the result.
    "output", "output_b64", "verify", "code",
)


def shape_answer(kind, res, path=None):
    """External tool result -> the dict the code-mode renderer reads."""
    if isinstance(res, dict):
        status = res.get("status")
        if isinstance(status, str) and status.lower() not in ("done", "ok"):
            # The server answered "I could not do this" (no such target, not
            # a review command, ...). Calling that done would hand the turn a
            # success it cannot stand behind, so it is the honest abstain,
            # carrying the server's own words for why.
            why = (res.get("detail") or res.get("reason")
                   or _answer_text(res) or status)
            return {"status": "abstain", "reason": "no_tool", "tool": kind,
                    "detail": str(why)}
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


def resolve_target(path, root):
    """What the server is actually asked to read.

    An absolute target is preserved exactly as the turn wrote it: it already
    names one place, and rewriting it would be a silent second guess. A
    relative target means "in the loaded archive", so it resolves under
    `root` (the archive's source) instead of under the server's own
    repository - the mismatch that made every relative review miss.

    Returns (resolved, escaped). `escaped` is True when a relative target
    climbs out of the root with "..", which the caller refuses rather than
    forwarding: the archive is the boundary, and a path the turn composed
    must not point the server outside it.
    """
    if not path or not root or os.path.isabs(str(path)):
        return path, False
    base = os.path.abspath(str(root))
    resolved = os.path.abspath(os.path.join(base, str(path)))
    if os.path.commonpath([base, resolved]) != base:
        return None, True
    return resolved, False


def answer(kind, text="", files=None, path=None, code=None, language=None,
           security=False, template_root=None, root=None):
    """Call the external tool for this kind and shape its answer.

    `root` is the tree a relative target is relative to (the loaded
    archive's source). Raises RebarCodeError when the server is not
    configured, times out, refuses or crashes - the caller decides what
    that means for the turn.
    """
    written = path
    path, escaped = resolve_target(path, root)
    if escaped:
        return {"status": "abstain", "reason": "no_tool", "tool": kind,
                "detail": "target %r is outside the loaded archive %s"
                          % (written, os.path.abspath(str(root)))}
    name = TOOL_FOR_KIND[kind]
    c = client()
    desired = {"text": text or None, "files": files or None,
               "path": path, "code": code, "language": language,
               "security": True if security else None,
               "template_root": template_root or None}
    args = build_arguments(c.tool_schema(name), desired)
    return shape_answer(kind, c.call(name, args), path=path)


def code_mode(kind, text, files=None, path=None, code=None, language=None,
              security=False, local=None, template_root=None,
              local_only=False, root=None):
    """One code-mode request: external rebar-code when configured, else the
    explicit local compatibility copy (unless REBAR_CODE_LOCAL=0).

    `template_root` is the tree the external scaffold's template names
    resolve under (the loaded archive's source, not the server's own
    repository). `root` is the tree a relative review/outline/explain target
    is relative to. `local_only` is for a turn shape the external server does
    not implement: it keeps the local copy's answer instead of sending a
    request the server would answer as a different operation.

    Returns an answer dict, or None when there is nothing to answer with and
    the caller should fall through to the rest of the pipeline.
    """
    if not local_only and server_available():
        try:
            return answer(kind, text=text, files=files, path=path, code=code,
                          language=language, security=security,
                          template_root=template_root, root=root)
        except RebarCodeError as e:
            return {"status": "abstain", "reason": "no_tool", "tool": kind,
                    "detail": "rebar-code server: %s" % e}
    if local is None:
        return None
    if not local_fallback_allowed():
        if local_only:
            detail = ("the external rebar-code server does not implement "
                      "this turn shape, and REBAR_CODE_LOCAL=0 refuses the "
                      "local compatibility copy")
        else:
            detail = ("no external rebar-code server is configured or "
                      "available, and REBAR_CODE_LOCAL=0 refuses the local "
                      "compatibility copy")
        return {"status": "abstain", "reason": "no_tool", "tool": kind,
                "detail": detail}
    out = local()
    if not isinstance(out, (dict, str)):
        return None
    if isinstance(out, dict):
        out.setdefault("answer_source", "local")
    return out
