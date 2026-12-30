"""crate: filesystem, lock and git primitives.

Small IO helpers, the run lock, and the crate root layout.  No task policy
lives here; :mod:`crate_contract` owns the contract.
"""

from core_py.loud import fell_back as _fell_back
import hashlib
import json
import os
import subprocess
import tempfile
import time

from crate_contract import CrateError, _SLUG

# --------------------------------------------------------------------------
# small IO and path helpers
# --------------------------------------------------------------------------
def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def digest(obj):
    """SHA-256 of the canonical form; a string is hashed as its own text."""
    if not isinstance(obj, str):
        obj = _canonical(obj)
    return hashlib.sha256(obj.encode("utf-8")).hexdigest()


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _slug(text, limit=32):
    out = _SLUG.sub("-", str(text or "").strip().lower()).strip("-")
    return (out or "crate")[:limit].strip("-") or "crate"


def _host_id():
    """A stable, non-identifying host label for provenance."""
    try:
        import socket
        raw = "%s\0%s" % (socket.gethostname(), os.environ.get("USER", ""))
    except Exception:                    # pragma: no cover - odd hosts
        _fell_back()
        raw = "host"
    return "host:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _write_json(path, obj):
    """Atomically replace a JSON document; a reader never sees half a row."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".crate-", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(obj, handle, indent=1, sort_keys=True)
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def _read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _append_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False)
                         + "\n")


def _tail(text, limit):
    text = text or ""
    return text if len(text) <= limit else "...[%d bytes omitted]\n%s" % (
        len(text) - limit, text[-limit:])


def _within(path, parent):
    """True when path is parent or lives under it, with symlinks resolved."""
    path = os.path.realpath(os.path.abspath(path))
    parent = os.path.realpath(os.path.abspath(parent))
    try:
        return os.path.commonpath([path, parent]) == parent
    except ValueError:                    # different drives on Windows
        return False


def _checkout_containing(path):
    """The nearest ancestor holding a .git entry, or None.

    The same rule training/loop_schema.py uses: a worktree's .git is a file,
    a normal checkout's is a directory, and both mean "this is checkout
    state". Kept local because the tool layer must not import the training
    loop.
    """
    cur = os.path.abspath(path)
    while True:
        if os.path.exists(os.path.join(cur, ".git")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent


def crate_root(env=None):
    """The crate tree: explicit override, then the data root, then user data."""
    env = os.environ if env is None else env
    explicit = (env.get("REBAR_CRATE_ROOT") or "").strip()
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    data = (env.get("REBAR_DATA_ROOT") or "").strip()
    if data:
        return os.path.join(os.path.abspath(os.path.expanduser(data)), "crates")
    return os.path.expanduser("~/.local/share/rebar/crates")


def ensure_root(root):
    """Create the layout and refuse a root inside any checkout."""
    root = os.path.abspath(os.path.expanduser(root))
    owner = _checkout_containing(root)
    if owner is not None:
        raise CrateError(
            "crate root %s is inside checkout %s; crates write outside the "
            "checkout" % (root, owner))
    os.makedirs(os.path.join(root, "runs"), exist_ok=True)
    return root


class _Lock:
    """Exclusive, non-blocking lock on one run; the kernel drops it on death."""

    def __init__(self, path):
        self.path = path
        self.fh = None

    def acquire(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        fh = open(self.path, "a+")
        try:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:              # pragma: no cover - non-POSIX
            self.fh = fh
            return True
        except OSError:
            fh.close()
            return False
        self.fh = fh
        return True

    def release(self):
        if self.fh is None:
            return
        try:
            import fcntl
            fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        except (ImportError, OSError):    # pragma: no cover - non-POSIX
            pass
        finally:
            self.fh.close()
            self.fh = None


# --------------------------------------------------------------------------
# git
# --------------------------------------------------------------------------
def _git(repo, *args, timeout=60):
    """Run one git command; (returncode, stdout, stderr), never raises."""
    cmd = ["git", "-C", repo] + [str(a) for a in args]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True,
                              errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", "%s: %s" % (type(exc).__name__, exc)
    return done.returncode, done.stdout, done.stderr


def _resolve_commit(repo, ref):
    rc, out, err = _git(repo, "rev-parse", "--verify", "%s^{commit}" % ref)
    if rc != 0:
        raise CrateError("cannot resolve %r in %s: %s"
                         % (ref, repo, (err or out).strip()))
    return out.strip()


def _head(repo):
    return _resolve_commit(repo, "HEAD")

