"""Where a file request may point, and the confined engine that runs it."""
from core_py.voice_lines import say
from core_py.loud import fell_back as _fell_back

import hashlib
import os
import re
import tempfile

from core_py.safe_bash import dsl as _dsl
from core_py.safe_bash.engine import Blocked, Engine, Policy
from core_py.safe_bash.policy import MAX_TREE as _MAX_TREE
from core_py.safe_bash.render import _abstain


def _real(path):
    return os.path.realpath(os.path.abspath(os.path.expanduser(str(path))))


def _under(path, base):
    try:
        return os.path.commonpath([path, base]) == base
    except (ValueError, TypeError):
        return False


def _under_any(path, bases):
    return any(_under(path, base) for base in bases)


def _allowed_bases(ctl):
    """Where a workspace request may point: the product's own roots.

    The checkout, the person's home, the temporal directory and the tool's
    data/docs roots.  Anything else (``/etc``, another user's tree) is
    outside the workspace and refused before the engine sees it.
    """
    cands = [os.getcwd(), os.path.expanduser("~"), tempfile.gettempdir(),
             "/tmp", "/var/tmp"]
    data = getattr(ctl, "data", None)
    if data:
        cands.append(str(data))
    docs = getattr(ctl, "_docs_tree", None)
    if callable(docs):
        try:
            cands.append(str(docs()))
        except Exception:
            _fell_back()
            pass
    out = []
    for cand in cands:
        if not cand or not os.path.isdir(cand):
            continue
        real = _real(cand)
        if real not in out:
            out.append(real)
    return out


def _payload(ctl, text):
    fn = getattr(ctl, "turn_payload", None)
    if callable(fn):
        try:
            got = fn()
            if got is not None:
                return got
        except Exception:
            _fell_back()
            pass
    try:
        from core_py import payload as payload_mod
        return payload_mod.detach(text)
    except Exception:
        _fell_back()
        return None


def _named_paths(payload, text):
    """Absolute paths this turn named, from the payload slots first."""
    found = []
    if payload is not None:
        for span in getattr(payload, "paths", ()) or ():
            value = getattr(span, "text", None)
            if value:
                found.append(value)
    for match in re.finditer(r"(?<![\w:])~(?:/[^\s'\"<>|;]+)", text or ""):
        found.append(match.group(0))
    out = []
    for value in found:
        if value not in out:
            out.append(value)
    return out


def _resolve_root(paths, ctl):
    """(root, offending path or None): the narrowest common workspace.

    A named directory is its own root; a named file is confined to its
    parent; several paths share their deepest common directory.  A path
    outside every allowed base is refused, and so are paths whose only
    common ancestor would be outside one (which would silently widen the
    root to ``/``).
    """
    bases = _allowed_bases(ctl)
    if not paths:
        root = os.getcwd()
        if not os.path.isdir(root):
            root = bases[0] if bases else tempfile.gettempdir()
        return _real(root), None
    real = []
    for raw in paths:
        path = _real(raw)
        if not _under_any(path, bases):
            return None, raw
        real.append(path)
    cands = []
    for path in real:
        if os.path.isdir(path):
            cands.append(path)
            continue
        parent = os.path.dirname(path)
        while parent and not os.path.isdir(parent):
            nxt = os.path.dirname(parent)
            if nxt == parent:
                break
            parent = nxt
        cands.append(parent or os.getcwd())
    try:
        common = os.path.commonpath(cands)
    except ValueError:
        return None, paths[0]
    if not _under_any(common, bases):
        return None, paths[0]
    while common and not os.path.isdir(common):
        nxt = os.path.dirname(common)
        if nxt == common:
            break
        common = nxt
    if not common or not os.path.isdir(common):
        return None, paths[0]
    return _real(common), None


def _rewrite_paths(text, paths, root):
    """Replace each named absolute path with its path relative to root."""
    out = text or ""
    for raw in sorted(set(paths), key=len, reverse=True):
        path = _real(raw)
        rel = os.path.relpath(path, root)
        if rel.startswith(".."):
            continue
        out = out.replace(raw, rel)
    return out


# ---------------------------------------------------------------------------
# Engines and workspace walks
# ---------------------------------------------------------------------------

def _journal_dir(ctl, root):
    data = getattr(ctl, "data", None) or tempfile.gettempdir()
    digest = hashlib.sha256(_real(root).encode("utf-8")).hexdigest()[:16]
    folder = os.path.join(str(data), "safe_bash_journal", digest)
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError:
        folder = os.path.join(tempfile.gettempdir(), "safe_bash_journal",
                              digest)
        os.makedirs(folder, exist_ok=True)
    return folder


def _engine(ctl, root):
    policy = Policy(root, journal_dir=_journal_dir(ctl, root),
                    require_confirm=True)
    return Engine(policy)


def _q(text):
    return _dsl.quote(str(text))


def _kind(engine, rel):
    if rel in ("", "."):
        return "dir"
    res = engine.run("stat " + rel)
    if res.get("ok"):
        return (res.get("effects") or [{}])[0].get("kind")
    return None


def _walk(engine, rel):
    """[(path, kind, size)] under rel, every step through the engine."""
    start = rel or "."
    out, queue, seen = [], [start], set()
    while queue and len(out) < _MAX_TREE:
        folder = queue.pop(0)
        if folder in seen:
            continue
        seen.add(folder)
        try:
            res = engine.run("list " + _q(folder))
        except Blocked:
            continue
        if not res.get("ok"):
            continue
        for row in (res.get("effects") or [{}])[0].get("rows") or []:
            name = row.get("name")
            if not name:
                continue
            path = name if folder == "." else folder + "/" + name
            if row.get("kind") == "dir":
                out.append((path, "dir", 0))
                queue.append(path)
            elif row.get("kind") == "file":
                out.append((path, "file", int(row.get("size") or 0)))
    return out


def _tree_hash(root, journal=None, limit=5000):
    """A cheap workspace version: path + size + mtime, or None when huge."""
    h = hashlib.sha256()
    count = 0
    journal = _real(journal) if journal else None
    for base, dirs, files in os.walk(root, followlinks=False):
        dirs.sort()
        for name in sorted(files):
            path = os.path.abspath(os.path.join(base, name))
            if journal and (path == journal
                            or path.startswith(journal + os.sep)):
                continue
            try:
                st = os.stat(path)
            except OSError:
                continue
            h.update(os.path.relpath(path, root).encode("utf-8", "replace"))
            h.update(b"%d:%d" % (st.st_size, st.st_mtime_ns))
            count += 1
            if count > limit:
                return None
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Phrase normalisation
# ---------------------------------------------------------------------------

def _rel_target(root, target):
    """A root-relative target, or None when it escapes the root."""
    target = (target or ".").strip().strip("'\"")
    if target in ("", ".", "./"):
        return "."
    path = _real(target if os.path.isabs(target)
                 else os.path.join(root, target))
    if not _under(path, root):
        return None
    rel = os.path.relpath(path, root)
    return "." if rel == "." else rel


def _outside():
    return _abstain("outside_workspace", say(None, "shell.outside"),
                    say(None, "shell.name_inside"))
