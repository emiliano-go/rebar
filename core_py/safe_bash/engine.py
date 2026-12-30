"""Restricted file-command engine for the agent's file commands.

The model never gets a shell. It emits one line per command from a small,
explicit DSL; this module parses that line, confines every path to a workspace
root, enforces size/row/operation limits, and applies writes through a journal
that supports dry-run and undo. There is no shell, no expansion and no
redirection anywhere in the execution path: a command is data that this file
interprets, not text handed to ``bash``.

DSL (one command per line)::

    read PATH [lines A-B]
    head N PATH
    tail N PATH
    list [PATH]
    stat PATH
    search PATH for PATTERN
    count PATH [for PATTERN]
    diff PATH to PATH
    write PATH with CONTENT
    append CONTENT to PATH
    edit PATH replace OLD with NEW
    replace PATH all OLD with NEW
    insert PATH after N with CONTENT
    insert PATH before N with CONTENT
    delete PATH lines A-B
    copy SRC to DST
    move SRC to DST
    remove PATH
    rmdir PATH
    mkdir PATH
    mkdirs PATH
    undo [N]

Arguments are the rest of the line, so they may contain spaces. A matching
outer pair of single or double quotes is stripped. Single-quoted text is
literal; ``$`` and backticks are rejected everywhere else because no expansion
is ever performed and accepting their syntax would only invite confusion.
Keyword separators (`` with ``, `` to ``, `` lines ``, ...) are matched outside
quotes only, so a quoted argument may itself contain the separator word.

Every mutating verb is journaled before it changes the workspace and can be
undone. ``remove``, ``rmdir``, and ``copy``/``move`` over an existing
destination additionally require ``confirm=True`` (or a dry run) so a caller
can show the preview first.

Security model: the root is opened once and every path component is walked
with ``O_NOFOLLOW|O_DIRECTORY`` dirfds; the final component is opened with
``O_NOFOLLOW``. A symlink anywhere on the path therefore fails instead of
being followed, and ``..`` is rejected before any filesystem call. Writes are
temp-file + ``os.replace`` in the confined parent directory.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import stat as statmod
import time

from . import keyedit

__all__ = ["Engine", "Policy", "Blocked", "ALLOWED_VERBS", "DSL_TEMPLATES"]

ALLOWED_VERBS = ("read", "head", "tail", "list", "stat", "search", "count",
                 "diff", "write", "append", "edit", "replace", "insert",
                 "delete", "copy", "move", "remove", "rmdir", "mkdir",
                 "mkdirs", "undo")

# The surface forms the grammar-masked decoder is constrained to. They are
# also what the deterministic template compiler emits.
DSL_TEMPLATES = (
    "read {path}",
    "read {path} lines {start}-{end}",
    "head {n} {path}",
    "tail {n} {path}",
    "list {path}",
    "stat {path}",
    "search {path} for {pattern}",
    "count {path}",
    "count {path} for {pattern}",
    "diff {path} to {other}",
    "write {path} with {content}",
    "append {content} to {path}",
    "edit {path} replace {old} with {new}",
    "replace {path} all {old} with {new}",
    "insert {path} after {line} with {content}",
    "insert {path} before {line} with {content}",
    "delete {path} lines {start}-{end}",
    "copy {src} to {dst}",
    "move {src} to {dst}",
    "remove {path}",
    "rmdir {path}",
    "mkdir {path}",
    "mkdirs {path}",
)

_QUOTES = ("'", '"')
# Characters that mean something to a shell. None of them mean anything to
# this engine, so accepting them would only make the emitted text ambiguous
# if it ever escaped to a shell. Single-quoted spans are literal: a quoted
# semicolon is a filename character, not a separator.
_FORBIDDEN_OUTSIDE = set(";|&<>$`*?[]{}()!#~\\")
_FORBIDDEN_ANYWHERE = {"\x00"}

# Verbs whose effect removes or replaces existing data and therefore want an
# explicit confirmation (or a dry run) first.
_DESTRUCTIVE = frozenset(("remove", "rmdir", "move", "copy"))



def _all_at(data, needle):
    """Byte offsets of every occurrence of needle, overlapping ones included."""
    found, at = [], data.find(needle)
    while at >= 0:
        found.append(at)
        at = data.find(needle, at + 1)
    return found


class Blocked(Exception):
    """A command the policy refuses. ``reason`` is a stable machine token."""

    def __init__(self, reason, detail="", path=None):
        super().__init__("%s: %s" % (reason, detail) if detail else reason)
        self.reason = reason
        self.detail = detail
        self.path = path

    def as_dict(self):
        return {"status": "blocked", "reason": self.reason,
                "detail": self.detail, "path": self.path}


class Policy:
    """Limits and the root every path is confined to."""

    def __init__(self, root, allow=ALLOWED_VERBS, journal_dir=None,
                 max_input=4096, max_path=256, max_read_bytes=65536,
                 max_rows=200, max_write_bytes=32768, max_ops=32,
                 max_plan_bytes=8388608, require_confirm=True,
                 deny=(".git", ".engine-journal")):
        self.root = os.path.realpath(os.fspath(root))
        if not os.path.isdir(self.root):
            raise ValueError("root is not a directory: %s" % self.root)
        self.allow = frozenset(allow)
        self.journal_dir = (os.path.realpath(os.fspath(journal_dir))
                            if journal_dir else self.root + ".journal")
        self.max_input = int(max_input)
        self.max_path = int(max_path)
        self.max_read_bytes = int(max_read_bytes)
        self.max_rows = int(max_rows)
        self.max_write_bytes = int(max_write_bytes)
        self.max_ops = int(max_ops)
        self.max_plan_bytes = int(max_plan_bytes)
        self.require_confirm = bool(require_confirm)
        self.deny = tuple(deny)
        # Never let a journal that lives inside the workspace be addressable
        # by the DSL, even when the caller picked its name.
        if os.path.commonpath((self.root, self.journal_dir)) == self.root:
            rel = os.path.relpath(self.journal_dir, self.root)
            first = rel.split(os.sep)[0]
            if first not in (".", "") and first not in self.deny:
                self.deny = self.deny + (first,)


class _Cmd:
    __slots__ = ("verb", "args", "raw", "lineno")

    def __init__(self, verb, args, raw, lineno):
        self.verb = verb
        self.args = args
        self.raw = raw
        self.lineno = lineno

    def __repr__(self):
        return "_Cmd(%r, %r)" % (self.verb, self.args)


# ---------------------------------------------------------------- text helpers

def _scan_line(line):
    """Validate quoting and reject shell metacharacters outside quotes.

    Returns the line unchanged. Raises Blocked with a reason that names the
    offending byte. No unescaping is performed; quotes are grouping only.
    """
    quote = None
    for i, ch in enumerate(line):
        if ch in _FORBIDDEN_ANYWHERE:
            raise Blocked("nul_byte", "NUL at column %d" % i)
        if quote:
            if ch == quote:
                quote = None
            elif quote == '"' and ch in "$`":
                # Bash would expand these inside double quotes. This engine
                # never expands, so the syntax is refused rather than
                # silently reinterpreted.
                raise Blocked("expansion", "%r inside double quotes" % ch)
            continue
        if ch in _QUOTES:
            quote = ch
            continue
        if ch in _FORBIDDEN_OUTSIDE:
            reason = "expansion" if ch in "$`" else "shell_metachar"
            raise Blocked(reason, "unquoted %r at column %d" % (ch, i))
    if quote:
        raise Blocked("unterminated_quote", "line ends inside %s" % quote)
    return line


def _unquote(arg):
    """Strip one matching outer quote pair. Inner quotes stay literal."""
    if len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in _QUOTES:
        return arg[1:-1]
    return arg


def _split_outside(text, sep, last=False):
    """Split on ``sep`` outside quotes. Returns (left, right) or None."""
    quote = None
    found = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote:
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in _QUOTES:
            quote = ch
            i += 1
            continue
        if text.startswith(sep, i):
            if last:
                found = i
                i += 1
            else:
                return text[:i], text[i + len(sep):]
        else:
            i += 1
    if last and found is not None:
        return text[:found], text[found + len(sep):]
    return None


def _parse_int(token, what, lo=1, hi=None):
    token = token.strip()
    if not token.isdigit():
        raise Blocked("syntax", "%s must be an integer: %r" % (what, token))
    value = int(token)
    if value < lo:
        raise Blocked("syntax", "%s must be >= %d" % (what, lo))
    if hi is not None and value > hi:
        raise Blocked("limit", "%s %d > %d" % (what, value, hi))
    return value


def _parse_range(token, what):
    if "-" not in token:
        raise Blocked("syntax", "%s must be A-B" % what)
    left, right = token.split("-", 1)
    start = _parse_int(left, what + " start", lo=1)
    end = _parse_int(right, what + " end", lo=1)
    if end < start:
        raise Blocked("syntax", "%s end < start" % what)
    return start, end


class Engine:
    """Parse and execute the restricted DSL under one Policy."""

    def __init__(self, policy):
        if isinstance(policy, (str, os.PathLike)):
            policy = Policy(policy)
        self.p = policy
        self.root_fd = os.open(self.p.root,
                               os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        os.makedirs(self.p.journal_dir, exist_ok=True)
        os.chmod(self.p.journal_dir, 0o700)
        self._journal = os.path.join(self.p.journal_dir, "journal.jsonl")
        self._blob_dir = os.path.join(self.p.journal_dir, "blobs")
        os.makedirs(self._blob_dir, exist_ok=True)
        self._counter = 0
        self._confirm = False
        self._entries = self._load_journal()

    # -- lifecycle ----------------------------------------------------

    def close(self):
        if getattr(self, "root_fd", None) is not None:
            os.close(self.root_fd)
            self.root_fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- journal ------------------------------------------------------

    def _load_journal(self):
        entries = []
        if os.path.exists(self._journal):
            with open(self._journal, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        entries.append(json.loads(line))
        return entries

    def _blob_name(self, suffix=""):
        return "blob-%06d%s" % (len(self._entries), suffix)

    def _write_blob(self, data, suffix=""):
        name = self._blob_name(suffix)
        blob_path = os.path.join(self._blob_dir, name)
        with open(blob_path, "wb") as fh:
            fh.write(data)
        os.chmod(blob_path, 0o600)
        return name

    def _record(self, entry, blob=None, blobs=None):
        if blob is not None:
            entry["blob"] = self._write_blob(blob)
        if blobs:
            entry["blobs"] = {key: self._write_blob(data, "-" + key)
                              for key, data in blobs.items()}
        entry["t"] = time.time()
        with open(self._journal, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
        os.chmod(self._journal, 0o600)
        self._entries.append(entry)

    def _drop_last_entry(self):
        self._entries.pop()
        self._rewrite_journal()

    def _rewrite_journal(self):
        tmp = self._journal + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for entry in self._entries:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, self._journal)

    def _read_blob(self, name):
        with open(os.path.join(self._blob_dir, name), "rb") as fh:
            return fh.read()

    # -- path confinement --------------------------------------------

    def _parts(self, rel):
        rel = _unquote(rel).strip()
        if not rel:
            raise Blocked("empty_path")
        if "\x00" in rel:
            raise Blocked("nul_byte")
        if rel.startswith("/") or rel.startswith("~"):
            raise Blocked("absolute_path", rel, rel)
        if len(rel.encode("utf-8")) > self.p.max_path:
            raise Blocked("path_too_long", rel, rel)
        if len(rel) >= 2 and rel[1] == ":" and rel[0].isalpha():
            raise Blocked("absolute_path", "drive-letter path", rel)
        if "\\" in rel:
            raise Blocked("backslash", rel, rel)
        out = []
        for part in rel.split("/"):
            if part in ("", "."):
                continue
            if part == "..":
                raise Blocked("traversal", rel, rel)
            if len(part.encode("utf-8")) > 255:
                raise Blocked("path_too_long", "component", rel)
            out.append(part)
        if not out:
            out = ["."]
        for part in out:
            if part in self.p.deny:
                raise Blocked("reserved_path", part, rel)
        return out

    def _same_path(self, a, b):
        return self._parts(a) == self._parts(b)

    def _dir_fd(self, rel):
        """Open the directory named by rel (all components, no symlinks)."""
        parts = self._parts(rel)
        fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY, dir_fd=self.root_fd)
        try:
            for part in parts:
                if part == ".":
                    continue
                nfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY |
                              os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = nfd
            return fd
        except OSError as e:
            os.close(fd)
            raise Blocked("not_a_directory" if e.errno == 20 else "not_found",
                          "%s: %s" % (rel, e.strerror), rel)

    def _parent_fd(self, rel):
        """(parent dirfd, final name) after a no-symlink walk."""
        parts = self._parts(rel)
        if parts == ["."]:
            raise Blocked("empty_path", "no file name", rel)
        name = parts[-1]
        fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY, dir_fd=self.root_fd)
        try:
            for part in parts[:-1]:
                nfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY |
                              os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = nfd
            return fd, name
        except OSError as e:
            os.close(fd)
            raise Blocked("not_a_directory" if e.errno == 20 else "not_found",
                          "%s: %s" % (rel, e.strerror), rel)

    def _open_file(self, rel, flags):
        parent, name = self._parent_fd(rel)
        try:
            try:
                fd = os.open(name, flags | os.O_NOFOLLOW, dir_fd=parent)
            except OSError as e:
                if e.errno == 40:      # ELOOP: final component is a symlink
                    raise Blocked("symlink", rel, rel)
                if e.errno == 2:
                    raise Blocked("not_found", rel, rel)
                if e.errno == 21:
                    raise Blocked("not_a_file", rel, rel)
                raise Blocked("io_error", "%s: %s" % (rel, e.strerror), rel)
        finally:
            os.close(parent)
        st = os.fstat(fd)
        if not statmod.S_ISREG(st.st_mode):
            os.close(fd)
            raise Blocked("not_a_file", rel, rel)
        return fd, st

    def _read_bytes(self, rel, limit=None):
        fd, st = self._open_file(rel, os.O_RDONLY)
        limit = self.p.max_read_bytes if limit is None else limit
        try:
            data = b""
            while len(data) <= limit:
                chunk = os.read(fd, min(65536, limit + 1 - len(data)))
                if not chunk:
                    break
                data += chunk
            return data, st
        finally:
            os.close(fd)

    def _read_full(self, rel, limit):
        """Read a file that will be rewritten; refuse to truncate it."""
        data, st = self._read_bytes(rel, limit=limit)
        if len(data) > limit:
            raise Blocked("file_too_large", "%s > %d" % (rel, limit), rel)
        return data, st

    def _read_text(self, rel, limit=None):
        limit = self.p.max_write_bytes if limit is None else limit
        data, _ = self._read_full(rel, limit)
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as e:
            raise Blocked("not_text", "%s: %s" % (rel, e.reason), rel)

    def _atomic_write(self, rel, data):
        parent, name = self._parent_fd(rel)
        tmp = ".engine-tmp-%d-%d" % (os.getpid(), self._counter)
        self._counter += 1
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644,
                         dir_fd=parent)
            try:
                os.write(fd, data)
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp, name, src_dir_fd=parent, dst_dir_fd=parent)
        except OSError as e:
            try:
                os.unlink(tmp, dir_fd=parent)
            except OSError:
                pass
            raise Blocked("io_error", "%s: %s" % (rel, e.strerror), rel)
        finally:
            os.close(parent)

    def _unlink(self, rel, missing_ok=False):
        parent, name = self._parent_fd(rel)
        try:
            os.unlink(name, dir_fd=parent)
        except FileNotFoundError:
            if not missing_ok:
                raise Blocked("not_found", rel, rel)
        except OSError as e:
            raise Blocked("io_error", "%s: %s" % (rel, e.strerror), rel)
        finally:
            os.close(parent)

    def _backup(self, rel):
        """(existed, old_bytes) without following a final symlink."""
        try:
            data, _ = self._read_bytes(rel,
                                      limit=self.p.max_write_bytes * 8)
            if len(data) > self.p.max_write_bytes * 8:
                raise Blocked("file_too_large", rel, rel)
            return True, data
        except Blocked as e:
            if e.reason == "not_found":
                return False, b""
            raise

    def _require_confirm(self, what, dry_run):
        if (self.p.require_confirm and not dry_run and not self._confirm):
            raise Blocked("confirmation_required", what)

    # -- parsing ------------------------------------------------------

    def parse(self, text):
        if not isinstance(text, str):
            raise Blocked("type", "command must be text")
        if len(text.encode("utf-8")) > self.p.max_input:
            raise Blocked("input_too_long",
                          "%d > %d bytes" % (len(text.encode("utf-8")),
                                             self.p.max_input))
        cmds = []
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            _scan_line(line)
            cmds.append(self._parse_line(line, lineno))
        if not cmds:
            raise Blocked("empty")
        if len(cmds) > self.p.max_ops:
            raise Blocked("too_many_ops", "%d > %d" % (len(cmds),
                                                      self.p.max_ops))
        return cmds

    def _parse_line(self, line, lineno):
        stripped = line.strip()
        verb, _, rest = stripped.partition(" ")
        verb = verb.lower()
        rest = rest.strip()
        if verb not in self.p.allow:
            raise Blocked("verb_not_allowed", verb)
        args = {}
        if verb == "undo":
            if rest:
                if not rest.isdigit():
                    raise Blocked("syntax", "undo takes a count")
                args["n"] = int(rest)
            else:
                args["n"] = 1
        elif verb == "list":
            args["path"] = rest or "."
        elif verb in ("read",):
            pair = _split_outside(rest, " lines ")
            if pair is None:
                if not rest:
                    raise Blocked("syntax", "read needs a path")
                args["path"] = rest
            else:
                args["path"] = pair[0]
                args["start"], args["end"] = _parse_range(pair[1], "lines")
                if args["end"] - args["start"] + 1 > self.p.max_rows:
                    raise Blocked("limit", "range wider than max_rows")
        elif verb in ("head", "tail"):
            pair = _split_outside(rest, " ")
            if pair is None:
                raise Blocked("syntax", "%s N PATH" % verb)
            args["n"] = _parse_int(pair[0], verb + " count", lo=1,
                                   hi=self.p.max_rows)
            if not pair[1].strip():
                raise Blocked("syntax", "%s needs a path" % verb)
            args["path"] = pair[1]
        elif verb == "count":
            pair = _split_outside(rest, " for ")
            if pair is None:
                if not rest:
                    raise Blocked("syntax", "count needs a path")
                args["path"] = rest
            else:
                args["path"], args["pattern"] = pair
        elif verb == "search":
            pair = _split_outside(rest, " for ")
            if pair is None:
                raise Blocked("syntax", "search PATH for PATTERN")
            args["path"], args["pattern"] = pair
        elif verb == "diff":
            pair = _split_outside(rest, " to ")
            if pair is None:
                raise Blocked("syntax", "diff PATH to PATH")
            args["path"], args["other"] = pair
        elif verb in ("stat", "mkdir", "mkdirs", "remove", "rmdir"):
            if not rest:
                raise Blocked("syntax", "%s needs a path" % verb)
            args["path"] = rest
        elif verb == "write":
            pair = _split_outside(rest, " with ")
            if pair is None:
                raise Blocked("syntax", "write PATH with CONTENT")
            args["path"], args["content"] = pair
        elif verb == "append":
            pair = _split_outside(rest, " to ", last=True)
            if pair is None:
                raise Blocked("syntax", "append CONTENT to PATH")
            args["content"], args["path"] = pair
        elif verb == "edit":
            pair = _split_outside(rest, " replace ")
            if pair is None:
                raise Blocked("syntax", "edit PATH replace OLD with NEW")
            args["path"], tail = pair
            pair2 = _split_outside(tail, " with ")
            if pair2 is None:
                raise Blocked("syntax", "edit PATH replace OLD with NEW")
            args["old"], args["new"] = pair2
        elif verb == "replace":
            pair = _split_outside(rest, " all ")
            if pair is None:
                raise Blocked("syntax", "replace PATH all OLD with NEW")
            args["path"], tail = pair
            pair2 = _split_outside(tail, " with ")
            if pair2 is None:
                raise Blocked("syntax", "replace PATH all OLD with NEW")
            args["old"], args["new"] = pair2
        elif verb == "insert":
            pair = _split_outside(rest, " after ")
            side = "after"
            if pair is None:
                pair = _split_outside(rest, " before ")
                side = "before"
            if pair is None:
                raise Blocked("syntax",
                              "insert PATH after N with CONTENT")
            args["path"], tail = pair
            pair2 = _split_outside(tail, " with ")
            if pair2 is None:
                raise Blocked("syntax",
                              "insert PATH %s N with CONTENT" % side)
            args["line"] = _parse_int(pair2[0], "line", lo=1)
            args["side"] = side
            args["content"] = pair2[1]
        elif verb == "delete":
            pair = _split_outside(rest, " lines ")
            if pair is None:
                raise Blocked("syntax", "delete PATH lines A-B")
            args["path"] = pair[0]
            args["start"], args["end"] = _parse_range(pair[1], "lines")
            if args["end"] - args["start"] + 1 > self.p.max_rows:
                raise Blocked("limit", "range wider than max_rows")
        elif verb in ("copy", "move"):
            pair = _split_outside(rest, " to ")
            if pair is None:
                raise Blocked("syntax", "%s SRC to DST" % verb)
            args["src"], args["dst"] = pair
        return _Cmd(verb, args, line, lineno)

    # -- execution ----------------------------------------------------

    def run(self, text, dry_run=False, confirm=False):
        """Parse and execute. A later block rolls back this run's effects."""
        started = len(self._entries)
        previous_confirm = self._confirm
        self._confirm = bool(confirm)
        effects = []
        try:
            try:
                cmds = self.parse(text)
            except Blocked as e:
                return dict(e.as_dict(), ok=False, dry_run=dry_run,
                            effects=[], index=None, journaled=0)
            i = None
            try:
                for i, cmd in enumerate(cmds):
                    if cmd.verb == "undo":
                        eff = self._undo(cmd.args["n"], dry_run=dry_run)
                    else:
                        eff = self._exec(cmd, dry_run=dry_run)
                    effects.append(eff)
            except Blocked as e:
                rolled = 0 if dry_run else self._rollback_to(started)
                out = dict(e.as_dict(), ok=False, dry_run=dry_run,
                           effects=effects, index=i, rolled_back=rolled,
                           journaled=len(self._entries) - started)
                return out
            return {"ok": True, "status": "done", "dry_run": dry_run,
                    "effects": effects, "commands": len(cmds),
                    "journaled": len(self._entries) - started}
        finally:
            self._confirm = previous_confirm

    def preview(self, text):
        """A dry run that also previews destructive commands."""
        return self.run(text, dry_run=True, confirm=True)

    def _rollback_to(self, started):
        n = len(self._entries) - started
        rolled = 0
        for _ in range(n):
            try:
                self._undo(1, dry_run=False)
                rolled += 1
            except Blocked:
                break
        return rolled

    def _exec(self, cmd, dry_run=False):
        fn = getattr(self, "_do_" + cmd.verb)
        return fn(cmd.args, dry_run=dry_run)

    # -- read-only verbs ---------------------------------------------

    def _do_read(self, args, dry_run=False):
        data, st = self._read_bytes(args["path"])
        truncated = len(data) > self.p.max_read_bytes or \
            st.st_size > self.p.max_read_bytes
        if len(data) > self.p.max_read_bytes:
            data = data[:self.p.max_read_bytes]
        text = data.decode("utf-8", "replace")
        all_rows = text.splitlines()
        total = len(all_rows)
        if "start" in args:
            start, end = args["start"], args["end"]
            rows = all_rows[start - 1:end]
            row_cut = False
            rng = [start, end]
        else:
            rows = all_rows[:self.p.max_rows]
            row_cut = total > self.p.max_rows
            rng = None
        return {"op": "read", "path": args["path"], "bytes": len(data),
                "rows": rows, "lines": total, "range": rng,
                "truncated": truncated or row_cut,
                "row_limit": row_cut}

    def _do_head(self, args, dry_run=False):
        data, _ = self._read_bytes(args["path"])
        rows = data.decode("utf-8", "replace").splitlines()
        n = args["n"]
        return {"op": "head", "path": args["path"], "rows": rows[:n],
                "lines": len(rows), "truncated": len(rows) > n}

    def _do_tail(self, args, dry_run=False):
        data, _ = self._read_bytes(args["path"])
        rows = data.decode("utf-8", "replace").splitlines()
        n = args["n"]
        return {"op": "tail", "path": args["path"],
                "rows": rows[-n:] if n else [], "lines": len(rows),
                "truncated": len(rows) > n}

    def _do_list(self, args, dry_run=False):
        fd = self._dir_fd(args["path"])
        try:
            names = sorted(os.listdir(fd))
        finally:
            os.close(fd)
        rows = []
        fd = self._dir_fd(args["path"])
        try:
            for name in names[:self.p.max_rows]:
                st = os.stat(name, dir_fd=fd, follow_symlinks=False)
                kind = ("dir" if statmod.S_ISDIR(st.st_mode) else
                        "link" if statmod.S_ISLNK(st.st_mode) else
                        "file" if statmod.S_ISREG(st.st_mode) else "other")
                rows.append({"name": name, "kind": kind, "size": st.st_size})
        finally:
            os.close(fd)
        return {"op": "list", "path": args["path"], "rows": rows,
                "truncated": len(names) > self.p.max_rows}

    def _do_stat(self, args, dry_run=False):
        parent, name = self._parent_fd(args["path"])
        try:
            st = os.stat(name, dir_fd=parent, follow_symlinks=False)
        except OSError as e:
            raise Blocked("not_found", "%s: %s" % (args["path"], e.strerror),
                          args["path"])
        finally:
            os.close(parent)
        kind = ("dir" if statmod.S_ISDIR(st.st_mode) else
                "link" if statmod.S_ISLNK(st.st_mode) else
                "file" if statmod.S_ISREG(st.st_mode) else "other")
        return {"op": "stat", "path": args["path"], "kind": kind,
                "size": st.st_size, "mode": oct(st.st_mode & 0o777),
                "mtime": st.st_mtime}

    def _do_search(self, args, dry_run=False):
        pattern = _unquote(args["pattern"])
        if not pattern:
            raise Blocked("empty_pattern")
        data, _ = self._read_bytes(args["path"])
        text = data.decode("utf-8", "replace")
        hits = []
        for i, line in enumerate(text.splitlines(), 1):
            if pattern in line:
                hits.append({"line": i, "text": line})
        return {"op": "search", "path": args["path"], "pattern": pattern,
                "rows": hits[:self.p.max_rows], "matches": len(hits),
                "truncated": len(hits) > self.p.max_rows}

    def _do_count(self, args, dry_run=False):
        data, _ = self._read_bytes(args["path"])
        rows = data.decode("utf-8", "replace").splitlines()
        out = {"op": "count", "path": args["path"], "lines": len(rows),
               "truncated": len(data) > self.p.max_read_bytes}
        if "pattern" in args:
            pattern = _unquote(args["pattern"])
            if not pattern:
                raise Blocked("empty_pattern")
            out["pattern"] = pattern
            out["matches"] = sum(1 for row in rows if pattern in row)
        return out

    def _do_diff(self, args, dry_run=False):
        left, _ = self._read_bytes(args["path"])
        right, _ = self._read_bytes(args["other"])
        a = left.decode("utf-8", "replace").splitlines()
        b = right.decode("utf-8", "replace").splitlines()
        rows = list(difflib.unified_diff(a, b, fromfile=args["path"],
                                         tofile=args["other"], lineterm=""))
        added = sum(1 for r in rows if r.startswith("+") and
                    not r.startswith("+++"))
        removed = sum(1 for r in rows if r.startswith("-") and
                      not r.startswith("---"))
        return {"op": "diff", "path": args["path"], "other": args["other"],
                "rows": rows[:self.p.max_rows], "added": added,
                "removed": removed, "truncated": len(rows) > self.p.max_rows}

    # -- mutating verbs ----------------------------------------------

    def _write_content(self, path, content, append=False, dry_run=False):
        content = _unquote(content).encode("utf-8")
        if len(content) > self.p.max_write_bytes:
            raise Blocked("content_too_long",
                          "%d > %d" % (len(content), self.p.max_write_bytes))
        existed, old = self._backup(path)
        if append:
            new = old + content
            if len(new) > self.p.max_write_bytes:
                raise Blocked("content_too_long", "file would exceed limit")
        else:
            new = content
        eff = {"op": "append" if append else "write", "path": path,
               "bytes": len(content), "existed": existed,
               "old_bytes": len(old), "new_bytes": len(new)}
        if dry_run:
            return eff
        self._record({"op": eff["op"], "path": path, "existed": existed},
                     blob=old if existed else None)
        self._atomic_write(path, new)
        return eff

    def _do_write(self, args, dry_run=False):
        return self._write_content(args["path"], args["content"],
                                   dry_run=dry_run)

    def _do_append(self, args, dry_run=False):
        return self._write_content(args["path"], args["content"], append=True,
                                   dry_run=dry_run)

    def _replace_bytes(self, path, old, new, all_occurrences, op):
        if not old:
            raise Blocked("empty_old")
        data, _ = self._read_full(path, self.p.max_write_bytes)
        count = data.count(old)
        if count == 0:
            raise Blocked("old_not_found", path, path)
        if count > 1 and not all_occurrences:
            lines = [str(data[:at].count(b"\n") + 1)
                     for at in _all_at(data, old)]
            raise Blocked("old_ambiguous", "%d occurrences, on lines %s; make it unique"
                          % (count, ", ".join(lines)), path)
        out = data.replace(old, new, -1 if all_occurrences else 1)
        if len(out) > self.p.max_write_bytes:
            raise Blocked("content_too_long")
        eff = {"op": op, "path": path, "occurrences": count,
               "old_bytes": len(data), "new_bytes": len(out)}
        return eff, data, out

    def _do_edit(self, args, dry_run=False):
        path = args["path"]
        old_text, new_text = _unquote(args["old"]), _unquote(args["new"])
        data, _ = self._read_full(path, self.p.max_write_bytes)
        keyed = self._keyed(path, data, old_text, new_text)
        if keyed is not None:
            out, eff = keyed
        else:
            eff, data, out = self._replace_bytes(
                path, old_text.encode("utf-8"), new_text.encode("utf-8"),
                False, "edit")
            eff["shown"] = keyedit.shown(data, out)
        if dry_run:
            return eff
        self._record({"op": "edit", "path": args["path"], "existed": True,
                      "after_sha": hashlib.sha256(out).hexdigest()},
                     blob=data)
        self._atomic_write(args["path"], out)
        return eff

    def _keyed(self, path, data, old, new):
        """A structured file (JSON, YAML, TOML, INI, .env) is edited by its key or by one exact piece
        of text that is not a key. (new bytes, effect) or None for any other file."""
        try:
            got = keyedit.edit(path, data, old, new)
        except keyedit.KeyEditError as exc:
            raise Blocked(exc.reason, exc.detail, path)
        if got is None:
            return None
        out, shown = got
        eff = {"op": "edit", "path": path, "occurrences": 1, "old_bytes": len(data),
               "new_bytes": len(out), "sha256": hashlib.sha256(data).hexdigest()[:12],
               "shown": shown}
        return out, eff

    def _do_replace(self, args, dry_run=False):
        old = _unquote(args["old"]).encode("utf-8")
        new = _unquote(args["new"]).encode("utf-8")
        try:
            keyedit.check_all(args["path"], self._read_full(
                args["path"], self.p.max_write_bytes)[0],
                old.decode("utf-8"), new.decode("utf-8"))
        except keyedit.KeyEditError as exc:
            raise Blocked(exc.reason, exc.detail, args["path"])
        eff, data, out = self._replace_bytes(args["path"], old, new, True,
                                            "replace")
        eff["shown"] = keyedit.shown(data, out)
        if dry_run:
            return eff
        self._record({"op": "replace", "path": args["path"], "existed": True,
                      "after_sha": hashlib.sha256(out).hexdigest()},
                     blob=data)
        self._atomic_write(args["path"], out)
        return eff

    def _line_edit(self, args, op, mutate):
        path = args["path"]
        text = self._read_text(path)
        lines = text.splitlines()
        had_newline = text.endswith("\n") or text == ""
        new_lines = mutate(lines)
        out = "\n".join(new_lines)
        if had_newline and new_lines:
            out += "\n"
        data = out.encode("utf-8")
        if len(data) > self.p.max_write_bytes:
            raise Blocked("content_too_long")
        eff = {"op": op, "path": path, "old_lines": len(lines),
               "new_lines": len(new_lines)}
        return eff, data

    def _do_insert(self, args, dry_run=False):
        line = args["line"]
        content = _unquote(args["content"])

        def mutate(lines):
            if args["side"] == "after":
                if line > len(lines):
                    raise Blocked("line_out_of_range",
                                  "%d > %d" % (line, len(lines)))
                idx = line
            else:
                if line > len(lines) + 1:
                    raise Blocked("line_out_of_range",
                                  "%d > %d" % (line, len(lines) + 1))
                idx = line - 1
            return lines[:idx] + [content] + lines[idx:]

        eff, data = self._line_edit(args, "insert", mutate)
        eff.update(side=args["side"], line=line)
        if dry_run:
            return eff
        old, _ = self._read_full(args["path"], self.p.max_write_bytes)
        self._record({"op": "insert", "path": args["path"], "existed": True},
                     blob=old)
        self._atomic_write(args["path"], data)
        return eff

    def _do_delete(self, args, dry_run=False):
        start, end = args["start"], args["end"]

        def mutate(lines):
            if end > len(lines):
                raise Blocked("line_out_of_range",
                              "%d > %d" % (end, len(lines)))
            return lines[:start - 1] + lines[end:]

        eff, data = self._line_edit(args, "delete", mutate)
        eff.update(start=start, end=end)
        if dry_run:
            return eff
        old, _ = self._read_full(args["path"], self.p.max_write_bytes)
        self._record({"op": "delete", "path": args["path"], "existed": True},
                     blob=old)
        self._atomic_write(args["path"], data)
        return eff

    def _do_copy(self, args, dry_run=False):
        src, dst = args["src"], args["dst"]
        if self._same_path(src, dst):
            raise Blocked("same_path", src, src)
        data, _ = self._read_full(src, self.p.max_write_bytes)
        existed, old = self._backup(dst)
        if existed:
            self._require_confirm("copy over existing %s" % dst, dry_run)
        eff = {"op": "copy", "src": src, "path": dst, "bytes": len(data),
               "existed": existed, "old_bytes": len(old)}
        if dry_run:
            return eff
        self._record({"op": "copy", "path": dst, "existed": existed},
                     blob=old if existed else None)
        self._atomic_write(dst, data)
        return eff

    def _do_move(self, args, dry_run=False):
        src, dst = args["src"], args["dst"]
        if self._same_path(src, dst):
            raise Blocked("same_path", src, src)
        src_data, _ = self._read_bytes(src,
                                       limit=self.p.max_write_bytes * 8)
        if len(src_data) > self.p.max_write_bytes * 8:
            raise Blocked("file_too_large", src, src)
        existed, old = self._backup(dst)
        if existed:
            self._require_confirm("move over existing %s" % dst, dry_run)
        eff = {"op": "move", "src": src, "path": dst,
               "bytes": len(src_data), "existed": existed,
               "old_bytes": len(old)}
        if dry_run:
            return eff
        self._record({"op": "move", "path": dst, "src": src,
                      "existed": existed},
                     blobs={"src": src_data,
                            "dst": old if existed else b""})
        try:
            src_parent, src_name = self._parent_fd(src)
            try:
                dst_parent, dst_name = self._parent_fd(dst)
                try:
                    os.rename(src_name, dst_name, src_dir_fd=src_parent,
                              dst_dir_fd=dst_parent)
                finally:
                    os.close(dst_parent)
            finally:
                os.close(src_parent)
        except Blocked:
            self._drop_last_entry()
            raise
        except OSError as e:
            self._drop_last_entry()
            raise Blocked("io_error", "%s -> %s: %s"
                          % (src, dst, e.strerror), src)
        return eff

    def _do_remove(self, args, dry_run=False):
        path = args["path"]
        existed, old = self._backup(path)
        if not existed:
            raise Blocked("not_found", path, path)
        self._require_confirm("remove %s" % path, dry_run)
        eff = {"op": "remove", "path": path, "old_bytes": len(old)}
        if dry_run:
            return eff
        self._record({"op": "remove", "path": path, "existed": True},
                     blob=old)
        try:
            self._unlink(path)
        except Blocked:
            self._drop_last_entry()
            raise
        return eff

    def _do_rmdir(self, args, dry_run=False):
        path = args["path"]
        parent, name = self._parent_fd(path)
        try:
            try:
                st = os.stat(name, dir_fd=parent, follow_symlinks=False)
            except OSError as e:
                raise Blocked("not_found", "%s: %s" % (path, e.strerror),
                              path)
            if not statmod.S_ISDIR(st.st_mode):
                raise Blocked("not_a_directory", path, path)
            self._require_confirm("rmdir %s" % path, dry_run)
            eff = {"op": "rmdir", "path": path}
            if dry_run:
                return eff
            self._record({"op": "rmdir", "path": path, "existed": True})
            try:
                os.rmdir(name, dir_fd=parent)
            except OSError as e:
                self._drop_last_entry()
                reason = "not_empty" if e.errno in (39, 17) else "io_error"
                raise Blocked(reason, "%s: %s" % (path, e.strerror), path)
            return eff
        finally:
            os.close(parent)

    def _do_mkdir(self, args, dry_run=False):
        parent, name = self._parent_fd(args["path"])
        eff = {"op": "mkdir", "path": args["path"]}
        if dry_run:
            os.close(parent)
            return eff
        try:
            os.mkdir(name, 0o755, dir_fd=parent)
        except OSError as e:
            raise Blocked("mkdir_failed", "%s: %s" % (name, e.strerror),
                          args["path"])
        finally:
            os.close(parent)
        self._record({"op": "mkdir", "path": args["path"], "existed": False})
        return eff

    def _do_mkdirs(self, args, dry_run=False):
        parts = [p for p in self._parts(args["path"]) if p != "."]
        if not parts:
            raise Blocked("empty_path", "no directory name", args["path"])
        fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY, dir_fd=self.root_fd)
        created = []
        try:
            try:
                for i, part in enumerate(parts):
                    rel = "/".join(parts[:i + 1])
                    try:
                        nfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY |
                                      os.O_NOFOLLOW, dir_fd=fd)
                    except FileNotFoundError:
                        if dry_run:
                            created.extend("/".join(parts[j:])
                                           for j in range(i, len(parts)))
                            break
                        try:
                            os.mkdir(part, 0o755, dir_fd=fd)
                        except OSError as e:
                            raise Blocked("mkdir_failed",
                                          "%s: %s" % (rel, e.strerror), rel)
                        created.append(rel)
                        nfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY |
                                      os.O_NOFOLLOW, dir_fd=fd)
                    except OSError as e:
                        raise Blocked("not_a_directory",
                                      "%s: %s" % (rel, e.strerror), rel)
                    os.close(fd)
                    fd = nfd
            except BaseException:
                for rel in reversed(created):
                    try:
                        parent, name = self._parent_fd(rel)
                        try:
                            os.rmdir(name, dir_fd=parent)
                        finally:
                            os.close(parent)
                    except (Blocked, OSError):
                        pass
                raise
        finally:
            os.close(fd)
        eff = {"op": "mkdirs", "path": args["path"], "created": created}
        if dry_run:
            return eff
        if created:
            self._record({"op": "mkdirs", "path": args["path"],
                          "existed": False, "created": created})
        return eff

    # -- undo ---------------------------------------------------------

    def _undo(self, n=1, dry_run=False):
        if n < 1:
            raise Blocked("syntax", "undo count must be >= 1")
        if n > len(self._entries):
            raise Blocked("nothing_to_undo", "%d > %d"
                          % (n, len(self._entries)))
        if dry_run:
            for entry in self._entries[-n:]:
                self._check_undo(entry)
            return {"op": "undo", "count": n,
                    "entries": [{"op": "undo", "undo_op": e["op"],
                                 "path": e["path"]}
                                for e in reversed(self._entries[-n:])]}
        done = []
        for _ in range(n):
            entry = self._entries[-1]
            done.append(self._undo_entry(entry))
            self._entries.pop()
            self._rewrite_journal()
        return {"op": "undo", "count": n, "entries": done}

    def _check_undo(self, entry):
        """An edit is undone only while the file still holds what the edit wrote: a later outside
        change is not overwritten by the undo."""
        if not entry.get("after_sha"):
            return
        now, _ = self._read_full(entry["path"], self.p.max_write_bytes)
        if hashlib.sha256(now).hexdigest() != entry["after_sha"]:
            raise Blocked("changed_since_edit", "%s changed after that edit, so the undo was not run"
                          % entry["path"], entry["path"])

    def _undo_entry(self, entry):
        op = entry["op"]
        path = entry["path"]
        self._check_undo(entry)
        eff = {"op": "undo", "undo_op": op, "path": path}
        if op == "mkdir":
            parent, name = self._parent_fd(path)
            try:
                os.rmdir(name, dir_fd=parent)
            except OSError as e:
                raise Blocked("undo_failed", "%s: %s" % (path, e.strerror),
                              path)
            finally:
                os.close(parent)
        elif op == "mkdirs":
            for rel in reversed(entry.get("created") or []):
                parent, name = self._parent_fd(rel)
                try:
                    os.rmdir(name, dir_fd=parent)
                except OSError as e:
                    raise Blocked("undo_failed",
                                  "%s: %s" % (rel, e.strerror), rel)
                finally:
                    os.close(parent)
        elif op == "rmdir":
            parent, name = self._parent_fd(path)
            try:
                os.mkdir(name, 0o755, dir_fd=parent)
            except OSError as e:
                raise Blocked("undo_failed", "%s: %s" % (path, e.strerror),
                              path)
            finally:
                os.close(parent)
        elif op == "move":
            src_old = self._read_blob(entry["blobs"]["src"])
            dst_old = (self._read_blob(entry["blobs"]["dst"])
                       if entry.get("existed") else None)
            self._atomic_write(entry["src"], src_old)
            if entry.get("existed"):
                self._atomic_write(path, dst_old)
            else:
                self._unlink(path, missing_ok=True)
        elif entry.get("existed"):
            self._atomic_write(path, self._read_blob(entry["blob"]))
        else:
            self._unlink(path, missing_ok=True)
        return eff

    # -- CLI ----------------------------------------------------------

    def run_to_dict(self, text, dry_run=False, confirm=False):
        return self.run(text, dry_run=dry_run, confirm=confirm)
