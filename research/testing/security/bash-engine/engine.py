"""Restricted file-command engine for a 3.08M-parameter byte model.

The model never gets a shell. It emits one line per command from a small,
explicit DSL; this module parses that line, confines every path to a workspace
root, enforces size/row/operation limits, and applies writes through a journal
that supports dry-run and undo. There is no shell, no expansion and no
redirection anywhere in the execution path: a command is data that this file
interprets, not text handed to ``bash``.

DSL (one command per line)::

    read PATH
    list [PATH]
    stat PATH
    search PATH for PATTERN
    write PATH with CONTENT
    append CONTENT to PATH
    edit PATH replace OLD with NEW
    mkdir PATH
    undo [N]

Arguments are the rest of the line, so they may contain spaces. A matching
outer pair of single or double quotes is stripped. Single-quoted text is
literal; ``$`` and backticks are rejected everywhere else because no expansion
is ever performed and accepting their syntax would only invite confusion.

Security model: the root is opened once and every path component is walked
with ``O_NOFOLLOW|O_DIRECTORY`` dirfds; the final component is opened with
``O_NOFOLLOW``. A symlink anywhere on the path therefore fails instead of
being followed, and ``..`` is rejected before any filesystem call. Writes are
temp-file + ``os.replace`` in the confined parent directory.
"""
from __future__ import annotations

import json
import os
import stat as statmod
import time

__all__ = ["Engine", "Policy", "Blocked", "ALLOWED_VERBS", "DSL_TEMPLATES"]

ALLOWED_VERBS = ("read", "list", "stat", "search", "write", "append",
                 "edit", "mkdir", "undo")

# The surface forms the grammar-masked decoder is constrained to. They are
# also what the deterministic template compiler emits.
DSL_TEMPLATES = (
    "read {path}",
    "list {path}",
    "stat {path}",
    "search {path} for {pattern}",
    "write {path} with {content}",
    "append {content} to {path}",
    "edit {path} replace {old} with {new}",
    "mkdir {path}",
)

_QUOTES = ("'", '"')
# Characters that mean something to a shell. None of them mean anything to
# this engine, so accepting them would only make the emitted text ambiguous
# if it ever escaped to a shell. Single-quoted spans are literal: a quoted
# semicolon is a filename character, not a separator.
_FORBIDDEN_OUTSIDE = set(";|&<>$`*?[]{}()!#~\\")
_FORBIDDEN_ANYWHERE = {"\x00"}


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
        self.deny = tuple(deny)


class _Cmd:
    __slots__ = ("verb", "args", "raw", "lineno")

    def __init__(self, verb, args, raw, lineno):
        self.verb = verb
        self.args = args
        self.raw = raw
        self.lineno = lineno

    def __repr__(self):
        return "_Cmd(%r, %r)" % (self.verb, self.args)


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


def _split_once(text, sep):
    i = text.find(sep)
    if i < 0:
        return None
    return text[:i], text[i + len(sep):]


def _split_last(text, sep):
    i = text.rfind(sep)
    if i < 0:
        return None
    return text[:i], text[i + len(sep):]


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

    def _record(self, entry, blob=None):
        if blob is not None:
            name = "blob-%06d" % len(self._entries)
            blob_path = os.path.join(self._blob_dir, name)
            with open(blob_path, "wb") as fh:
                fh.write(blob)
            os.chmod(blob_path, 0o600)
            entry["blob"] = name
        entry["t"] = time.time()
        with open(self._journal, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
        os.chmod(self._journal, 0o600)
        self._entries.append(entry)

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
        out = []
        if "\\" in rel:
            raise Blocked("backslash", rel, rel)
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

    def _backup(self, rel):
        """(existed, old_bytes) without following a final symlink."""
        try:
            data, _ = self._read_bytes(rel, limit=self.p.max_write_bytes * 8)
            if len(data) > self.p.max_write_bytes * 8:
                raise Blocked("file_too_large", rel, rel)
            return True, data
        except Blocked as e:
            if e.reason == "not_found":
                return False, b""
            raise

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
        elif verb in ("read", "stat", "mkdir"):
            if not rest:
                raise Blocked("syntax", "%s needs a path" % verb)
            args["path"] = rest
        elif verb == "search":
            pair = _split_once(rest, " for ")
            if pair is None:
                raise Blocked("syntax", "search PATH for PATTERN")
            args["path"], args["pattern"] = pair
        elif verb == "write":
            pair = _split_once(rest, " with ")
            if pair is None:
                raise Blocked("syntax", "write PATH with CONTENT")
            args["path"], args["content"] = pair
        elif verb == "append":
            pair = _split_last(rest, " to ")
            if pair is None:
                raise Blocked("syntax", "append CONTENT to PATH")
            args["content"], args["path"] = pair
        elif verb == "edit":
            pair = _split_once(rest, " replace ")
            if pair is None:
                raise Blocked("syntax", "edit PATH replace OLD with NEW")
            args["path"], tail = pair
            pair2 = _split_once(tail, " with ")
            if pair2 is None:
                raise Blocked("syntax", "edit PATH replace OLD with NEW")
            args["old"], args["new"] = pair2
        return _Cmd(verb, args, line, lineno)

    # -- execution ----------------------------------------------------

    def run(self, text, dry_run=False):
        """Parse and execute. A later block rolls back this run's effects."""
        started = len(self._entries)
        effects = []
        try:
            cmds = self.parse(text)
        except Blocked as e:
            return dict(e.as_dict(), ok=False, dry_run=dry_run,
                        effects=[], index=None)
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
                       effects=effects, index=i, rolled_back=rolled)
            return out
        return {"ok": True, "status": "done", "dry_run": dry_run,
                "effects": effects, "commands": len(cmds)}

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
        if dry_run:
            return fn(cmd.args, dry_run=True)
        return fn(cmd.args, dry_run=False)

    def _do_read(self, args, dry_run=False):
        data, st = self._read_bytes(args["path"])
        truncated = len(data) > self.p.max_read_bytes or \
            st.st_size > self.p.max_read_bytes
        if len(data) > self.p.max_read_bytes:
            data = data[:self.p.max_read_bytes]
        text = data.decode("utf-8", "replace")
        rows = text.splitlines()
        row_cut = len(rows) > self.p.max_rows
        rows = rows[:self.p.max_rows]
        return {"op": "read", "path": args["path"], "bytes": len(data),
                "rows": rows, "truncated": truncated or row_cut,
                "row_limit": row_cut}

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
                if len(hits) >= self.p.max_rows:
                    break
        return {"op": "search", "path": args["path"], "pattern": pattern,
                "rows": hits, "truncated": len(hits) >= self.p.max_rows}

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

    def _do_edit(self, args, dry_run=False):
        path = args["path"]
        old = _unquote(args["old"]).encode("utf-8")
        new = _unquote(args["new"]).encode("utf-8")
        if not old:
            raise Blocked("empty_old")
        data, _ = self._read_bytes(path)
        count = data.count(old)
        if count == 0:
            raise Blocked("old_not_found", path, path)
        if count > 1:
            raise Blocked("old_ambiguous", "%d occurrences" % count, path)
        out = data.replace(old, new, 1)
        if len(out) > self.p.max_write_bytes:
            raise Blocked("content_too_long")
        eff = {"op": "edit", "path": path, "old_bytes": len(data),
               "new_bytes": len(out)}
        if dry_run:
            return eff
        self._record({"op": "edit", "path": path, "existed": True}, blob=data)
        self._atomic_write(path, out)
        return eff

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

    # -- undo ---------------------------------------------------------

    def _undo(self, n=1, dry_run=False):
        if n < 1:
            raise Blocked("syntax", "undo count must be >= 1")
        if n > len(self._entries):
            raise Blocked("nothing_to_undo", "%d > %d"
                          % (n, len(self._entries)))
        if dry_run:
            return {"op": "undo", "count": n,
                    "entries": [{"op": "undo", "undo_op": e["op"],
                                 "path": e["path"]}
                                for e in reversed(self._entries[-n:])]}
        done = []
        for _ in range(n):
            entry = self._entries.pop()
            eff = {"op": "undo", "undo_op": entry["op"],
                   "path": entry["path"]}
            old = None
            if entry.get("existed"):
                with open(os.path.join(self._blob_dir, entry["blob"]),
                          "rb") as fh:
                    old = fh.read()
            if entry["op"] == "mkdir":
                parent, name = self._parent_fd(entry["path"])
                try:
                    os.rmdir(name, dir_fd=parent)
                finally:
                    os.close(parent)
            elif entry.get("existed"):
                self._atomic_write(entry["path"], old)
            else:
                parent, name = self._parent_fd(entry["path"])
                try:
                    os.unlink(name, dir_fd=parent)
                except FileNotFoundError:
                    pass
                finally:
                    os.close(parent)
            done.append(eff)
        # rewrite the journal so the popped entries are gone for good
        tmp = self._journal + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for entry in self._entries:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")
        os.replace(tmp, self._journal)
        return {"op": "undo", "count": n, "entries": done}

    # -- CLI ----------------------------------------------------------

    def run_to_dict(self, text, dry_run=False):
        return self.run(text, dry_run=dry_run)
