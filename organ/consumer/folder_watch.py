"""Silent, opt-in local folder watcher: keep an organ-rs archive in step.

A person's everyday documents live in folders, not in an upload box. This
watcher polls an explicitly named set of folders, extracts each document with
the same decoders ingest.py uses (PDF, DOCX, XLSX, CSV, Markdown, HTML, ...),
and indexes the text into the persistent organ-rs archive so the normal
retrieval path can answer from it. It is a local indexer, nothing else:

* **Opt-in.** Nothing runs unless a caller constructs a FolderWatcher or sets
  ``REBAR_FOLDER_WATCH=1`` (see watcher_from_env). There is no default folder:
  home directories, "/" and any root that contains the home directory are
  refused unless allow_unsafe_root is set deliberately.
* **Confined.** Every root is resolved with realpath once; every file is
  checked to resolve under its root, and symlinks are not followed unless
  follow_symlinks is set. Excluded directories (.git, node_modules, caches,
  virtualenvs) are pruned before descent.
* **Bounded.** File size (max_bytes), file count (max_files), decoded text
  (ingest._READ_CAP) and archive members (ingest's zip caps) are all capped;
  a file over a cap is counted and skipped, never buffered.
* **Provenance kept.** A document is keyed by its path below the root, and
  its first line is ``# <relative path> (<kind>)`` so a retrieved span still
  names the file it came from. The state file maps every doc id back to every
  path that carries that content.
* **Hash dedup.** Content is SHA-256 hashed; a second path with the same
  bytes aliases the existing document instead of storing a copy. A document
  is removed from the archive only when its last path disappears.
* **No PII assumptions, no network.** Nothing is sent anywhere, no address,
  name or account is parsed or inferred, and the state file holds paths,
  hashes and timestamps only. Deleting the state file re-indexes the folder.
* **Silent.** No output by default; logging goes to the ``folder_watch``
  logger at DEBUG and errors at EXCEPTION. scan_once returns counters.

Configuration (environment, read by watcher_from_env):

===========================  ===============================================
``REBAR_FOLDER_WATCH``       ``1`` enables the watcher (anything else: off)
``REBAR_WATCH_ROOTS``        ``os.pathsep``-separated folders (required)
``REBAR_WATCH_ARCHIVE``      organ archive (default: rust_organ.default_archive())
``REBAR_WATCH_INTERVAL``     poll seconds (default 2.0)
``REBAR_WATCH_DEBOUNCE``     quiet seconds before a changed file is re-read (0.5)
``REBAR_WATCH_EXTS``        comma-separated extensions (default: everyday set)
``REBAR_WATCH_MAX_MB``       largest file indexed (default 32)
``REBAR_WATCH_MAX_FILES``    files per scan (default 10000)
``REBAR_WATCH_FOLLOW_SYMLINKS``  ``1`` follows links that stay under the root
``REBAR_WATCH_ALLOW_UNSAFE_ROOT`` ``1`` permits home/"/" roots (deliberate)
``REBAR_WATCH_STATE``        state JSON (default ``<archive>/folder-watch.json``)
===========================  ===============================================

Run it::

    python3 -m organ.consumer.folder_watch --root ~/Documents/notes
    REBAR_FOLDER_WATCH=1 REBAR_WATCH_ROOTS=$HOME/Documents/notes \\
        python3 -m organ.consumer.folder_watch --from-env

The watcher is a polling loop by design: portable and dependency-free, with
one directory walk per interval and no inotify handle per folder. Folders that
need sub-second reaction can lower ``REBAR_WATCH_INTERVAL``; the walk only
stats files and hashes those whose size/mtime changed.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import argparse
import fnmatch
import hashlib
import json
import logging
import os
import signal
import stat
import threading
import time
from dataclasses import dataclass

try:
    from .ingest import read_file
    from .rust_organ import (OrganError, RustOrgan, default_archive,
                             find_binary, slugify)
except ImportError:            # flat import path (organ/consumer on sys.path)
    from ingest import read_file
    from rust_organ import (OrganError, RustOrgan, default_archive,
                            find_binary, slugify)

log = logging.getLogger("folder_watch")

# Everyday documents. Decoding is ingest.read_file's job; the extension only
# decides what a folder scan considers a document at all.
DEFAULT_EXTENSIONS = frozenset({
    ".md", ".markdown", ".txt", ".text", ".rst", ".org", ".log",
    ".csv", ".tsv", ".json", ".jsonl", ".xml", ".html", ".htm",
    ".pdf", ".docx", ".xlsx", ".pptx", ".odt", ".odp", ".ods",
    ".epub", ".sqlite", ".sqlite3",
})

# Never descend into these: they are tool state, not a person's documents,
# and they are where a folder walk otherwise explodes.
_SKIP_DIR_NAMES = frozenset({
    "__pycache__", ".git", ".hg", ".svn", ".venv", "venv", "env",
    "node_modules", "target", "dist", "build", ".cache", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".tox", ".idea", ".vscode",
})

_STATE_VERSION = 1
_HASH_CHUNK = 1 << 20


def _is_under(root: str, path: str) -> bool:
    """True when ``path`` is ``root`` or below it (both absolute)."""
    try:
        return os.path.commonpath([root, path]) == root
    except ValueError:          # different drives on Windows
        return False


def _safe_root(root: str, allow_unsafe: bool = False) -> str:
    """Resolve and vet one watch root; raises ValueError when it is unsafe."""
    real = os.path.realpath(os.path.abspath(os.path.expanduser(str(root))))
    if not os.path.isdir(real):
        raise ValueError("watch root is not a directory: %s" % root)
    if not allow_unsafe:
        home = os.path.realpath(os.path.expanduser("~"))
        if real == os.sep:
            raise ValueError(
                "refusing to watch '/': name the folders you mean, or pass "
                "allow_unsafe_root=True deliberately")
        if real == home or _is_under(real, home):
            raise ValueError(
                "refusing to watch %s: it is (or contains) the home directory; "
                "name a subfolder, or pass allow_unsafe_root=True deliberately"
                % real)
    return real


def _env_bool(env, name: str, default: bool = False) -> bool:
    raw = (env.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_float(env, name: str, default: float, allow_zero: bool = False) -> float:
    try:
        value = float(env.get(name) or default)
    except (TypeError, ValueError):
        return default
    if value > 0 or (allow_zero and value == 0):
        return value
    return default


def _env_int(env, name: str, default: int) -> int:
    try:
        value = int(env.get(name) or default)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


@dataclass(frozen=True)
class WatchConfig:
    """What to watch and how. Roots are required: there is no default."""

    roots: tuple
    archive: str | None = None
    extensions: frozenset = DEFAULT_EXTENSIONS
    interval_s: float = 2.0
    debounce_s: float = 0.5
    recursive: bool = True
    max_bytes: int = 32 << 20
    max_files: int = 10000
    follow_symlinks: bool = False
    allow_unsafe_root: bool = False
    state_path: str | None = None
    exclude: tuple = ()

    def __post_init__(self):
        if not self.roots:
            raise ValueError("WatchConfig needs at least one root")
        if self.interval_s <= 0:
            raise ValueError("interval_s must be positive")
        if self.debounce_s < 0:
            raise ValueError("debounce_s must not be negative")
        if self.max_bytes <= 0 or self.max_files <= 0:
            raise ValueError("max_bytes and max_files must be positive")
        exts = frozenset(
            (e if e.startswith(".") else "." + e).lower()
            for e in self.extensions if str(e).strip())
        object.__setattr__(self, "extensions", exts or DEFAULT_EXTENSIONS)
        object.__setattr__(self, "roots", tuple(str(r) for r in self.roots))


class FolderWatcher:
    """Poll ``roots`` and keep one organ-rs archive in step with them.

    ``organ`` is an already-open RustOrgan (the caller keeps ownership) or
    None to open the archive named by config.archive lazily. ``scan_once``
    is synchronous and is what the thread runs; tests use it directly.
    """

    def __init__(self, config: WatchConfig, organ=None):
        if not isinstance(config, WatchConfig):
            raise TypeError("config must be a WatchConfig")
        self.config = config
        resolved = [_safe_root(r, config.allow_unsafe_root)
                    for r in config.roots]
        # overlapping roots would walk a folder twice; the longest path wins
        self._roots = tuple(sorted(
            r for r in set(resolved)
            if not any(r != other and _is_under(other, r)
                       for other in resolved)))
        self.archive = os.path.abspath(
            os.path.expanduser(config.archive or default_archive()))
        self._state_path = os.path.abspath(os.path.expanduser(
            config.state_path
            or os.path.join(self.archive, "folder-watch.json")))
        self._organ = organ
        self._owns_organ = organ is None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None
        self._paths = {}        # path -> {doc_id, sha256, size, mtime_ns}
        self._docs = {}         # doc_id -> {sha256, paths: [path, ...]}
        self._failed = {}       # path -> {size, mtime_ns, error}
        self._pending = {}      # path -> ((size, mtime_ns), due_epoch)
        self._walk_truncated = False
        self._dirty = False
        self.last_stats = {}
        self._load_state()

    # -- state -----------------------------------------------------------
    def _load_state(self):
        # A state file beside a wiped archive would claim documents the organ
        # no longer has and keep them from being re-indexed.
        if not os.path.exists(os.path.join(self.archive, "manifest.tsv")):
            return
        try:
            with open(self._state_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return
        if not isinstance(data, dict) or data.get("version") != _STATE_VERSION:
            return
        for path, entry in (data.get("paths") or {}).items():
            try:
                path = os.path.abspath(str(path))
                doc_id = str(entry["doc_id"])
                digest = str(entry["sha256"])
                size = int(entry["size"])
                mtime_ns = int(entry["mtime_ns"])
            except (KeyError, TypeError, ValueError):
                continue
            if not any(_is_under(r, path) for r in self._roots):
                continue        # another configuration's folder: leave it alone
            self._paths[path] = {"doc_id": doc_id, "sha256": digest,
                                 "size": size, "mtime_ns": mtime_ns}
            doc = self._docs.setdefault(doc_id, {"sha256": digest,
                                                "paths": []})
            doc["paths"].append(path)
        for path, entry in (data.get("failed") or {}).items():
            try:
                path = os.path.abspath(str(path))
                if any(_is_under(r, path) for r in self._roots):
                    self._failed[path] = {
                        "size": int(entry["size"]),
                        "mtime_ns": int(entry["mtime_ns"]),
                        "error": str(entry.get("error", ""))}
            except (KeyError, TypeError, ValueError):
                continue

    def _save_state(self):
        parent = os.path.dirname(self._state_path) or "."
        os.makedirs(parent, exist_ok=True)
        data = {"version": _STATE_VERSION,
                "paths": self._paths,
                "failed": self._failed}
        tmp = self._state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1, sort_keys=True)
        os.replace(tmp, self._state_path)

    # -- paths -----------------------------------------------------------
    def _excluded(self, path: str) -> bool:
        name = os.path.basename(path)
        return any(fnmatch.fnmatch(path, pat) or fnmatch.fnmatch(name, pat)
                   for pat in self.config.exclude)

    def _root_for(self, path: str) -> str:
        matches = [r for r in self._roots if _is_under(r, path)]
        return max(matches, key=len) if matches else self._roots[0]

    def _iter_files(self):
        count = 0
        for root in self._roots:
            for dirpath, dirnames, filenames in os.walk(
                    root, followlinks=self.config.follow_symlinks,
                    topdown=True):
                keep = []
                for name in sorted(dirnames):
                    p = os.path.join(dirpath, name)
                    if name in _SKIP_DIR_NAMES or name.startswith(".git"):
                        continue
                    if self._excluded(p):
                        continue
                    if not self.config.follow_symlinks and os.path.islink(p):
                        continue
                    if not _is_under(root, os.path.realpath(p)):
                        continue
                    keep.append(name)
                dirnames[:] = keep
                if not self.config.recursive:
                    dirnames[:] = []
                for name in sorted(filenames):
                    p = os.path.join(dirpath, name)
                    if os.path.splitext(name)[1].lower() not in self.config.extensions:
                        continue
                    if self._excluded(p):
                        continue
                    if not self.config.follow_symlinks and os.path.islink(p):
                        continue
                    if not _is_under(root, os.path.realpath(p)):
                        continue
                    if count >= self.config.max_files:
                        self._walk_truncated = True
                        return
                    count += 1
                    yield root, p

    def _hash_file(self, path: str) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(_HASH_CHUNK)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()

    def _archive_bytes(self, path: str) -> bytes:
        """Decoded document text with a provenance header the archive keeps."""
        blob, kind = read_file(path)
        rel = os.path.relpath(path, self._root_for(path)).replace(os.sep, "/")
        header = ("# %s (%s)\n" % (rel, kind)).encode("latin-1", "replace")
        return header + blob

    # -- organ -----------------------------------------------------------
    def _organ_handle(self):
        if self._organ is None:
            binary = find_binary()
            if not binary:
                raise RuntimeError(
                    "organ-rs binary not found: build organ-rs or set "
                    "REBAR_ORGAN_RS_BIN")
            self._organ = RustOrgan(binary, self.archive)
        self._organ.ensure()
        return self._organ

    # -- index operations ------------------------------------------------
    def _doc_with_hash(self, digest: str):
        for doc_id, doc in self._docs.items():
            if doc.get("sha256") == digest and doc.get("paths"):
                return doc_id
        return None

    def _new_doc_id(self, path: str) -> str:
        rel = os.path.relpath(path, self._root_for(path))
        base = slugify(os.path.splitext(rel.replace(os.sep, "-"))[0])
        if base not in self._docs:
            return base
        return slugify("%s-%s" % (base,
                                 hashlib.sha1(path.encode("utf-8")).hexdigest()[:8]))

    def _alias(self, path: str, doc_id: str, digest: str, st) -> None:
        doc = self._docs[doc_id]
        if path not in doc["paths"]:
            doc["paths"].append(path)
        self._paths[path] = {"doc_id": doc_id, "sha256": digest,
                             "size": st.st_size, "mtime_ns": st.st_mtime_ns}

    def _apply_path(self, organ, path: str, st) -> str:
        digest = self._hash_file(path)
        entry = self._paths.get(path)
        if entry is not None and entry["sha256"] == digest:
            entry["size"], entry["mtime_ns"] = st.st_size, st.st_mtime_ns
            return "unchanged"
        other = self._doc_with_hash(digest)
        if entry is not None:
            doc = self._docs.get(entry["doc_id"]) or {}
            sole = len(doc.get("paths") or ()) <= 1
            if other is not None and other != entry["doc_id"]:
                if not self._remove_path(organ, path):
                    raise OrganError("could not drop the old copy of %s" % path)
                self._alias(path, other, digest, st)
                return "deduped"
            if sole:
                # Same doc id, new version: the Rust store tombstones the old
                # one, so the path keeps its identity and its history.
                organ.ingest_blobs([(entry["doc_id"],
                                     self._archive_bytes(path))])
                doc["sha256"] = digest
                entry.update(sha256=digest, size=st.st_size,
                             mtime_ns=st.st_mtime_ns)
                return "reindexed"
            if not self._remove_path(organ, path):
                raise OrganError("could not drop the old copy of %s" % path)
        if other is not None:
            self._alias(path, other, digest, st)
            return "deduped"
        doc_id = self._new_doc_id(path)
        organ.ingest_blobs([(doc_id, self._archive_bytes(path))])
        self._docs[doc_id] = {"sha256": digest, "paths": [path]}
        self._paths[path] = {"doc_id": doc_id, "sha256": digest,
                             "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        return "indexed"

    def _remove_path(self, organ, path: str) -> bool:
        """Forget one path; delete its document when nothing else carries it.

        Returns False (and leaves the record in place) when the organ refused
        the delete: the next scan retries instead of pretending the document
        is gone while it is still searchable.
        """
        entry = self._paths.get(path)
        if entry is None:
            return True
        doc = self._docs.get(entry["doc_id"])
        others = [p for p in (doc or {}).get("paths", ()) if p != path]
        if not others:
            try:
                organ.delete(entry["doc_id"])
            except OrganError as exc:
                log.warning("could not delete %s: %s", entry["doc_id"], exc)
                return False
            self._docs.pop(entry["doc_id"], None)
        else:
            doc["paths"] = others
        self._paths.pop(path, None)
        return True

    # -- scanning --------------------------------------------------------
    def scan_once(self, now: float = None) -> dict:
        """One pass over the roots; returns this pass's counters.

        ``now`` is injectable so a debounce window can be tested without
        sleeping. Unchanged files cost a stat; only a size/mtime change is
        hashed and re-read.
        """
        now = time.time() if now is None else now
        stats = {"indexed": 0, "reindexed": 0, "deduped": 0, "removed": 0,
                 "unchanged": 0, "skipped_large": 0, "skipped_many": 0,
                 "errors": 0}
        with self._lock:
            organ = None
            seen = set()
            self._walk_truncated = False
            for _root, path in self._iter_files():
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                seen.add(path)
                if st.st_size > self.config.max_bytes:
                    stats["skipped_large"] += 1
                    continue
                entry = self._paths.get(path)
                if entry is not None and entry["size"] == st.st_size \
                        and entry["mtime_ns"] == st.st_mtime_ns:
                    stats["unchanged"] += 1
                    continue
                failed = self._failed.get(path)
                if failed is not None and not failed.get("retry") \
                        and failed["size"] == st.st_size \
                        and failed["mtime_ns"] == st.st_mtime_ns:
                    continue
                sig = (st.st_size, st.st_mtime_ns)
                due = self._pending.get(path)
                if entry is not None and self.config.debounce_s > 0:
                    if due is None or due[0] != sig:
                        self._pending[path] = (sig, now + self.config.debounce_s)
                        continue
                    if now < due[1]:
                        continue
                    self._pending.pop(path, None)
                try:
                    if organ is None:
                        organ = self._organ_handle()
                    result = self._apply_path(organ, path, st)
                except Exception as exc:  # one bad document never stops the folder
                    self._failed[path] = {
                        "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                        "error": "%s: %s" % (type(exc).__name__, exc),
                        "retry": isinstance(exc, OrganError)}
                    stats["errors"] += 1
                    self._dirty = True
                    log.debug("ingest failed for %s: %s", path, exc)
                    continue
                self._failed.pop(path, None)
                stats[result] += 1
                self._dirty = True
            if self._walk_truncated:
                stats["skipped_many"] = 1
            for path in list(self._paths):
                if path in seen:
                    continue
                if not any(_is_under(r, path) for r in self._roots):
                    continue
                if os.path.lexists(path):
                    continue    # unreadable this pass, not gone
                try:
                    if organ is None:
                        organ = self._organ_handle()
                    if self._remove_path(organ, path):
                        stats["removed"] += 1
                        self._dirty = True
                except Exception as exc:
                    stats["errors"] += 1
                    log.debug("remove failed for %s: %s", path, exc)
            for path in list(self._failed):
                if not os.path.lexists(path):
                    self._failed.pop(path, None)
                    self._dirty = True
            for path in list(self._pending):
                if path not in seen:
                    self._pending.pop(path, None)
            if self._dirty:
                try:
                    self._save_state()
                    self._dirty = False
                except OSError as exc:
                    log.warning("could not save watcher state: %s", exc)
            self.last_stats = stats
        return stats

    # -- lifecycle -------------------------------------------------------
    def start(self, initial_scan: bool = True):
        """Scan once, then poll in a daemon thread. Idempotent."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._stop.clear()
        if initial_scan:
            self.scan_once()
        thread = threading.Thread(target=self._run, name="folder-watch",
                                  daemon=True)
        with self._lock:
            self._thread = thread
        thread.start()
        return self

    def _run(self):
        log.debug("watching %s into %s every %.2fs", self._roots,
                  self.archive, self.config.interval_s)
        while not self._stop.is_set():
            self._stop.wait(self.config.interval_s)
            if self._stop.is_set():
                break
            try:
                self.scan_once()
            except Exception:   # a scan bug must not kill the thread silently
                _fell_back()
                log.exception("folder scan failed")
        log.debug("watcher stopped")

    def stop(self, timeout: float = 5.0):
        """Ask the thread to finish and wait for it; idempotent, safe."""
        self._stop.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive() \
                and thread is not threading.current_thread():
            thread.join(timeout)
        self.close()
        return self

    def close(self):
        """Release the organ daemon this watcher opened (never a caller's)."""
        with self._lock:
            organ = self._organ
            self._organ = None if self._owns_organ else self._organ
        if self._owns_organ and organ is not None:
            try:
                organ.close()
            except Exception:
                _fell_back()
                pass

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc_info):
        self.stop()
        return False


def watcher_from_env(environ=None):
    """FolderWatcher from REBAR_* variables, or None when not opted in."""
    env = os.environ if environ is None else environ
    if not _env_bool(env, "REBAR_FOLDER_WATCH"):
        return None
    roots = tuple(p for p in (env.get("REBAR_WATCH_ROOTS") or "").split(os.pathsep)
                  if p.strip())
    if not roots:
        raise ValueError("REBAR_FOLDER_WATCH is on but REBAR_WATCH_ROOTS is empty")
    raw_exts = (env.get("REBAR_WATCH_EXTS") or "").strip()
    config = WatchConfig(
        roots=roots,
        archive=env.get("REBAR_WATCH_ARCHIVE") or None,
        extensions=(frozenset(e.strip() for e in raw_exts.split(",") if e.strip())
                    if raw_exts else DEFAULT_EXTENSIONS),
        interval_s=_env_float(env, "REBAR_WATCH_INTERVAL", 2.0),
        debounce_s=_env_float(env, "REBAR_WATCH_DEBOUNCE", 0.5, allow_zero=True),
        max_bytes=_env_int(env, "REBAR_WATCH_MAX_MB", 32) << 20,
        max_files=_env_int(env, "REBAR_WATCH_MAX_FILES", 10000),
        follow_symlinks=_env_bool(env, "REBAR_WATCH_FOLLOW_SYMLINKS"),
        allow_unsafe_root=_env_bool(env, "REBAR_WATCH_ALLOW_UNSAFE_ROOT"),
        state_path=env.get("REBAR_WATCH_STATE") or None,
    )
    return FolderWatcher(config)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="folder_watch",
        description="Silently index explicitly named folders into organ-rs.")
    parser.add_argument("--root", action="append", default=[],
                        metavar="DIR", help="folder to watch (repeatable)")
    parser.add_argument("--archive", help="organ archive directory")
    parser.add_argument("--interval", type=float, help="poll seconds")
    parser.add_argument("--debounce", type=float, help="quiet seconds")
    parser.add_argument("--max-mb", type=int, help="largest file indexed")
    parser.add_argument("--ext", action="append", help="extension (repeatable)")
    parser.add_argument("--state", help="state JSON path")
    parser.add_argument("--follow-symlinks", action="store_true")
    parser.add_argument("--allow-unsafe-root", action="store_true")
    parser.add_argument("--from-env", action="store_true",
                        help="read REBAR_WATCH_* instead of flags")
    parser.add_argument("--once", action="store_true",
                        help="one scan, then exit")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose
                        else logging.WARNING)
    if args.from_env:
        watcher = watcher_from_env()
        if watcher is None:
            parser.error("REBAR_FOLDER_WATCH is not enabled")
    else:
        if not args.root:
            parser.error("--root is required: the watcher has no default folder")
        watcher = FolderWatcher(WatchConfig(
            roots=tuple(args.root),
            archive=args.archive,
            extensions=frozenset(args.ext) if args.ext else DEFAULT_EXTENSIONS,
            interval_s=args.interval or 2.0,
            debounce_s=args.debounce if args.debounce is not None else 0.5,
            max_bytes=(args.max_mb << 20) if args.max_mb else 32 << 20,
            follow_symlinks=args.follow_symlinks,
            allow_unsafe_root=args.allow_unsafe_root,
            state_path=args.state,
        ))
    if args.once:
        watcher.scan_once()
        watcher.close()
        return 0
    done = threading.Event()

    def _on_signal(_signum, _frame):
        done.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    watcher.start()
    try:
        done.wait()
    finally:
        watcher.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
