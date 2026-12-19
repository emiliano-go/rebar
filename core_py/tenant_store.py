"""Tenant stores: one SQLite store per organisation, bounded handles.

An organisation's shared workspace used to be one more per-member directory
(``users/org-<org>/``) and every workspace kept its own SQLite connection for
the life of the process. Scanning a 400-member organisation therefore opened
1,204 file descriptors (~3 per WAL database) and never closed them.

This module is the storage half of the tenant consolidation:

- ``tenant_data_dir(data_root, org)`` names the one tenant directory
  (``orgs/<org>/data``). The workspace principal is unchanged, so every
  existing subsystem keeps its user id.
- ``TenantStore`` is an ownership-aware SQLite store inside that directory.
  Rows carry ``org``, ``owner`` and ``space`` plus tags, so an owner query and
  an org query are indexed reads, and a store only ever answers for its own
  organisation.
- ``HandleCache`` is a process-wide LRU with a TTL. It bounds the number of
  open SQLite handles instead of caching one forever per workspace; entries
  in use are never evicted, and the count is shared by every thread rather
  than multiplied by them.

The legacy workspace is read to backfill ownership (``mirror_workspace``):
a record's author comes from its own metadata/tags or from the journal that
recorded the mutation; when neither says, the organisation owns the row.
Nothing is deleted: the tenant is a store beside the legacy tree.
"""
import collections
import contextlib
import hashlib
import json
import os
import re
import sqlite3
import threading
import time

TENANT_SUBDIR = "data"
TENANT_DB = "tenant.db"
ORG_PREFIX = "org-"
ORG_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")

DEFAULT_MAX_HANDLES = 8
DEFAULT_TTL_SECONDS = 300.0
#: One query is bounded so a caller asking for "everything" cannot turn an
#: indexed read into an unbounded allocation; page with offset instead.
MAX_QUERY_ROWS = 1000
ENV_HANDLES = "REBAR_TENANT_HANDLES"
ENV_TTL = "REBAR_TENANT_TTL"

SPACE_IDS = ("personal", "team", "project", "org")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tenant_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY,
    org TEXT NOT NULL,
    owner TEXT NOT NULL DEFAULT '',
    space TEXT NOT NULL DEFAULT 'org',
    kind TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT,
    tags TEXT NOT NULL DEFAULT '[]',
    acl_epoch INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE (org, space, kind, key)
);
CREATE INDEX IF NOT EXISTS entries_owner ON entries (org, owner, kind);
CREATE INDEX IF NOT EXISTS entries_space ON entries (org, space, kind);
CREATE INDEX IF NOT EXISTS entries_kind ON entries (org, kind, key);
"""


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------

def valid_org(org):
    return isinstance(org, str) and bool(ORG_ID_RE.match(org))


def org_of_workspace(uid):
    """The organisation a workspace id names, or None for a person."""
    uid = str(uid or "")
    if uid.startswith(ORG_PREFIX):
        org = uid[len(ORG_PREFIX):]
        return org if valid_org(org) else None
    return None


def org_workspace(org):
    return ORG_PREFIX + str(org)


def tenant_data_dir(data_root, org):
    if not valid_org(org):
        raise ValueError("invalid organisation id: %r" % (org,))
    return os.path.join(os.path.abspath(data_root), "orgs", org,
                        TENANT_SUBDIR)


def legacy_workspace_dir(data_root, org):
    return os.path.join(os.path.abspath(data_root), "users", org_workspace(org))


def tenant_db_path(data_root, org):
    return os.path.join(tenant_data_dir(data_root, org), TENANT_DB)


def workspace_paths(data_root, uid):
    """The paths one workspace's path-bearing tools may touch.

    A person's workspace is ``users/<uid>``. An organisation's shared
    workspace is the tenant store ``orgs/<org>/data``; the legacy
    ``users/org-<org>`` tree stays readable during the dual-read window so a
    rollback needs no policy change. Never the whole organisation directory:
    secrets, audit and membership documents are not tool content.
    """
    data_root = os.path.abspath(data_root)
    org = org_of_workspace(uid)
    if org:
        return [tenant_data_dir(data_root, org),
                legacy_workspace_dir(data_root, org)]
    return [os.path.join(data_root, "users", str(uid))]


def space_of(owner, org):
    """A row's default space: somebody's own is personal, the org's is org."""
    owner = str(owner or "")
    return "personal" if owner and owner != str(org) else "org"


def tenant_tags(org, owner, space=None):
    owner = str(owner or org)
    return ["org:%s" % org, "user:%s" % owner,
            "space:%s" % (space or space_of(owner, org))]


# ---------------------------------------------------------------------------
# bounded handles
# ---------------------------------------------------------------------------

def _env_number(name, default, cast):
    try:
        return cast(os.environ.get(name) or default)
    except (TypeError, ValueError):
        return default


class HandleCache:
    """A process-wide LRU of SQLite connections with a time-to-live.

    One entry is one database (up to three descriptors with WAL). The bound is
    on the cache, not on the thread: a per-thread cache multiplies the same
    limit by the number of request threads, which is how a bounded design can
    still exhaust a process. A borrowed handle is pinned (``refs``) so an
    eviction can never close a connection another thread is using; the bound
    may be exceeded only while that many handles are simultaneously in use.
    """

    def __init__(self, max_open=None, ttl=None):
        self.max_open = max(1, int(max_open if max_open is not None
                                  else _env_number(ENV_HANDLES,
                                                   DEFAULT_MAX_HANDLES, int)))
        self.ttl = float(ttl if ttl is not None
                         else _env_number(ENV_TTL, DEFAULT_TTL_SECONDS, float))
        self._lock = threading.RLock()
        self._items = collections.OrderedDict()  # path -> [conn, used, refs, lock]
        self.hits = self.misses = self.evictions = self.closed = 0

    def _connect(self, path):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        conn = sqlite3.connect(path, timeout=5.0, isolation_level=None,
                               check_same_thread=False)
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        for stmt in [s.strip() for s in _SCHEMA.split(";") if s.strip()]:
            conn.execute(stmt + ";")
        return conn

    def _close(self, path):
        item = self._items.pop(path, None)
        if item is None:
            return
        with contextlib.suppress(sqlite3.Error):
            item[0].close()
        self.closed += 1

    def _trim(self):
        while len(self._items) > self.max_open:
            victim = None
            for path, item in self._items.items():
                if item[2] == 0:
                    victim = path
                    break
            if victim is None:
                return
            self._close(victim)
            self.evictions += 1

    @contextlib.contextmanager
    def borrow(self, path):
        path = os.path.realpath(os.path.abspath(path))
        with self._lock:
            now = time.monotonic()
            item = self._items.get(path)
            if item is not None and self.ttl > 0 and now - item[1] > self.ttl:
                self._close(path)
                item = None
            if item is None:
                item = [self._connect(path), now, 0, threading.RLock()]
                self._items[path] = item
                self.misses += 1
            else:
                item[1] = now
                self.hits += 1
            item[2] += 1
            self._items.move_to_end(path)
            self._trim()
            conn, conn_lock = item[0], item[3]
        conn_lock.acquire()
        try:
            yield conn
        finally:
            conn_lock.release()
            with self._lock:
                item = self._items.get(path)
                if item is not None:
                    item[1] = time.monotonic()
                    item[2] -= 1
                    self._trim()

    def close_expired(self, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            for path, item in list(self._items.items()):
                if item[2] == 0 and self.ttl > 0 and now - item[1] > self.ttl:
                    self._close(path)

    def close_all(self):
        with self._lock:
            for path in list(self._items):
                self._close(path)

    def stats(self):
        with self._lock:
            return {"open": len(self._items), "max": self.max_open,
                    "ttl": self.ttl,
                    "in_use": sum(1 for i in self._items.values() if i[2]),
                    "hits": self.hits, "misses": self.misses,
                    "evictions": self.evictions, "closed": self.closed}


_DEFAULT_CACHE = None
_DEFAULT_LOCK = threading.Lock()


def default_cache():
    global _DEFAULT_CACHE
    if _DEFAULT_CACHE is None:
        with _DEFAULT_LOCK:
            if _DEFAULT_CACHE is None:
                _DEFAULT_CACHE = HandleCache()
    return _DEFAULT_CACHE


def handle_stats():
    return default_cache().stats()


def close_handles():
    """Close every cached handle (worker shutdown, tests)."""
    default_cache().close_all()


def open_fd_count():
    """Descriptors this process holds right now (Linux; None elsewhere)."""
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return None


# ---------------------------------------------------------------------------
# the store
# ---------------------------------------------------------------------------

def _row_tags(raw, owner, org, space):
    tags = []
    if isinstance(raw, list):
        tags = [str(t) for t in raw if isinstance(t, (str, int))]
    elif isinstance(raw, str) and raw:
        tags = [raw]
    for tag in tenant_tags(org, owner, space):
        if tag not in tags:
            tags.append(tag)
    return tags


def _owner_from(row, org):
    """The author a row names, if any: metadata, then a user tag."""
    if not isinstance(row, dict):
        return None
    for key in ("owner", "author", "user"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    meta = row.get("metadata")
    if isinstance(meta, dict):
        for key in ("rebar_user", "owner", "user"):
            value = meta.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    tags = row.get("tags")
    if isinstance(tags, list):
        for tag in tags:
            tag = str(tag)
            if tag.startswith("user:") and len(tag) > 5:
                return tag[5:]
    return None


def _archive_rows(db):
    """(tool, payload) rows from a legacy archive database.

    A read-only connection cannot always see a WAL database, so a copy of the
    database with its -wal/-shm is read instead when that happens. The legacy
    tree is never written to.
    """
    import shutil
    import tempfile

    def read(path):
        conn = sqlite3.connect(path, timeout=5)
        try:
            return conn.execute("SELECT tool, payload FROM archives").fetchall()
        finally:
            conn.close()

    try:
        uri = "file:%s?mode=ro" % db.replace("?", "%3f").replace("#", "%23")
        conn = sqlite3.connect(uri, uri=True, timeout=5)
        try:
            return conn.execute("SELECT tool, payload FROM archives").fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        pass
    tmpdir = tempfile.mkdtemp(prefix=".tenant-read-")
    try:
        copy = os.path.join(tmpdir, "db.sqlite")
        shutil.copy2(db, copy)
        for suffix in ("-wal", "-shm"):
            if os.path.exists(db + suffix):
                shutil.copy2(db + suffix, copy + suffix)
        return read(copy)
    except sqlite3.Error:
        return []
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


class TenantStore:
    """One organisation's ownership-aware store.

    The store is bound to one org: every write stamps it and every read
    filters on it, so a caller that passes another org gets no rows rather
    than another tenant's.
    """

    def __init__(self, data_root, org, cache=None):
        if not valid_org(org):
            raise ValueError("invalid organisation id: %r" % (org,))
        if not os.path.isdir(os.path.join(os.path.abspath(data_root), "orgs",
                                         org)):
            raise FileNotFoundError(
                "no such organisation directory: orgs/%s" % org)
        self.data_root = os.path.abspath(data_root)
        self.org = org
        self.path = tenant_db_path(self.data_root, org)
        self._cache = cache or default_cache()

    # -- plumbing ------------------------------------------------------
    @contextlib.contextmanager
    def _conn(self):
        with self._cache.borrow(self.path) as conn:
            yield conn

    def _check_org(self, org):
        if org is not None and str(org) != self.org:
            raise PermissionError(
                "tenant %s never answers for %s" % (self.org, org))

    def _write(self, conn, sql, args=()):
        for attempt in range(6):
            try:
                return conn.execute(sql, args)
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower() and \
                        "busy" not in str(exc).lower() or attempt == 5:
                    raise
                time.sleep(0.02 * (attempt + 1))

    @staticmethod
    def _entry(row):
        if row is None:
            return None
        return {"id": row[0], "org": row[1], "owner": row[2], "space": row[3],
                "kind": row[4], "key": row[5], "value": row[6],
                "tags": json.loads(row[7] or "[]"), "acl_epoch": row[8],
                "created_at": row[9], "updated_at": row[10]}

    # -- writes --------------------------------------------------------
    def put(self, kind, key, value=None, owner=None, space=None, tags=None,
            org=None, acl_epoch=0):
        self._check_org(org)
        owner = str(owner or self.org)
        space = str(space or space_of(owner, self.org))
        now = time.time()
        raw = json.dumps(value, ensure_ascii=False) if value is not None else None
        row_tags = _row_tags(tags, owner, self.org, space)
        with self._conn() as conn:
            self._write(
                conn,
                "INSERT INTO entries (org, owner, space, kind, key, value,"
                " tags, acl_epoch, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT (org, space, kind, key) DO UPDATE SET"
                " owner=excluded.owner, value=excluded.value,"
                " tags=excluded.tags, acl_epoch=excluded.acl_epoch,"
                " updated_at=excluded.updated_at",
                (self.org, owner, space, str(kind), str(key), raw,
                 json.dumps(row_tags), int(acl_epoch), now, now))
            row = conn.execute(
                "SELECT id, org, owner, space, kind, key, value, tags,"
                " acl_epoch, created_at, updated_at FROM entries"
                " WHERE org=? AND space=? AND kind=? AND key=?",
                (self.org, space, str(kind), str(key))).fetchone()
        return self._entry(row)

    def delete(self, kind, key, space=None, org=None):
        self._check_org(org)
        with self._conn() as conn:
            if space is None:
                cur = self._write(conn, "DELETE FROM entries WHERE org=?"
                                  " AND kind=? AND key=?",
                                  (self.org, str(kind), str(key)))
            else:
                cur = self._write(conn, "DELETE FROM entries WHERE org=?"
                                  " AND space=? AND kind=? AND key=?",
                                  (self.org, str(space), str(kind), str(key)))
            return cur.rowcount

    # -- reads ---------------------------------------------------------
    def get(self, kind, key, space=None, org=None):
        self._check_org(org)
        sql = ("SELECT id, org, owner, space, kind, key, value, tags,"
               " acl_epoch, created_at, updated_at FROM entries"
               " WHERE org=? AND kind=? AND key=?")
        args = [self.org, str(kind), str(key)]
        if space is not None:
            sql += " AND space=?"
            args.append(str(space))
        with self._conn() as conn:
            return self._entry(conn.execute(sql, args).fetchone())

    def query(self, kind=None, owner=None, space=None, org=None, tag=None,
              limit=100, offset=0):
        """Indexed owner/space/org reads for one tenant.

        A different ``org`` is refused, not filtered: the store has no other
        organisation's rows to return, and pretending to search them would
        hide a caller's mistake.
        """
        self._check_org(org)
        sql = ("SELECT id, org, owner, space, kind, key, value, tags,"
               " acl_epoch, created_at, updated_at FROM entries WHERE org=?")
        args = [self.org]
        if kind is not None:
            sql += " AND kind=?"
            args.append(str(kind))
        if owner is not None:
            sql += " AND owner=?"
            args.append(str(owner))
        if space is not None:
            sql += " AND space=?"
            args.append(str(space))
        if tag is not None:
            # exact tag, not a LIKE pattern: % and _ in a tag are literals
            needle = str(tag).replace("\\", "\\\\").replace("%", "\\%") \
                .replace("_", "\\_").replace('"', '\\"')
            sql += " AND tags LIKE ? ESCAPE '\\'"
            args.append('%"{}"%'.format(needle))
        sql += " ORDER BY id LIMIT ? OFFSET ?"
        args += [min(MAX_QUERY_ROWS, max(1, int(limit))), max(0, int(offset))]
        with self._conn() as conn:
            return [self._entry(r) for r in conn.execute(sql, args)]

    def count(self, kind=None, owner=None, space=None, org=None):
        self._check_org(org)
        sql = "SELECT COUNT(*) FROM entries WHERE org=?"
        args = [self.org]
        for column, value in (("kind", kind), ("owner", owner),
                              ("space", space)):
            if value is not None:
                sql += " AND %s=?" % column
                args.append(str(value))
        with self._conn() as conn:
            return conn.execute(sql, args).fetchone()[0]

    def owners(self, kind=None):
        sql = ("SELECT owner, space, COUNT(*) FROM entries WHERE org=?")
        args = [self.org]
        if kind is not None:
            sql += " AND kind=?"
            args.append(str(kind))
        sql += " GROUP BY owner, space ORDER BY owner, space"
        with self._conn() as conn:
            return [{"owner": r[0], "space": r[1], "count": r[2]}
                    for r in conn.execute(sql, args)]

    def spaces(self):
        with self._conn() as conn:
            return [r[0] for r in conn.execute(
                "SELECT DISTINCT space FROM entries WHERE org=? ORDER BY space",
                (self.org,))]

    def meta(self, key=None):
        with self._conn() as conn:
            if key is not None:
                row = conn.execute("SELECT value FROM tenant_meta WHERE key=?",
                                   (str(key),)).fetchone()
                return None if row is None else row[0]
            return {r[0]: r[1] for r in conn.execute(
                "SELECT key, value FROM tenant_meta")}

    def set_meta(self, key, value):
        with self._conn() as conn:
            self._write(conn, "INSERT INTO tenant_meta (key, value) VALUES"
                        " (?,?) ON CONFLICT (key) DO UPDATE SET"
                        " value=excluded.value", (str(key), str(value)))

    def stats(self):
        with self._conn() as conn:
            size = conn.execute("PRAGMA page_count").fetchone()[0] * \
                conn.execute("PRAGMA page_size").fetchone()[0]
        return {"org": self.org, "path": self.path,
                "entries": self.count(), "owners": len(self.owners()),
                "spaces": self.spaces(), "bytes": size,
                "handles": self._cache.stats()}

    # -- migration from the legacy workspace ---------------------------
    def mirror_workspace(self, workspace_dir=None):
        """Backfill ownership from a legacy org workspace into this tenant.

        Sources, in order: a record's own owner fields/tags, the journal row
        that recorded the same record id, then the organisation. The mirror is
        idempotent (the unique key is tool + record id), so running it again
        after a partial migration only updates rows.
        """
        workspace = workspace_dir or legacy_workspace_dir(self.data_root,
                                                         self.org)
        report = {"workspace": workspace, "records": 0, "memory": 0,
                  "owners": {}, "memory_owners": {}, "unknown": 0,
                  "sources": []}
        if not os.path.isdir(workspace):
            report["sources"].append("none")
            return report

        journal_owner = {}
        try:
            names = sorted(os.listdir(workspace))
        except OSError:
            names = []
        for name in names:
            if not name.startswith("journal_"):
                continue
            path = os.path.join(workspace, name)
            try:
                with open(path, encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(row, dict):
                            continue
                        owner = _owner_from(row, self.org)
                        rid = row.get("id") or row.get("record_id")
                        if owner and rid is not None:
                            journal_owner[str(rid)] = owner
            except OSError:
                continue
            report["sources"].append(name)

        db = os.path.join(workspace, "rebar.db")
        if os.path.exists(db):
            rows = _archive_rows(db)
            for tool, payload in rows:
                try:
                    items = json.loads(payload)
                except (TypeError, ValueError):
                    continue
                if not isinstance(items, list):
                    continue
                for index, item in enumerate(items):
                    owner = _owner_from(item, self.org) \
                        or journal_owner.get(str((item or {}).get("id")))
                    if owner is None:
                        owner = self.org
                        report["unknown"] += 1
                    rid = (item or {}).get("id") if isinstance(item, dict) else None
                    key = "%s:%s" % (tool, rid if rid is not None else index)
                    tags = (item.get("tags") if isinstance(item, dict) else None)
                    self.put("record", key, value=item, owner=owner,
                             tags=tags or [], org=self.org)
                    report["records"] += 1
                    report["owners"][owner] = report["owners"].get(owner, 0) + 1
            report["sources"].append("rebar.db")

        imprint = os.path.join(workspace, "imprint.json")
        if os.path.exists(imprint):
            try:
                with open(imprint, encoding="utf-8") as fh:
                    doc = json.load(fh)
                entries = doc.get("entries") if isinstance(doc, dict) else None
            except (OSError, ValueError):
                entries = None
            for index, entry in enumerate(entries or []):
                if not isinstance(entry, dict):
                    continue
                owner = _owner_from(entry, self.org) or self.org
                digest = hashlib.sha256(
                    json.dumps(entry, sort_keys=True,
                               ensure_ascii=False).encode()).hexdigest()[:16]
                self.put("memory", "imprint:%s" % digest, value=entry,
                         owner=owner, tags=entry.get("tags") or [],
                         org=self.org)
                report["memory"] += 1
                report["memory_owners"][owner] = \
                    report["memory_owners"].get(owner, 0) + 1
            report["sources"].append("imprint.json")

        self.set_meta("mirror", json.dumps(
            {"workspace": workspace, "records": report["records"],
             "memory": report["memory"], "unknown": report["unknown"],
             "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
            sort_keys=True))
        return report


def open_tenant(data_root, org, cache=None):
    return TenantStore(data_root, org, cache=cache)
