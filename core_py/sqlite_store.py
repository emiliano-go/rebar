"""SQLite WAL storage backend for rebar archives.

The only storage backend: each user's archives live in <data_dir>/rebar.db
with WAL mode enabled so readers never block writers and writes are atomic
and durable. REBAR_STORAGE=json is refused; the JSON archives are migrated by
tool_system/migrate_to_sqlite.py.
"""
import collections
import json
import os
import sqlite3
import threading
import time

_THREAD_LOCAL = threading.local()

#: One cached connection per workspace is a file descriptor (three with WAL:
#: the database, the -wal and the -shm). An organisation-wide scan touches
#: every member workspace, so an unbounded cache turns a 400-member org into
#: 1,204 open descriptors and can exhaust a process limit. The cache is a
#: small LRU instead: the hot workspace stays open, the rest are closed.
_DEFAULT_HANDLES = 16


def _max_handles():
    try:
        return max(1, int(os.environ.get("REBAR_DB_HANDLES",
                                        _DEFAULT_HANDLES)))
    except (TypeError, ValueError):
        return _DEFAULT_HANDLES


def cached_handles():
    """How many SQLite connections this thread currently keeps open."""
    return len(getattr(_THREAD_LOCAL, "conns", {}) or {})


def close_cached():
    """Close this thread's cached connections (tests, worker shutdown)."""
    conns = getattr(_THREAD_LOCAL, "conns", None) or {}
    for conn, _ino in list(conns.values()):
        try:
            conn.close()
        except sqlite3.Error:
            pass
    conns.clear()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS archives (
    tool TEXT PRIMARY KEY,
    version INTEGER NOT NULL DEFAULT 1,
    payload TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS record_acl (
    tool TEXT NOT NULL,
    record_id TEXT NOT NULL,
    owner TEXT NOT NULL DEFAULT '',
    tenant TEXT NOT NULL DEFAULT '',
    space TEXT NOT NULL DEFAULT '',
    acl TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (tool, record_id)
);
CREATE INDEX IF NOT EXISTS record_acl_space ON record_acl (tool, space);
"""


MIGRATION_COMMAND = "python tool_system/migrate_to_sqlite.py --data-root <tool_data>"


def storage_mode() -> str:
    """Return the active storage backend. SQLite is the only one."""
    mode = (os.environ.get("REBAR_STORAGE") or "sqlite").strip().lower()
    if mode in ("", "sqlite"):
        return "sqlite"
    if mode == "json":
        raise RuntimeError(
            "rebar: REBAR_STORAGE=json is no longer supported: SQLite is the "
            "only storage backend. Migrate the JSON archives first: %s"
            % MIGRATION_COMMAND)
    raise RuntimeError(
        "rebar: unknown REBAR_STORAGE=%r: SQLite is the only storage backend "
        "(unset it, or set REBAR_STORAGE=sqlite)" % mode)


def db_path(data_dir: str) -> str:
    return os.path.join(os.path.abspath(data_dir), "rebar.db")


def _retry_locked(conn, sql, timeout=5.0):
    """Run one pragma/DDL statement, retrying while SQLite reports a lock.

    `PRAGMA journal_mode=WAL` needs a brief exclusive lock to switch a fresh
    database, and SQLite can return SQLITE_BUSY for it WITHOUT consulting the
    busy handler (two connections both trying the switch would otherwise wait
    on each other forever). busy_timeout alone therefore is not enough: the
    losing opener has to retry the statement itself.
    """
    deadline = time.monotonic() + timeout
    delay = 0.01
    while True:
        try:
            return conn.execute(sql)
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if ("locked" not in msg and "busy" not in msg) \
                    or time.monotonic() >= deadline:
                raise
        time.sleep(delay)
        delay = min(delay * 2, 0.2)


def _connect(data_dir: str) -> sqlite3.Connection:
    # The cache key is the real directory: two spellings of the same workspace
    # (a symlink and its target, a relative and an absolute path) must share
    # one handle, or the bound below counts the same database twice.
    abs_dir = os.path.realpath(os.path.abspath(data_dir))
    path = os.path.join(abs_dir, "rebar.db")
    conns = getattr(_THREAD_LOCAL, "conns", None)
    if conns is None:
        conns = _THREAD_LOCAL.conns = collections.OrderedDict()

    cached = conns.get(abs_dir)
    if cached is not None:
        conn, cached_ino = cached
        try:
            st = os.stat(path)
            if st.st_ino == cached_ino:
                conns.move_to_end(abs_dir)
                return conn
        except OSError:
            pass
        try:
            conn.close()
        except sqlite3.Error:
            pass
        conns.pop(abs_dir, None)

    os.makedirs(abs_dir, exist_ok=True)
    existed = os.path.exists(path)
    conn = sqlite3.connect(path, timeout=5.0, isolation_level=None)
    # busy_timeout first, then retry the WAL switch: two processes opening
    # the same brand-new database both need the exclusive lock that the
    # journal-mode change takes, and SQLite may fail one with "database is
    # locked" without ever running the busy handler.
    conn.execute("PRAGMA busy_timeout=5000;")
    _retry_locked(conn, "PRAGMA journal_mode=WAL;")
    _retry_locked(conn, "PRAGMA synchronous=NORMAL;")
    # idempotent schema: every statement is IF NOT EXISTS and each one is
    # retried, so a concurrent first opener never fails on the other's DDL
    for stmt in [s.strip() for s in _SCHEMA.split(";") if s.strip()]:
        _retry_locked(conn, stmt + ";")
    if not existed:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    ino = os.stat(path).st_ino
    conns[abs_dir] = (conn, ino)
    conns.move_to_end(abs_dir)
    while len(conns) > _max_handles():
        _old_dir, (old_conn, _old_ino) = conns.popitem(last=False)
        try:
            old_conn.close()
        except sqlite3.Error:
            pass
    return conn


def get_version(data_dir: str, tool: str):
    """Return current integer version for `tool`, or None if absent."""
    conn = _connect(data_dir)
    row = conn.execute(
        "SELECT version FROM archives WHERE tool = ?", (tool,)
    ).fetchone()
    return int(row[0]) if row is not None else None


def load_records(data_dir: str, tool: str, keep_ids=None, indexed_ids=None):
    """Return (version, records_list) for `tool`, or None if absent.

    `keep_ids` is the retrieval prefilter: when it is a set of record ids,
    only those rows are returned.  The ACL decision is made before this call
    (from the record_acl index), so a caller that ranks records never sees
    one it may not read - filtering after ranking is the bug this prevents.
    `indexed_ids` is the set the index knows about: a row absent from it was
    written by an older process in a rolling upgrade and is kept, because the
    conservative default for an unindexed legacy row is the workspace
    isolation it had, not silent loss.
    """
    conn = _connect(data_dir)
    row = conn.execute(
        "SELECT version, payload FROM archives WHERE tool = ?", (tool,)
    ).fetchone()
    if row is None:
        return None
    ver, payload = int(row[0]), row[1]
    records = json.loads(payload)
    if not isinstance(records, list):
        return (ver, [])
    if keep_ids is not None:
        kept = {str(i) for i in keep_ids}
        known = None if indexed_ids is None else {str(i) for i in indexed_ids}
        records = [r for r in records
                   if isinstance(r, dict)
                   and (str(r.get("id") or "") in kept
                        or (known is not None
                            and str(r.get("id") or "") not in known))]
    return (ver, records)


def list_archives(data_dir: str):
    """Tool names with a stored archive, sorted.

    The store is the index now: callers that used to list <tool>.json files
    (the report layer) ask it which archives exist instead of guessing from
    the directory.
    """
    conn = _connect(data_dir)
    return [row[0] for row in
            conn.execute("SELECT tool FROM archives ORDER BY tool")]


def save_records(data_dir: str, tool: str, records: list,
                 acl_rows=None) -> int:
    """Atomically upsert `records` for `tool` and return the new version.

    `acl_rows` (when given) replaces this tool's rows in the ACL index in the
    same transaction as the archive write, so the index can never describe an
    older version of the archive.  Each row is {record_id, owner, tenant,
    space, acl}; the ACL itself is a JSON string.
    """
    conn = _connect(data_dir)
    payload = json.dumps(records, ensure_ascii=False)
    now = time.time()
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(
            "INSERT INTO archives (tool, version, payload, updated_at) "
            "VALUES (?, 1, ?, ?) "
            "ON CONFLICT(tool) DO UPDATE SET "
            "version = archives.version + 1, "
            "payload = excluded.payload, "
            "updated_at = excluded.updated_at",
            (tool, payload, now),
        )
        if acl_rows is not None:
            conn.execute("DELETE FROM record_acl WHERE tool = ?", (tool,))
            conn.executemany(
                "INSERT INTO record_acl "
                "(tool, record_id, owner, tenant, space, acl) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(tool, str(r.get("record_id") or ""),
                  str(r.get("owner") or ""), str(r.get("tenant") or ""),
                  str(r.get("space") or ""), str(r.get("acl") or "[]"))
                 for r in acl_rows if isinstance(r, dict)])
        row = conn.execute(
            "SELECT version FROM archives WHERE tool = ?", (tool,)
        ).fetchone()
        conn.execute("COMMIT")
        return int(row[0])
    except BaseException:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise


def acl_rows(data_dir: str, tool=None):
    """The ACL index rows for one tool (or every tool), as plain dicts."""
    conn = _connect(data_dir)
    if tool is None:
        cur = conn.execute(
            "SELECT tool, record_id, owner, tenant, space, acl "
            "FROM record_acl ORDER BY tool, record_id")
    else:
        cur = conn.execute(
            "SELECT tool, record_id, owner, tenant, space, acl "
            "FROM record_acl WHERE tool = ? ORDER BY record_id", (tool,))
    keys = ("tool", "record_id", "owner", "tenant", "space", "acl")
    return [dict(zip(keys, row)) for row in cur]
