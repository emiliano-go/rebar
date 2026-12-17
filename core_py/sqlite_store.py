"""SQLite WAL storage backend for rebar archives.

Activated when REBAR_STORAGE=sqlite (default: "json"). Stores each user's
archives in <data_dir>/rebar.db with WAL mode enabled so readers never block
writers and writes are atomic and durable.
"""
import json
import os
import sqlite3
import threading
import time

_THREAD_LOCAL = threading.local()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS archives (
    tool TEXT PRIMARY KEY,
    version INTEGER NOT NULL DEFAULT 1,
    payload TEXT NOT NULL,
    updated_at REAL NOT NULL
);
"""


def storage_mode() -> str:
    """Return active storage backend ('json' or 'sqlite')."""
    mode = (os.environ.get("REBAR_STORAGE") or "json").strip().lower()
    return "sqlite" if mode == "sqlite" else "json"


def db_path(data_dir: str) -> str:
    return os.path.join(os.path.abspath(data_dir), "rebar.db")


def _connect(data_dir: str) -> sqlite3.Connection:
    abs_dir = os.path.abspath(data_dir)
    path = os.path.join(abs_dir, "rebar.db")
    conns = getattr(_THREAD_LOCAL, "conns", None)
    if conns is None:
        conns = _THREAD_LOCAL.conns = {}

    cached = conns.get(abs_dir)
    if cached is not None:
        conn, cached_ino = cached
        try:
            st = os.stat(path)
            if st.st_ino == cached_ino:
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
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute(_SCHEMA)
    if not existed:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    ino = os.stat(path).st_ino
    conns[abs_dir] = (conn, ino)
    return conn


def get_version(data_dir: str, tool: str):
    """Return current integer version for `tool`, or None if absent."""
    conn = _connect(data_dir)
    row = conn.execute(
        "SELECT version FROM archives WHERE tool = ?", (tool,)
    ).fetchone()
    return int(row[0]) if row is not None else None


def load_records(data_dir: str, tool: str):
    """Return (version, records_list) for `tool`, or None if absent."""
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
    return (ver, records)


def save_records(data_dir: str, tool: str, records: list) -> int:
    """Atomically upsert `records` for `tool` and return the new version."""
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
