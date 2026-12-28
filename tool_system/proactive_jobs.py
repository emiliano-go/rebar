"""Durable execution plane for proactive work.

The proactive system used to keep every queue, lease and retry decision in two
JSON files guarded by a whole-tick flock.  That is safe on one host while the
tick is alive and wrong the moment it is not: a worker killed between "claimed"
and "saved" leaves ``_running`` behind (a stuck lease), and two hosts that both
read the same due task both run it (duplicate side effects).

This module is the durable half, in the shape the owner approved:

* a SQLite (WAL) ``jobs`` table keyed by an idempotency key, so enqueueing the
  same unit of work twice is one row;
* leases with a monotonic fencing token per claim.  Every completion, failure
  and side-effect record is conditional on the token it was claimed with, so a
  worker whose lease expired can never write over the worker that replaced it;
* expiry recovery: an expired lease is requeued (or dead-lettered once its
  attempts are spent), which is how a crashed worker's work is picked up;
* retry with exponential backoff and a dead-letter state;
* approval objects, so an approval is a durable row with a decision rather
  than a boolean that a concurrent save can overwrite;
* a transactional outbox: a job transition and the notification it implies
  commit together, and delivery retries independently;
* an effect ledger for side effects that must not be applied twice;
* a tenant column on every row plus per-tenant quotas, so one user's or
  organisation's work cannot starve another's.

The JSON store in :mod:`proactive` stays the API/UX projection.  This store is
the authority for what has run, what is running, and what may still run.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import contextlib
import json
import os
import random
import sqlite3
import threading
import time
import uuid

SCHEMA_VERSION = 1
DB_NAME = "proactive_jobs.db"

PENDING = "pending"
LEASED = "leased"
AWAITING_APPROVAL = "awaiting_approval"
SUCCEEDED = "succeeded"
FAILED = "failed"
DEAD = "dead"
CANCELLED = "cancelled"

ACTIVE_STATES = (PENDING, LEASED, AWAITING_APPROVAL)
TERMINAL_STATES = (SUCCEEDED, FAILED, DEAD, CANCELLED)

APPROVAL_PENDING = "pending"
APPROVAL_APPROVED = "approved"
APPROVAL_DENIED = "denied"
APPROVAL_CANCELLED = "cancelled"

OUTBOX_PENDING = "pending"
OUTBOX_DELIVERING = "delivering"
OUTBOX_DELIVERED = "delivered"
OUTBOX_DEAD = "dead"

EFFECT_INTENT = "intent"
EFFECT_APPLIED = "applied"

DEFAULT_QUOTAS = {
    "max_active_jobs": 500,
    "max_outbox": 2000,
    "max_active_leases": 16,
}


class JobStoreError(RuntimeError):
    """The durable store could not be opened, read or written."""


class QuotaExceeded(JobStoreError):
    """A tenant's configured bound on active work was reached."""


def _iso(ts):
    if ts is None:
        return None
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(float(ts))) + "Z"
    except (TypeError, ValueError, OverflowError):
        return None


def _loads(raw, default=None):
    if raw is None:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def _dumps(value):
    return json.dumps(value, sort_keys=True, default=str)


def _now(now):
    if now is None:
        return time.time()
    # Callers in proactive pass aware datetimes; the store compares epoch
    # seconds so a lease is one number regardless of the caller's zone.
    if hasattr(now, "timestamp"):
        return float(now.timestamp())
    return float(now)


class DurableJobStore:
    """One SQLite database of jobs, leases, approvals and outbox rows.

    A store is tenant-scoped for convenience, but every row carries its tenant
    and every query filters on it.  The connection is shared by threads and
    protected by a re-entrant lock; separate processes open their own store and
    coordinate through SQLite's WAL and ``BEGIN IMMEDIATE``.
    """

    def __init__(self, path, tenant="default", *, quotas=None,
                 lease_seconds=60.0, max_attempts=5, base_backoff=5.0,
                 max_backoff=300.0, jitter=0.2, clock=time.time):
        self.path = os.path.abspath(path)
        self.tenant = str(tenant or "default")
        self.quotas = dict(DEFAULT_QUOTAS)
        if quotas:
            self.quotas.update({k: int(v) for k, v in quotas.items()
                                if v is not None})
        self.lease_seconds = float(lease_seconds)
        self.max_attempts = max(1, int(max_attempts))
        self.base_backoff = max(0.0, float(base_backoff))
        self.max_backoff = max(self.base_backoff, float(max_backoff))
        self.jitter = max(0.0, float(jitter))
        self.clock = clock
        self._lock = threading.RLock()
        self._closed = False
        self._conn = self._open()
        try:
            self._migrate()
        except BaseException:
            self._conn.close()
            self._closed = True
            raise

    # -- connection --------------------------------------------------------
    def _open(self):
        try:
            parent = os.path.dirname(self.path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            conn = sqlite3.connect(self.path, timeout=30.0,
                                   isolation_level=None,
                                   check_same_thread=False)
        except (OSError, sqlite3.Error) as exc:
            raise JobStoreError("cannot open job store %s: %s"
                                % (self.path, exc)) from exc
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            # A committed job transition must survive a power loss, not only a
            # process kill: the outbox promise depends on it.
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=10000")
        except sqlite3.Error as exc:
            conn.close()
            raise JobStoreError("cannot configure job store: %s" % exc) from exc
        return conn

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()

    @property
    def closed(self):
        return self._closed

    @contextlib.contextmanager
    def _tx(self):
        with self._lock:
            if self._closed:
                raise JobStoreError("job store is closed")
            try:
                self._conn.execute("BEGIN IMMEDIATE")
            except sqlite3.Error as exc:
                raise JobStoreError("cannot begin transaction: %s" % exc) from exc
            try:
                yield self._conn
            except BaseException:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            else:
                try:
                    self._conn.execute("COMMIT")
                except sqlite3.Error as exc:
                    try:
                        self._conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                    raise JobStoreError("cannot commit transaction: %s"
                                        % exc) from exc

    def _migrate(self):
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    subject TEXT NOT NULL DEFAULT '',
                    dedupe_key TEXT NOT NULL,
                    payload TEXT NOT NULL DEFAULT '{}',
                    state TEXT NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 5,
                    available_at REAL NOT NULL,
                    lease_owner TEXT,
                    lease_token TEXT,
                    fence INTEGER NOT NULL DEFAULT 0,
                    lease_expires_at REAL,
                    approval_id INTEGER,
                    entity_version INTEGER NOT NULL DEFAULT 0,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    result TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    completed_at REAL,
                    applied_at REAL,
                    UNIQUE (tenant, dedupe_key)
                );
                CREATE INDEX IF NOT EXISTS jobs_claim
                    ON jobs (tenant, state, available_at, priority DESC, id);
                CREATE INDEX IF NOT EXISTS jobs_lease
                    ON jobs (state, lease_expires_at);
                CREATE INDEX IF NOT EXISTS jobs_subject
                    ON jobs (tenant, subject, state);
                CREATE INDEX IF NOT EXISTS jobs_terminal
                    ON jobs (state, completed_at);
                CREATE TABLE IF NOT EXISTS approvals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant TEXT NOT NULL,
                    job_id INTEGER,
                    subject TEXT NOT NULL DEFAULT '',
                    dedupe_key TEXT NOT NULL,
                    status TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    detail TEXT NOT NULL DEFAULT '',
                    payload TEXT NOT NULL DEFAULT '{}',
                    requested_at REAL NOT NULL,
                    decided_at REAL,
                    decided_by TEXT,
                    reason TEXT,
                    version INTEGER NOT NULL DEFAULT 1,
                    UNIQUE (tenant, dedupe_key)
                );
                CREATE INDEX IF NOT EXISTS approvals_pending
                    ON approvals (tenant, status, id);
                CREATE TABLE IF NOT EXISTS outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    dedupe_key TEXT NOT NULL,
                    payload TEXT NOT NULL DEFAULT '{}',
                    state TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    available_at REAL NOT NULL,
                    lease_owner TEXT,
                    lease_token TEXT,
                    lease_expires_at REAL,
                    created_at REAL NOT NULL,
                    delivered_at REAL,
                    last_error TEXT,
                    UNIQUE (tenant, dedupe_key)
                );
                CREATE INDEX IF NOT EXISTS outbox_due
                    ON outbox (state, available_at, id);
                CREATE TABLE IF NOT EXISTS effects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant TEXT NOT NULL,
                    job_id INTEGER,
                    effect_key TEXT NOT NULL,
                    state TEXT NOT NULL,
                    fence INTEGER NOT NULL DEFAULT 0,
                    detail TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE (tenant, effect_key)
                );
                CREATE TABLE IF NOT EXISTS counters (
                    tenant TEXT NOT NULL,
                    name TEXT NOT NULL,
                    value INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (tenant, name)
                );
                """
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema', ?)",
                (str(SCHEMA_VERSION),))

    # -- small helpers -----------------------------------------------------
    def _bump(self, conn, name, amount=1):
        conn.execute(
            "INSERT INTO counters (tenant, name, value) VALUES (?, ?, ?) "
            "ON CONFLICT(tenant, name) DO UPDATE SET value = value + ?",
            (self.tenant, name, int(amount), int(amount)))

    def _job_row(self, conn, job_id):
        row = conn.execute("SELECT * FROM jobs WHERE id = ? AND tenant = ?",
                           (int(job_id), self.tenant)).fetchone()
        return self._job_dict(row) if row else None

    @staticmethod
    def _job_dict(row):
        out = dict(row)
        out["payload"] = _loads(out.get("payload"), {})
        out["result"] = _loads(out.get("result"))
        out["iso"] = {"available_at": _iso(out.get("available_at")),
                      "lease_expires_at": _iso(out.get("lease_expires_at")),
                      "created_at": _iso(out.get("created_at")),
                      "completed_at": _iso(out.get("completed_at"))}
        return out

    @staticmethod
    def _approval_dict(row):
        out = dict(row)
        out["payload"] = _loads(out.get("payload"), {})
        return out

    @staticmethod
    def _outbox_dict(row):
        out = dict(row)
        out["payload"] = _loads(out.get("payload"), {})
        return out

    def _quota(self, quotas, name):
        value = ((quotas or {}).get(name)
                 if isinstance(quotas, dict) else None)
        if value is None:
            value = self.quotas.get(name)
        if value is None:
            return None
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return None

    def _count_active(self, conn, tenant=None):
        tenant = self.tenant if tenant is None else tenant
        row = conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE tenant = ? AND state IN (?, ?, ?)",
            (tenant,) + ACTIVE_STATES).fetchone()
        return int(row[0] if row else 0)

    def _count_outbox(self, conn):
        row = conn.execute(
            "SELECT COUNT(*) FROM outbox WHERE tenant = ? AND state IN (?, ?)",
            (self.tenant, OUTBOX_PENDING, OUTBOX_DELIVERING)).fetchone()
        return int(row[0] if row else 0)

    # -- jobs --------------------------------------------------------------
    def enqueue(self, kind, dedupe_key, payload=None, *, subject="",
                priority=0, available_at=None, max_attempts=None,
                entity_version=0, quotas=None, bypass_quota=False, now=None):
        """Insert one unit of work, or return the row the key already names.

        Returns ``{"job": row, "created": bool}``.  The unique
        ``(tenant, dedupe_key)`` constraint is what makes two concurrent
        callers - two ticks, a tick and a manual run - converge on one row.
        """
        if not dedupe_key:
            raise ValueError("dedupe_key is required")
        now = _now(now)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE tenant = ? AND dedupe_key = ?",
                (self.tenant, str(dedupe_key))).fetchone()
            if row is not None:
                return {"job": self._job_dict(row), "created": False}
            if not bypass_quota:
                cap = self._quota(quotas, "max_active_jobs")
                if cap is not None and self._count_active(conn) >= cap:
                    raise QuotaExceeded(
                        "tenant %s has %d active jobs (cap %d)"
                        % (self.tenant, self._count_active(conn), cap))
            attempts = max(1, int(max_attempts or self.max_attempts))
            cur = conn.execute(
                "INSERT INTO jobs (tenant, kind, subject, dedupe_key, payload,"
                " state, priority, max_attempts, available_at, entity_version,"
                " created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (self.tenant, str(kind), str(subject or ""), str(dedupe_key),
                 _dumps(payload or {}), PENDING, int(priority), attempts,
                 now if available_at is None else float(available_at),
                 int(entity_version), now, now))
            self._bump(conn, "enqueued")
            return {"job": self._job_row(conn, cur.lastrowid), "created": True}

    def get_job(self, job_id):
        with self._lock:
            return self._job_row(self._conn, job_id)

    def get_by_key(self, dedupe_key):
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE tenant = ? AND dedupe_key = ?",
                (self.tenant, str(dedupe_key))).fetchone()
            return self._job_dict(row) if row else None

    def list_jobs(self, state=None, *, subject=None, limit=100,
                  include_terminal=True):
        sql = "SELECT * FROM jobs WHERE tenant = ?"
        params = [self.tenant]
        if state:
            states = (state,) if isinstance(state, str) else tuple(state)
            sql += " AND state IN (%s)" % ",".join("?" for _ in states)
            params.extend(states)
        elif not include_terminal:
            sql += " AND state IN (?, ?, ?)"
            params.extend(ACTIVE_STATES)
        if subject:
            sql += " AND subject = ?"
            params.append(str(subject))
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._lock:
            return [self._job_dict(r)
                    for r in self._conn.execute(sql, params).fetchall()]

    def claim(self, owner, limit=1, *, lease_seconds=None, kinds=None,
              job_id=None, now=None, bypass_quota=False, quotas=None):
        """Lease up to ``limit`` due jobs for ``owner``.

        Each claim increments the job's fence in the same transaction that
        records the new token and expiry.  A worker that later presents an
        older token is rejected by every conditional update.
        """
        now = _now(now)
        owner = str(owner or "worker-%s" % uuid.uuid4().hex[:8])
        ttl = self.lease_seconds if lease_seconds is None else float(lease_seconds)
        sql = ("SELECT * FROM jobs WHERE tenant = ? AND state = ?"
               " AND available_at <= ? AND cancel_requested = 0")
        params = [self.tenant, PENDING, now]
        if job_id is not None:
            sql += " AND id = ?"
            params.append(int(job_id))
        if kinds:
            items = (kinds,) if isinstance(kinds, str) else tuple(kinds)
            sql += " AND kind IN (%s)" % ",".join("?" for _ in items)
            params.extend(items)
        sql += " ORDER BY priority DESC, id LIMIT ?"
        params.append(max(1, int(limit)))
        claimed = []
        with self._tx() as conn:
            rows = conn.execute(sql, params).fetchall()
            if rows and not bypass_quota:
                cap = self._quota(quotas, "max_active_leases")
                held = conn.execute(
                    "SELECT COUNT(*) FROM jobs WHERE tenant = ? AND state = ?",
                    (self.tenant, LEASED)).fetchone()[0]
                if cap is not None and int(held) >= cap:
                    return []
            for row in rows:
                token = uuid.uuid4().hex
                fence = int(row["fence"]) + 1
                cur = conn.execute(
                    "UPDATE jobs SET state = ?, lease_owner = ?,"
                    " lease_token = ?, fence = ?, lease_expires_at = ?,"
                    " attempts = attempts + 1, updated_at = ?"
                    " WHERE id = ? AND tenant = ? AND state = ?",
                    (LEASED, owner, token, fence, now + ttl, now, row["id"],
                     self.tenant, PENDING))
                if cur.rowcount:
                    claimed.append(self._job_row(conn, row["id"]))
            if claimed:
                self._bump(conn, "claimed", len(claimed))
        return claimed

    def heartbeat(self, job_id, lease_token, fence, *, extend=None, now=None):
        now = _now(now)
        extend = self.lease_seconds if extend is None else float(extend)
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE jobs SET lease_expires_at = ?, updated_at = ?"
                " WHERE id = ? AND tenant = ? AND lease_token = ? AND fence = ?"
                " AND state = ?",
                (now + extend, now, int(job_id), self.tenant,
                 str(lease_token), int(fence), LEASED))
            return bool(cur.rowcount)

    def complete(self, job_id, lease_token, fence, result=None, *,
                 outbox=(), now=None):
        """Commit a run's result if the caller still owns the lease.

        The fence guard is the point: a worker that was reclaimed while it
        ran gets ``{"ok": False, "reason": "stale_lease"}`` and its result is
        discarded instead of overwriting the new owner's.
        """
        now = _now(now)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE id = ? AND tenant = ?",
                (int(job_id), self.tenant)).fetchone()
            if row is None:
                return {"ok": False, "reason": "missing"}
            if int(row["fence"]) != int(fence) \
                    or row["lease_token"] != str(lease_token) \
                    or row["state"] != LEASED:
                self._bump(conn, "stale_completions")
                return {"ok": False, "reason": "stale_lease",
                        "job": self._job_dict(row)}
            if int(row["cancel_requested"]):
                conn.execute(
                    "UPDATE jobs SET state = ?, lease_owner = NULL,"
                    " lease_token = NULL, lease_expires_at = NULL,"
                    " completed_at = ?, updated_at = ? WHERE id = ?",
                    (CANCELLED, now, now, int(job_id)))
                self._bump(conn, "cancelled")
                return {"ok": False, "reason": "cancelled",
                        "job": self._job_row(conn, job_id)}
            conn.execute(
                "UPDATE jobs SET state = ?, result = ?, lease_owner = NULL,"
                " lease_token = NULL, lease_expires_at = NULL,"
                " completed_at = ?, updated_at = ? WHERE id = ?",
                (SUCCEEDED, _dumps(result) if result is not None else None,
                 now, now, int(job_id)))
            for event in outbox or ():
                self._insert_outbox(conn, event, now=now)
            self._bump(conn, "succeeded")
            return {"ok": True, "job": self._job_row(conn, job_id)}

    def fail(self, job_id, lease_token, fence, error, *, retryable=True,
             outbox=(), now=None):
        """Record a failed attempt; retry with backoff or dead-letter it."""
        now = _now(now)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE id = ? AND tenant = ?",
                (int(job_id), self.tenant)).fetchone()
            if row is None:
                return {"ok": False, "reason": "missing"}
            if int(row["fence"]) != int(fence) \
                    or row["lease_token"] != str(lease_token) \
                    or row["state"] != LEASED:
                self._bump(conn, "stale_completions")
                return {"ok": False, "reason": "stale_lease"}
            attempts = int(row["attempts"])
            if int(row["cancel_requested"]):
                state = CANCELLED
                available_at = now
            elif retryable and attempts < int(row["max_attempts"]):
                state = PENDING
                delay = min(self.base_backoff * (2 ** max(attempts - 1, 0)),
                            self.max_backoff)
                if self.jitter:
                    delay *= 1.0 + random.uniform(-self.jitter, self.jitter)
                available_at = now + max(0.0, delay)
            else:
                state = DEAD
                available_at = now
            conn.execute(
                "UPDATE jobs SET state = ?, available_at = ?,"
                " lease_owner = NULL, lease_token = NULL,"
                " lease_expires_at = NULL, last_error = ?,"
                " completed_at = ?, updated_at = ? WHERE id = ?",
                (state, available_at, str(error)[:2000],
                 now if state in TERMINAL_STATES else None, now, int(job_id)))
            for event in outbox or ():
                self._insert_outbox(conn, event, now=now)
            self._bump(conn, "failed")
            if state == DEAD:
                self._bump(conn, "dead")
            return {"ok": True, "state": state,
                    "job": self._job_row(conn, job_id)}

    def retry_now(self, job_id, *, now=None):
        """Make a backoff-waiting job due now (used by approvals/tests)."""
        now = _now(now)
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE jobs SET available_at = ?, updated_at = ?"
                " WHERE id = ? AND tenant = ? AND state = ?",
                (now, now, int(job_id), self.tenant, PENDING))
            return bool(cur.rowcount)

    def reopen(self, job_id, *, now=None):
        """Give a terminal job another attempt under the same idempotency key.

        A proactive schedule that failed its allowed attempts is still due;
        minting a new key for it would lose the "this unit already ran" fact
        that prevents a duplicate. Reopening keeps the key and the row, and
        the next claim takes a higher fence.
        """
        now = _now(now)
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE jobs SET state = ?, attempts = 0, available_at = ?,"
                " lease_owner = NULL, lease_token = NULL,"
                " lease_expires_at = NULL, completed_at = NULL,"
                " cancel_requested = 0, last_error = NULL, updated_at = ?"
                " WHERE id = ? AND tenant = ? AND state IN (?, ?, ?)",
                (PENDING, now, now, int(job_id), self.tenant, DEAD, FAILED,
                 CANCELLED))
            if cur.rowcount:
                self._bump(conn, "reopened")
            return self._job_row(conn, job_id)

    def recover_expired(self, *, now=None, tenant=None):
        """Requeue or dead-letter jobs whose lease outlived its worker.

        This is the crash-recovery path: the dead worker holds nothing the
        kernel will release for us in SQLite, so expiry is the liveness proof.
        A recovered job keeps its fence history; the next claim increments it.
        """
        now = _now(now)
        tenant = self.tenant if tenant is None else tenant
        recovered = []
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE tenant = ? AND state = ?"
                " AND lease_expires_at IS NOT NULL AND lease_expires_at <= ?",
                (tenant, LEASED, now)).fetchall()
            for row in rows:
                if int(row["cancel_requested"]):
                    state = CANCELLED
                elif int(row["attempts"]) >= int(row["max_attempts"]):
                    state = DEAD
                else:
                    state = PENDING
                conn.execute(
                    "UPDATE jobs SET state = ?, available_at = ?,"
                    " lease_owner = NULL, lease_token = NULL,"
                    " lease_expires_at = NULL,"
                    " last_error = COALESCE(last_error, 'lease expired'),"
                    " completed_at = ?, updated_at = ? WHERE id = ?",
                    (state, now, now if state in TERMINAL_STATES else None,
                     now, row["id"]))
                if state == DEAD:
                    self._bump(conn, "dead")
                self._bump(conn, "recovered")
                recovered.append({"id": row["id"], "state": state,
                                  "fence": int(row["fence"]),
                                  "attempts": int(row["attempts"]),
                                  "dedupe_key": row["dedupe_key"]})
        return recovered

    def cancel(self, *, job_id=None, dedupe_key=None, subject=None,
               reason="cancelled", include_running=False, now=None):
        """Cancel queued work; a running job is fenced, not killed."""
        now = _now(now)
        clauses = ["tenant = ?"]
        params = [self.tenant]
        if job_id is not None:
            clauses.append("id = ?")
            params.append(int(job_id))
        if dedupe_key is not None:
            clauses.append("dedupe_key = ?")
            params.append(str(dedupe_key))
        if subject is not None:
            clauses.append("subject = ?")
            params.append(str(subject))
        if len(clauses) == 1:
            raise ValueError("a job id, key or subject is required")
        where = " AND ".join(clauses)
        count = 0
        with self._tx() as conn:
            states = (PENDING, AWAITING_APPROVAL)
            sql = ("UPDATE jobs SET state = ?, last_error = ?,"
                   " completed_at = ?, updated_at = ? WHERE %s AND state IN"
                   " (%s)" % (where, ",".join("?" for _ in states)))
            cur = conn.execute(sql, (CANCELLED, str(reason)[:500], now, now)
                               + tuple(params) + states)
            count += cur.rowcount
            if include_running:
                cur = conn.execute(
                    "UPDATE jobs SET cancel_requested = 1, updated_at = ?"
                    " WHERE %s AND state = ?" % where,
                    (now,) + tuple(params) + (LEASED,))
                count += cur.rowcount
            if count:
                self._bump(conn, "cancelled", count)
        return count

    def cancel_other_keys(self, subject, keep_key, *, reason="superseded",
                          now=None):
        """Cancel queued work for one subject that a newer key replaced.

        A failed attempt stays queued for its backoff retry, but the next
        tick computes a new generation for it. Without this, the old retry
        row would sit pending forever beside the new one: not a duplicate
        run, but a leak that eventually fills the tenant's quota.
        """
        now = _now(now)
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE jobs SET state = ?, last_error = ?,"
                " completed_at = ?, updated_at = ? WHERE tenant = ?"
                " AND subject = ? AND dedupe_key != ? AND state IN (?, ?)",
                (CANCELLED, str(reason), now, now, self.tenant,
                 str(subject), str(keep_key), PENDING, AWAITING_APPROVAL))
            if cur.rowcount:
                self._bump(conn, "cancelled", cur.rowcount)
            return cur.rowcount

    def mark_applied(self, job_id, *, now=None):
        now = _now(now)
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE jobs SET applied_at = ?, updated_at = ?"
                " WHERE id = ? AND tenant = ? AND state = ?",
                (now, now, int(job_id), self.tenant, SUCCEEDED))
            return bool(cur.rowcount)

    def pending_apply(self, limit=20):
        """Succeeded jobs whose result has not reached the JSON projection."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs WHERE tenant = ? AND state = ?"
                " AND applied_at IS NULL ORDER BY id LIMIT ?",
                (self.tenant, SUCCEEDED, max(1, int(limit)))).fetchall()
            return [self._job_dict(r) for r in rows]

    # -- approvals ---------------------------------------------------------
    def ensure_approval(self, subject, dedupe_key, *, title="", detail="",
                        payload=None, job_id=None, now=None):
        """Create (or return) the durable approval object for one decision."""
        now = _now(now)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE tenant = ? AND dedupe_key = ?",
                (self.tenant, str(dedupe_key))).fetchone()
            if row is None:
                cur = conn.execute(
                    "INSERT INTO approvals (tenant, job_id, subject,"
                    " dedupe_key, status, title, detail, payload,"
                    " requested_at, version) VALUES (?, ?, ?, ?, ?, ?, ?, ?,"
                    " ?, 1)",
                    (self.tenant, int(job_id) if job_id is not None else None,
                     str(subject or ""), str(dedupe_key), APPROVAL_PENDING,
                     str(title or ""), str(detail or ""),
                     _dumps(payload or {}), now))
                approval_id = cur.lastrowid
                self._bump(conn, "approvals_requested")
                created = True
            else:
                approval_id = row["id"]
                created = False
                if job_id is not None and row["job_id"] is None:
                    conn.execute(
                        "UPDATE approvals SET job_id = ? WHERE id = ?",
                        (int(job_id), approval_id))
            approval = conn.execute(
                "SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
            if job_id is not None:
                job = conn.execute(
                    "SELECT * FROM jobs WHERE id = ? AND tenant = ?",
                    (int(job_id), self.tenant)).fetchone()
                if job is not None:
                    if approval["status"] == APPROVAL_PENDING \
                            and job["state"] == PENDING:
                        conn.execute(
                            "UPDATE jobs SET state = ?, approval_id = ?,"
                            " updated_at = ? WHERE id = ?",
                            (AWAITING_APPROVAL, approval_id, now,
                             int(job_id)))
                    elif approval["status"] in (APPROVAL_DENIED,
                                                APPROVAL_CANCELLED):
                        # A denied decision is not permission: a pending job
                        # must not become runnable just because its approval
                        # object was decided earlier.
                        conn.execute(
                            "UPDATE jobs SET state = ?, last_error = ?,"
                            " completed_at = ?, updated_at = ? WHERE id = ?"
                            " AND state IN (?, ?)",
                            (CANCELLED, "approval %s" % approval["status"],
                             now, now, int(job_id), PENDING,
                             AWAITING_APPROVAL))
            return {"approval": self._approval_dict(approval),
                    "created": created}

    def decide_approval(self, approval_id, approved, *, decided_by="",
                        reason="", now=None):
        """Approve or deny one approval; linked jobs move in the same commit."""
        now = _now(now)
        status = APPROVAL_APPROVED if approved else APPROVAL_DENIED
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE id = ? AND tenant = ?",
                (int(approval_id), self.tenant)).fetchone()
            if row is None:
                return None
            if row["status"] == APPROVAL_PENDING:
                conn.execute(
                    "UPDATE approvals SET status = ?, decided_at = ?,"
                    " decided_by = ?, reason = ?, version = version + 1"
                    " WHERE id = ?",
                    (status, now, str(decided_by or ""), str(reason or ""),
                     int(approval_id)))
                if approved:
                    conn.execute(
                        # Keep the original due instant when it is older: an
                        # approval answers work that was already due, it does
                        # not postpone it to the moment somebody clicked.
                        "UPDATE jobs SET state = ?,"
                        " available_at = MIN(available_at, ?),"
                        " updated_at = ? WHERE approval_id = ? AND state = ?",
                        (PENDING, now, now, int(approval_id),
                         AWAITING_APPROVAL))
                else:
                    conn.execute(
                        "UPDATE jobs SET state = ?, last_error = ?,"
                        " completed_at = ?, updated_at = ?"
                        " WHERE approval_id = ? AND state IN (?, ?)",
                        (CANCELLED, "approval denied", now, now,
                         int(approval_id), AWAITING_APPROVAL, PENDING))
            row = conn.execute(
                "SELECT * FROM approvals WHERE id = ?",
                (int(approval_id),)).fetchone()
            self._bump(conn, "approvals_decided")
            return self._approval_dict(row)

    def decide_subject(self, subject, approved, *, decided_by="",
                       reason="", now=None):
        """Decide every pending approval for one task/pipeline."""
        with self._lock:
            ids = [r[0] for r in self._conn.execute(
                "SELECT id FROM approvals WHERE tenant = ? AND subject = ?"
                " AND status = ? ORDER BY id",
                (self.tenant, str(subject), APPROVAL_PENDING)).fetchall()]
        return [self.decide_approval(i, approved, decided_by=decided_by,
                                    reason=reason, now=now) for i in ids]

    def cancel_orphan_approvals(self, subject, *, reason="superseded",
                                now=None):
        """Cancel approvals whose job was superseded or cancelled.

        An approval with no live job behind it is a notification that asks
        for a decision which can no longer happen; leaving it pending is how
        a person approves an old version and believes the new one ran.
        """
        now = _now(now)
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE approvals SET status = ?, decided_at = ?,"
                " reason = ?, version = version + 1 WHERE tenant = ?"
                " AND subject = ? AND status = ? AND (job_id IS NULL OR"
                " job_id IN (SELECT id FROM jobs WHERE state IN (?, ?, ?)))",
                (APPROVAL_CANCELLED, now, str(reason), self.tenant,
                 str(subject), APPROVAL_PENDING, CANCELLED, DEAD, FAILED))
            return cur.rowcount

    def pending_approvals(self, subject=None, limit=100):
        sql = ("SELECT * FROM approvals WHERE tenant = ? AND status = ?")
        params = [self.tenant, APPROVAL_PENDING]
        if subject:
            sql += " AND subject = ?"
            params.append(str(subject))
        sql += " ORDER BY id LIMIT ?"
        params.append(max(1, int(limit)))
        with self._lock:
            return [self._approval_dict(r)
                    for r in self._conn.execute(sql, params).fetchall()]

    def get_approval(self, approval_id):
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM approvals WHERE id = ? AND tenant = ?",
                (int(approval_id), self.tenant)).fetchone()
            return self._approval_dict(row) if row else None

    # -- outbox ------------------------------------------------------------
    def _insert_outbox(self, conn, event, *, now):
        if not isinstance(event, dict):
            return None
        topic = str(event.get("topic") or "notification")
        key = str(event.get("dedupe_key") or "")
        if not key:
            return None
        available_at = event.get("available_at")
        available_at = now if available_at is None else float(available_at)
        payload = event.get("payload") or {}
        cap = self._quota(None, "max_outbox")
        if cap is not None and self._count_outbox(conn) >= cap:
            # Delivered rows are the only ones safe to drop. If the pending
            # queue is genuinely full the event is counted as dropped instead
            # of failing the job transition that produced it; the counter is
            # the signal an operator can act on.
            conn.execute(
                "DELETE FROM outbox WHERE tenant = ? AND state = ? AND id IN"
                " (SELECT id FROM outbox WHERE tenant = ? AND state = ?"
                " ORDER BY id LIMIT 100)",
                (self.tenant, OUTBOX_DELIVERED, self.tenant, OUTBOX_DELIVERED))
            if self._count_outbox(conn) >= cap:
                self._bump(conn, "outbox_dropped")
                return None
        cur = conn.execute(
            "INSERT OR IGNORE INTO outbox (tenant, topic, dedupe_key, payload,"
            " state, available_at, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (self.tenant, topic, key, _dumps(payload), OUTBOX_PENDING,
             available_at, now))
        if cur.rowcount:
            self._bump(conn, "outbox_enqueued")
            return cur.lastrowid
        return None

    def emit(self, topic, dedupe_key, payload=None, *, available_at=None,
             now=None):
        """Enqueue one outbox event outside a job transition (best effort)."""
        now = _now(now)
        with self._tx() as conn:
            return self._insert_outbox(
                conn, {"topic": topic, "dedupe_key": dedupe_key,
                       "payload": payload or {}, "available_at": available_at},
                now=now)

    def claim_outbox(self, owner, limit=20, *, lease_seconds=30, now=None):
        now = _now(now)
        token = uuid.uuid4().hex
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM outbox WHERE tenant = ? AND state = ?"
                " AND available_at <= ? ORDER BY id LIMIT ?",
                (self.tenant, OUTBOX_PENDING, now, max(1, int(limit)))).fetchall()
            claimed = []
            for row in rows:
                cur = conn.execute(
                    "UPDATE outbox SET state = ?, lease_owner = ?,"
                    " lease_token = ?, lease_expires_at = ?"
                    " WHERE id = ? AND state = ?",
                    (OUTBOX_DELIVERING, str(owner), token, now + lease_seconds,
                     row["id"], OUTBOX_PENDING))
                if cur.rowcount:
                    item = self._outbox_dict(row)
                    item["lease_token"] = token
                    claimed.append(item)
            return claimed

    def outbox_done(self, outbox_id, lease_token, *, now=None):
        now = _now(now)
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE outbox SET state = ?, delivered_at = ?,"
                " lease_owner = NULL, lease_token = NULL,"
                " lease_expires_at = NULL WHERE id = ? AND tenant = ?"
                " AND lease_token = ? AND state = ?",
                (OUTBOX_DELIVERED, now, int(outbox_id), self.tenant,
                 str(lease_token), OUTBOX_DELIVERING))
            if cur.rowcount:
                self._bump(conn, "outbox_delivered")
            return bool(cur.rowcount)

    def outbox_fail(self, outbox_id, lease_token, error, *, now=None,
                    max_attempts=5):
        now = _now(now)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM outbox WHERE id = ? AND tenant = ?",
                (int(outbox_id), self.tenant)).fetchone()
            if row is None or row["lease_token"] != str(lease_token):
                return False
            attempts = int(row["attempts"]) + 1
            if attempts < int(max_attempts):
                delay = min(self.base_backoff * (2 ** max(attempts - 1, 0)),
                            self.max_backoff)
                cur = conn.execute(
                    "UPDATE outbox SET state = ?, attempts = ?,"
                    " available_at = ?, lease_owner = NULL,"
                    " lease_token = NULL, lease_expires_at = NULL,"
                    " last_error = ? WHERE id = ?",
                    (OUTBOX_PENDING, attempts, now + delay,
                     str(error)[:1000], int(outbox_id)))
            else:
                cur = conn.execute(
                    "UPDATE outbox SET state = ?, attempts = ?,"
                    " lease_owner = NULL, lease_token = NULL,"
                    " lease_expires_at = NULL, last_error = ? WHERE id = ?",
                    (OUTBOX_DEAD, attempts, str(error)[:1000], int(outbox_id)))
                self._bump(conn, "outbox_dead")
            return bool(cur.rowcount)

    def recover_outbox(self, *, now=None):
        now = _now(now)
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE outbox SET state = ?, lease_owner = NULL,"
                " lease_token = NULL, lease_expires_at = NULL"
                " WHERE tenant = ? AND state = ? AND lease_expires_at IS NOT NULL"
                " AND lease_expires_at <= ?",
                (OUTBOX_PENDING, self.tenant, OUTBOX_DELIVERING, now))
            return cur.rowcount

    def outbox_rows(self, state=None, limit=100):
        sql = "SELECT * FROM outbox WHERE tenant = ?"
        params = [self.tenant]
        if state:
            sql += " AND state = ?"
            params.append(state)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._lock:
            return [self._outbox_dict(r)
                    for r in self._conn.execute(sql, params).fetchall()]

    # -- effects -----------------------------------------------------------
    def effect_begin(self, job_id, fence, effect_key, *, now=None):
        """Reserve one side effect under the caller's fencing token.

        Returns ``(state, detail)``:

        * ``("run", None)`` - no previous intent; execute the effect;
        * ``("done", detail)`` - it already happened; do not execute again;
        * ``("uncertain", detail)`` - a previous intent exists and this worker
          cannot prove whether it landed.  The caller must reconcile from the
          write path's evidence or leave it to a dead-letter, never re-run
          blindly.
        """
        now = _now(now)
        with self._tx() as conn:
            job = conn.execute(
                "SELECT * FROM jobs WHERE id = ? AND tenant = ?",
                (int(job_id), self.tenant)).fetchone()
            if job is None or int(job["fence"]) != int(fence):
                return ("stale", None)
            row = conn.execute(
                "SELECT * FROM effects WHERE tenant = ? AND effect_key = ?",
                (self.tenant, str(effect_key))).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO effects (tenant, job_id, effect_key, state,"
                    " fence, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (self.tenant, int(job_id), str(effect_key), EFFECT_INTENT,
                     int(fence), now, now))
                return ("run", None)
            if row["state"] == EFFECT_APPLIED:
                return ("done", row["detail"])
            if int(row["fence"]) == int(fence):
                return ("uncertain", row["detail"])
            return ("uncertain", row["detail"])

    def effect_resolve(self, effect_key, fence, applied, *, detail=None,
                       now=None):
        """Mark a reserved effect applied, or hand it to this fence if not.

        The fence guard is what stops an old worker's late "applied" write
        from racing a new worker that already decided to re-run it.
        """
        now = _now(now)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM effects WHERE tenant = ? AND effect_key = ?",
                (self.tenant, str(effect_key))).fetchone()
            if row is None or int(row["fence"]) != int(fence):
                return False
            if applied:
                cur = conn.execute(
                    "UPDATE effects SET state = ?, detail = ?, updated_at = ?"
                    " WHERE id = ?",
                    (EFFECT_APPLIED, detail, now, row["id"]))
            else:
                # The caller proved the effect did not land. Removing the
                # reservation is what lets the next ``effect_begin`` execute
                # it; the old worker's late resolve finds no row and loses.
                cur = conn.execute("DELETE FROM effects WHERE id = ?",
                                   (row["id"],))
            return bool(cur.rowcount)

    def effect_takeover(self, effect_key, old_fence, new_fence, *, now=None):
        """Give an unapplied effect to a newer claim after reconciliation."""
        now = _now(now)
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE effects SET fence = ?, updated_at = ?"
                " WHERE tenant = ? AND effect_key = ? AND fence = ?"
                " AND state = ?",
                (int(new_fence), now, self.tenant, str(effect_key),
                 int(old_fence), EFFECT_INTENT))
            return bool(cur.rowcount)

    def effect_state(self, effect_key):
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM effects WHERE tenant = ? AND effect_key = ?",
                (self.tenant, str(effect_key))).fetchone()
            return dict(row) if row else None

    # -- statistics --------------------------------------------------------
    def prune(self, *, now=None, keep_seconds=30 * 86400,
              min_interval=3600):
        """Drop old terminal rows at most once per interval.

        Active rows are bounded by quotas; terminal history is not. Keeping
        a month of it preserves idempotency for any slot a person could still
        be looking at, while a long-lived workspace stops growing forever.
        """
        now = _now(now)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'last_prune'").fetchone()
            if row is not None:
                try:
                    if now - float(row["value"]) < float(min_interval):
                        return {"skipped": True}
                except (TypeError, ValueError):
                    pass
            cutoff = now - max(0.0, float(keep_seconds))
            jobs = conn.execute(
                "DELETE FROM jobs WHERE state IN (?, ?, ?, ?)"
                " AND completed_at IS NOT NULL AND completed_at < ?",
                TERMINAL_STATES + (cutoff,)).rowcount
            outbox = conn.execute(
                "DELETE FROM outbox WHERE state IN (?, ?) AND created_at < ?",
                (OUTBOX_DELIVERED, OUTBOX_DEAD, cutoff)).rowcount
            approvals = conn.execute(
                "DELETE FROM approvals WHERE status != ? AND decided_at < ?",
                (APPROVAL_PENDING, cutoff)).rowcount
            effects = conn.execute(
                "DELETE FROM effects WHERE state = ? AND updated_at < ?",
                (EFFECT_APPLIED, cutoff)).rowcount
            conn.execute(
                "INSERT INTO meta (key, value) VALUES ('last_prune', ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(now),))
        return {"jobs": jobs, "outbox": outbox, "approvals": approvals,
                "effects": effects}

    def stats(self):
        with self._lock:
            states = {r["state"]: int(r["n"]) for r in self._conn.execute(
                "SELECT state, COUNT(*) AS n FROM jobs WHERE tenant = ?"
                " GROUP BY state", (self.tenant,)).fetchall()}
            outbox = {r["state"]: int(r["n"]) for r in self._conn.execute(
                "SELECT state, COUNT(*) AS n FROM outbox WHERE tenant = ?"
                " GROUP BY state", (self.tenant,)).fetchall()}
            approvals = {r["status"]: int(r["n"]) for r in self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM approvals WHERE tenant = ?"
                " GROUP BY status", (self.tenant,)).fetchall()}
            counters = {r["name"]: int(r["value"]) for r in self._conn.execute(
                "SELECT name, value FROM counters WHERE tenant = ?",
                (self.tenant,)).fetchall()}
            oldest = self._conn.execute(
                "SELECT MIN(available_at) FROM jobs WHERE tenant = ? AND state = ?",
                (self.tenant, PENDING)).fetchone()[0]
        return {"tenant": self.tenant, "path": self.path, "jobs": states,
                "outbox": outbox, "approvals": approvals,
                "counters": counters,
                "oldest_pending_at": _iso(oldest)}


class DurableWorker:
    """A lease-holding worker over one :class:`DurableJobStore`.

    The handler receives the claimed job row and returns a JSON-able result.
    Raising an exception records a failed attempt (retry or dead-letter); a
    handler that finishes after its lease expired gets its result discarded by
    the store's fence check instead of applied twice.
    """

    def __init__(self, store, handler, *, owner=None, lease_seconds=None,
                 kinds=None, heartbeat_seconds=None):
        self.store = store
        self.handler = handler
        self.owner = owner or "worker-%s" % uuid.uuid4().hex[:8]
        self.lease_seconds = lease_seconds
        self.kinds = kinds
        self.heartbeat_seconds = heartbeat_seconds
        self.last = None

    def renew(self, job):
        return self.store.heartbeat(
            job["id"], job["lease_token"], job["fence"],
            extend=self.lease_seconds)

    def run_once(self, *, now=None, job_id=None):
        jobs = self.store.claim(
            self.owner, 1, lease_seconds=self.lease_seconds, kinds=self.kinds,
            job_id=job_id, now=now)
        if not jobs:
            return None
        job = jobs[0]
        try:
            result = self.handler(job)
        except Exception as exc:  # noqa: BLE001 - the worker records it
            _fell_back()
            out = self.store.fail(
                job["id"], job["lease_token"], job["fence"],
                "%s: %s" % (type(exc).__name__, exc), retryable=True, now=now)
        else:
            out = self.store.complete(
                job["id"], job["lease_token"], job["fence"], result, now=now)
        self.last = {"job": job, "outcome": out}
        return self.last

    def drain(self, limit=100, *, now=None):
        done = []
        for _ in range(max(0, int(limit))):
            out = self.run_once(now=now)
            if out is None:
                break
            done.append(out)
        return done


def store_for(ctl, *, quotas=None, **kwargs):
    """A tenant-scoped store for one controller's workspace."""
    data = getattr(ctl, "data", None) or "."
    tenant = str(getattr(ctl, "user", None) or "default")
    return DurableJobStore(os.path.join(data, DB_NAME), tenant=tenant,
                           quotas=quotas, **kwargs)
