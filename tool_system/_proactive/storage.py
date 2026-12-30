"""Durable JSON state, task store, file locks and job-plane handles."""
from core_py.loud import fell_back as _fell_back
import datetime

import contextlib

try:                     # POSIX only; the lock degrades to in-process there
    import fcntl
except ImportError:      # pragma: no cover - non-POSIX host
    fcntl = None

import json

import os

import re

import sys

import tempfile

import threading

import pipeline as pl

import proactive_jobs as pj

STATE_NAME = "proactive_state.json"

TASKS_NAME = "proactive_tasks.json"

QUIET_HOURS_KEY = "proactive_quiet_hours"

QUIET_DEFAULTS = {"enabled": False, "start": "22:00", "end": "07:00",
                  "timezone": ""}

STORE_LOCK_NAME = ".proactive.lock"

TRIGGERS_MAX = 6

RETRY_BASE_SECONDS = 60

RETRY_MAX_SECONDS = 3600

FEEDBACK_MAX = 500

RUN_STALE_SECONDS = 3600

TASKS_MAX = 50

_JOB_STORES_MAX = 32

_JOB_STORES = {}

_JOB_STORES_LOCK = threading.Lock()

_SENSITIVE_PATTERNS = (
    re.compile(r"\b(?:\d[ -]*?){13,19}\b"),          # payment-card shaped
    re.compile(r"\b[A-Z]{2,3}[- ]?\d{6,9}[- ]?\d{1,2}\b"),  # passport / permit shaped
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),        # API secret shape
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)

def _state_path(ctl):
    return os.path.join(getattr(ctl, "data", ".") or ".", STATE_NAME)

def _load_state(ctl):
    path = _state_path(ctl)
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as fh:
            return json.load(fh)
    except FileNotFoundError:      # nothing there yet
        return {}
    except Exception:
        _fell_back()
        return {}

def _save_state(ctl, state):
    path = _state_path(ctl)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    # Written whole and renamed into place: a tick killed mid-write used to
    # leave an unparseable state file, which _load_state reads as "no state"
    # and every schedule silently disappears.
    fd, tmp = tempfile.mkstemp(prefix=".state-", suffix=".tmp", dir=parent or ".")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(state, fh, indent=1, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

@contextlib.contextmanager
def _tick_lock(ctl):
    """Serialise proactive ticks across threads and processes.

    Two ticks that both read the state see the same pipeline as due and both
    run it: the second overwrites the first's last_run with a later value and
    its own run's writes interleave with the first's. One lock around the whole
    load-run-save makes a due pipeline run once per due instant.
    """
    path = os.path.join(getattr(ctl, "data", ".") or ".", ".tick.lock")
    fh = open(path, "a+")
    locked = False
    try:
        try:
            if fcntl is None:
                raise OSError("fcntl unavailable")
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            locked = True
        except Exception as e:
            sys.stderr.write("rebar: proactive tick lock unavailable (%s)\n" % e)
        yield
    finally:
        if locked:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                _fell_back()
                pass
        fh.close()

_STORE_RLOCK = threading.RLock()

_STORE_DEPTH = threading.local()

@contextlib.contextmanager
def _store_lock(ctl):
    """Serialise read-modify-write of the proactive JSON files.

    The tick lock covers one whole tick, but dashboard actions (save, approve,
    delete, feedback, run-now) arrive on other threads and processes while a
    tick is running. Without this lock they load a store, edit it, and save it
    back over the tick's newer copy - a deleted task reappears and an approval
    is lost. The lock is reentrant per thread so helpers may nest.
    """
    with _STORE_RLOCK:
        depth = getattr(_STORE_DEPTH, "depth", 0)
        if depth:
            _STORE_DEPTH.depth = depth + 1
            try:
                yield
            finally:
                _STORE_DEPTH.depth -= 1
            return
        path = os.path.join(getattr(ctl, "data", ".") or ".", STORE_LOCK_NAME)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fh = open(path, "a+")
        locked = False
        try:
            if fcntl is not None:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                    locked = True
                except Exception as e:
                    sys.stderr.write(
                        "rebar: proactive store lock unavailable (%s)\n" % e)
            _STORE_DEPTH.depth = 1
            yield
        finally:
            _STORE_DEPTH.depth = 0
            if locked:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except Exception:
                    _fell_back()
                    pass
            fh.close()

def _mutate_store(ctl, change):
    """Apply `change` to a fresh store under the lock and save it."""
    with _store_lock(ctl):
        store = _load_store(ctl)
        out = change(store)
        _save_store(ctl, store)
        return out

def _job_quotas(ctl):
    """Per-workspace bounds for the durable queue, from settings.

    An unset or malformed value means the engine default; a configured bound
    is a promise to the tenant, so a value of zero (no work at all) is kept.
    """
    settings = _settings(ctl)
    quotas = {}
    for setting, name in (
            ("rebar_proactive_max_jobs", "max_active_jobs"),
            ("rebar_proactive_max_outbox", "max_outbox"),
            ("rebar_proactive_max_workers", "max_active_leases")):
        raw = settings.get(setting)
        if raw in (None, ""):
            continue
        try:
            quotas[name] = max(0, int(raw))
        except (TypeError, ValueError):
            continue
    return quotas

def _jobs(ctl):
    """The durable job store for this workspace, or None when unavailable.

    Each user or organisation already has its own data directory, and the
    store repeats the tenant on every row, so one workspace's queue can never
    be read or claimed through another's handle.  A store that cannot be
    opened degrades to the old JSON-only path with a warning instead of
    breaking every proactive call.
    """
    data = os.path.abspath(getattr(ctl, "data", ".") or ".")
    tenant = str(getattr(ctl, "user", "default") or "default")
    key = (data, tenant)
    with _JOB_STORES_LOCK:
        store = _JOB_STORES.get(key)
        if store is not None and not store.closed:
            _JOB_STORES[key] = _JOB_STORES.pop(key)
            return store
        if store is not None:
            del _JOB_STORES[key]
    try:
        store = pj.DurableJobStore(
            os.path.join(data, pj.DB_NAME), tenant=tenant,
            quotas=_job_quotas(ctl))
    except Exception as exc:  # noqa: BLE001 - proactive must keep working
        sys.stderr.write("rebar: proactive job store unavailable (%s); "
                         "using the JSON runner\n" % exc)
        return None
    with _JOB_STORES_LOCK:
        existing = _JOB_STORES.get(key)
        if existing is not None:
            store.close()
            _JOB_STORES[key] = _JOB_STORES.pop(key)
            return existing
        _JOB_STORES[key] = store
        while len(_JOB_STORES) > _JOB_STORES_MAX:
            _old_key, old = next(iter(_JOB_STORES.items()))
            del _JOB_STORES[_old_key]
            try:
                old.close()
            except Exception:  # noqa: BLE001 - eviction is best effort
                _fell_back()
                pass
        return store

def _worker_id():
    return "pid-%d-%s" % (os.getpid(), os.urandom(4).hex())

def _task_slot(task, due_indexes, update):
    """A stable identity for the work one due decision represents.

    Two ticks that both see the same due trigger compute the same slot, so the
    unique idempotency key turns them into one job.  A success moves the
    trigger's last-run stamp (new slot) and a failure raises the generation in
    ``_task_job_key`` (also new), which is what lets a retry exist without
    letting a duplicate exist.
    """
    triggers = _task_triggers(task)
    fingerprints = (update or {}).get("fingerprints") or {}
    parts = []
    for idx in sorted(set(due_indexes or [])):
        trigger = triggers[idx] if 0 <= idx < len(triggers) else {}
        if trigger.get("type") == "time":
            parts.append("t%d:%s" % (idx, _trigger_last(task, idx) or "never"))
        else:
            parts.append("e%d:%s" % (idx, fingerprints.get(str(idx)) or ""))
    return "|".join(parts) or "manual"

def _task_job_key(task, due_indexes, update):
    return "task:%s:v%s:g%d:%s" % (
        task.get("id"), task.get("version", 0),
        int(task.get("consecutive_failures") or 0),
        _task_slot(task, due_indexes, update))

def _enqueue_task_job(engine, task, key, payload, now, quotas=None,
                      priority=0):
    """Enqueue (or find) the durable job for one task decision."""
    if engine is None:
        return None
    try:
        return engine.enqueue(
            "task", key, payload, subject="task:%s" % task.get("id"),
            priority=priority, entity_version=int(task.get("version") or 0),
            quotas=quotas, now=now)["job"]
    except pj.QuotaExceeded as exc:
        return {"state": "quota", "reason": str(exc), "id": None}
    except pj.JobStoreError as exc:
        sys.stderr.write("rebar: proactive enqueue failed (%s)\n" % exc)
        return None

def _job_action(job):
    """A tick action for a job that did not run, or None to keep going."""
    if not isinstance(job, dict):
        return None
    if job.get("state") == "quota":
        return {"id": None, "action": "deferred", "status": "quota",
                "reason": job.get("reason")}
    return None

def _store_path(ctl):
    return os.path.join(getattr(ctl, "data", ".") or ".", TASKS_NAME)

def _default_store():
    return {"tasks": [], "feedback": {}, "notifications": [], "polls": {},
            "prefs": {}, "usage": {}}

def _load_store(ctl):
    path = _store_path(ctl)
    if not os.path.exists(path):
        return _default_store()
    try:
        with open(path) as fh:
            store = json.load(fh)
    except Exception as exc:
        # Keep the unreadable file instead of overwriting it with an empty
        # store on the next save: the tasks in it may still be recoverable.
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ")
        try:
            os.replace(path, "%s.corrupt-%s" % (path, stamp))
        except OSError:
            pass
        sys.stderr.write("rebar: proactive store unreadable (%s); starting "
                         "empty and keeping the old file\n"
                         % type(exc).__name__)
        return _default_store()
    if not isinstance(store, dict):
        return _default_store()
    base = _default_store()
    for key in base:
        if key not in store or not isinstance(store[key], type(base[key])):
            store[key] = base[key]
    return store

def _save_store(ctl, store):
    path = _store_path(ctl)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    # Whole file, fsynced, then renamed: a tick killed mid-write must not
    # leave a half JSON store that _load_store reads as "no tasks at all".
    fd, tmp = tempfile.mkstemp(prefix=".tasks-", suffix=".tmp",
                              dir=parent or ".")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(store, fh, indent=1, sort_keys=True, default=str)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

def _safe_text(value):
    text = str(value or "")
    for pattern in _SENSITIVE_PATTERNS:
        text = pattern.sub("[redacted]", text)
    return text

def _settings(ctl):
    """The workspace settings, or {} when the store cannot be read."""
    try:
        return ctl._settings_load() or {}
    except Exception:
        _fell_back()
        return {}

def _clock_minutes(value):
    """Minutes after midnight for an HH:MM string, or None when malformed."""
    try:
        hh, mm = (int(x) for x in str(value).split(":")[:2])
    except (TypeError, ValueError):
        return None
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None
    return hh * 60 + mm

def _zone(name):
    return pl.schedule_zone({"timezone": name}) if name else None

def quiet_hours(ctl):
    """The effective quiet-hours window: enabled, HH:MM bounds, IANA zone."""
    raw = _settings(ctl).get(QUIET_HOURS_KEY)
    out = dict(QUIET_DEFAULTS)
    if isinstance(raw, dict):
        out["enabled"] = bool(raw.get("enabled"))
        for key in ("start", "end"):
            if _clock_minutes(raw.get(key)) is not None:
                out[key] = str(raw.get(key))
        zone = str(raw.get("timezone") or "").strip()
        if zone and _zone(zone) is not None:
            out["timezone"] = zone
    if not out["timezone"]:
        out["timezone"] = pl.local_zone_name()
    return out

def in_quiet_hours(ctl, now=None):
    """Whether `now` falls inside the configured quiet window."""
    qh = quiet_hours(ctl)
    if not qh["enabled"]:
        return False
    zone = _zone(qh["timezone"])
    if zone is None:
        return False
    now = now or datetime.datetime.now(datetime.timezone.utc)
    local = now.astimezone(zone)
    minute = local.hour * 60 + local.minute
    start = _clock_minutes(qh["start"]) or 0
    end = _clock_minutes(qh["end"]) or 0
    if start < end:
        return start <= minute < end
    return minute >= start or minute < end

def quiet_window_end(ctl, now=None):
    """The instant the current quiet window ends, or None when not quiet."""
    if not in_quiet_hours(ctl, now):
        return None
    qh = quiet_hours(ctl)
    zone = _zone(qh["timezone"])
    now = now or datetime.datetime.now(datetime.timezone.utc)
    local = now.astimezone(zone)
    end = _clock_minutes(qh["end"]) or 0
    candidate = local.replace(hour=end // 60, minute=end % 60,
                              second=0, microsecond=0)
    if candidate <= local:
        candidate += datetime.timedelta(days=1)
    return candidate.astimezone(datetime.timezone.utc)

def _task_triggers(task):
    """The task's trigger list, tolerating the pre-list singular shape."""
    triggers = task.get("triggers")
    if not isinstance(triggers, list) or not triggers:
        triggers = [task.get("trigger") or {"type": "time"}]
    return [t if isinstance(t, dict) else {} for t in triggers]

def _trigger_last(task, index):
    """Last run for one trigger index.

    A shared last_run let a record-trigger run at 08:59 swallow the 09:00 time
    trigger. Older stores have only last_run, which belongs to the first time
    trigger, so that entry keeps its old meaning.
    """
    stored = task.get("trigger_last_run")
    if isinstance(stored, dict) and str(index) in stored:
        return stored[str(index)]
    first_time = next((i for i, t in enumerate(_task_triggers(task))
                       if t.get("type") == "time"), None)
    return task.get("last_run") if first_time == index else None
