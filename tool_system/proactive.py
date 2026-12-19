#!/usr/bin/env python3
"""Proactive system (roadmap Phase 6): pattern detection over the
pipeline journal, a confidence ladder, suggestion cards, and a
scheduled tick gated by three permission tiers.

Ladder: suspected (seen >= 3) -> established (>= 6, success >= 0.8)
-> suggested (presented as a card) -> approved (user approves) ->
scheduled (a pipeline with a schedule exists). Modes from settings
`rebar_proactive_mode`: observe (cards only, default), prepare
(validate due pipelines, never execute), act (execute due approved
pipelines through the Phase 5 runner). Every card carries its
journal evidence; every action is recorded back into the journal.

Execution is recorded on the durable plane in `proactive_jobs`: idempotent
jobs, fenced leases, approval objects and a transactional outbox in SQLite.
The JSON files here stay the API/UX projection; the job store is the
authority for what ran, what is running and what may still run, so a killed
worker cannot duplicate a side effect or leave a lease stuck.
"""
import datetime
import contextlib
try:                     # POSIX only; the lock degrades to in-process there
    import fcntl
except ImportError:      # pragma: no cover - non-POSIX host
    fcntl = None
import hashlib
import json
import os
import re
import sys
import tempfile
import threading

import pipeline as pl
import proactive_jobs as pj
import run_ledger

STATE_NAME = "proactive_state.json"
TASKS_NAME = "proactive_tasks.json"
QUIET_HOURS_KEY = "proactive_quiet_hours"
QUIET_DEFAULTS = {"enabled": False, "start": "22:00", "end": "07:00",
                  "timezone": ""}
STORE_LOCK_NAME = ".proactive.lock"
# Caps keep one workspace's proactive file bounded: every task carries its
# history, and every tick rewrites the whole store.
TRIGGERS_MAX = 6
RETRY_BASE_SECONDS = 60
RETRY_MAX_SECONDS = 3600
FEEDBACK_MAX = 500
RUN_STALE_SECONDS = 3600
# One workspace's task file stays bounded; the per-task history is capped too.
TASKS_MAX = 50
# The durable job plane keeps at most this many open handles in one process;
# a workspace's SQLite file is reopened when its turn comes back.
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
    except Exception:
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


def _deliver_outbox(ctl, engine, now=None, limit=50):
    """Move committed outbox events into the JSON notification projection.

    Delivery is at-least-once by design; the notification's outbox key makes
    the projection idempotent, so a crash between "noted" and "delivered"
    repeats the event without repeating the notification.
    """
    if engine is None:
        return 0
    owner = _worker_id()
    try:
        engine.recover_outbox(now=now)
        rows = engine.claim_outbox(owner, limit, now=now)
    except pj.JobStoreError:
        return 0
    delivered = 0
    for row in rows:
        payload = row.get("payload") or {}
        try:
            if payload.get("kind") == "notification":
                with _store_lock(ctl):
                    store = _load_store(ctl)
                    _append_notification(
                        ctl, store,
                        payload.get("note_kind") or "task",
                        payload.get("title") or "",
                        payload.get("detail") or "",
                        status=payload.get("status") or "waiting",
                        source=payload.get("source") or "",
                        item_id=payload.get("item_id"),
                        bypass_quiet=bool(payload.get("bypass_quiet")),
                        now=now, outbox_key=row.get("dedupe_key"))
                    _save_store(ctl, store)
            engine.outbox_done(row["id"], row["lease_token"], now=now)
            delivered += 1
        except Exception as exc:  # noqa: BLE001 - delivery retries
            try:
                engine.outbox_fail(row["id"], row["lease_token"], str(exc),
                                   now=now)
            except pj.JobStoreError:
                pass
    return delivered


def _pattern_id(steps):
    blob = json.dumps(steps, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def _occurrences(entries, steps):
    seq = [(e.get("tool"), e.get("action")) for e in entries]
    want = [(s.get("tool"), s.get("action")) for s in steps]
    n = len(want)
    hits = []
    for i in range(len(seq) - n + 1):
        if seq[i:i + n] == want:
            hits.append(i)
    return hits


def detect(entries):
    """Candidate patterns with counts, success rates, ladder level."""
    candidates = []
    for sug in pl.suggest_pipelines(entries, min_count=3):
        steps = sug["steps"]
        idxs = _occurrences(entries, steps)
        if not idxs:
            continue
        n = len(steps)
        ok = sum(1 for i in idxs
                 if all(entries[j].get("status") in (None, "done")
                        for j in range(i, i + n)))
        candidates.append(_candidate(steps, idxs, ok, entries))
    # Frequent single steps not already covered by a sequence pattern.
    covered = {tuple((s.get("tool"), s.get("action")) for s in c["steps"])
               for c in candidates}
    singles = {}
    for i, e in enumerate(entries):
        if e.get("tool"):
            singles.setdefault((e.get("tool"), e.get("action")), []).append(i)
    for (tool, action), idxs in singles.items():
        if len(idxs) < 3 or ((tool, action),) in covered:
            continue
        ok = sum(1 for i in idxs if entries[i].get("status") in (None, "done"))
        candidates.append(_candidate(
            [{"tool": tool, "action": action}], idxs, ok, entries))
    candidates.sort(key=lambda c: -c["count"])
    return candidates


def _candidate(steps, idxs, ok, entries):
    count = len(idxs)
    rate = ok / count if count else 0.0
    if count >= 6 and rate >= 0.8:
        level = "established"
    elif count >= 3:
        level = "suspected"
    else:
        level = "suspected"
    # The most recent occurrence carries the concrete arguments a scheduled
    # replay should reuse. Without this, every scheduled create ran with `{}`
    # and produced an empty record.
    recent = idxs[-1] if idxs else None
    step_args = []
    if recent is not None:
        for offset in range(len(steps)):
            raw = entries[recent + offset].get("args") if recent + offset < len(entries) else {}
            step_args.append(dict(raw) if isinstance(raw, dict) else {})
    times = [_parse_dt(entries[i].get("ts")) for i in idxs
             if 0 <= i < len(entries)]
    times = [t for t in times if t is not None]
    typical_hour = None
    recurrence = None
    if times:
        hours = {}
        for t in times:
            hours[t.hour] = hours.get(t.hour, 0) + 1
        hour, count = max(hours.items(), key=lambda kv: kv[1])
        if count >= 0.6 * len(times):
            typical_hour = "%02d:00" % hour
        weekdays = {t.weekday() for t in times}
        if weekdays and all(d < 5 for d in weekdays) and len(times) >= 3:
            recurrence = "weekdays"
        elif len(weekdays) == 7:
            recurrence = "daily"
    return {
        "id": _pattern_id(steps),
        "steps": steps,
        "step_args": step_args,
        "typical_hour": typical_hour,
        "recurrence": recurrence,
        "count": count,
        "success_rate": round(rate, 3),
        "confidence": level,
        "last_seen": entries[idxs[-1]].get("ts") if idxs else None,
        "evidence": [entries[i].get("ts") for i in idxs[:3]],
    }


def cards(ctl, entries=None):
    """Suggestion cards, promoting established patterns to suggested."""
    entries = pl.load_journal(ctl) if entries is None else entries
    detected = detect(entries)
    # Promote under the lock: a dashboard GET used to save its stale state
    # over an approval that arrived while detection was running.
    with _store_lock(ctl):
        state = _load_state(ctl)
        out = []
        changed = False
        for cand in detected:
            stored = state.get(cand["id"], {})
            level = stored.get("state") or cand["confidence"]
            if level == "established" and not stored.get("state"):
                level = "suggested"
                state[cand["id"]] = {"state": "suggested"}
                changed = True
            card = dict(cand)
            card["state"] = level
            card["pipeline"] = stored.get("pipeline")
            card["approved"] = stored.get("state") == "approved" \
                or level == "approved"
            card["scheduled"] = stored.get("state") == "scheduled"
            card["last_run"] = stored.get("last_run")
            card["schedule"] = stored.get("schedule")
            out.append(card)
        if changed:
            _save_state(ctl, state)
    return out


def approve(ctl, pattern_id, entries=None):
    with _store_lock(ctl):
        state = _load_state(ctl)
        state[pattern_id] = dict(state.get(pattern_id) or {}, state="approved")
        _save_state(ctl, state)
    for card in cards(ctl, entries):
        if card["id"] == pattern_id:
            card["state"] = "approved"
            return card
    return {"id": pattern_id, "state": "approved"}


def schedule_pipeline(ctl, pattern_id, schedule, entries=None):
    """Approve + persist a scheduled pipeline for a pattern."""
    card = next((c for c in cards(ctl, entries)
                 if c["id"] == pattern_id), None)
    if card is None:
        return None
    schedule = pl.normalize_schedule(schedule)
    problems = pl.validate_schedule(schedule)
    if problems:
        return None
    step_args = card.get("step_args") or []
    steps = [{"id": "s%d" % (i + 1), "tool": s.get("tool"),
              "action": s.get("action"),
              "args": dict(step_args[i]) if i < len(step_args)
              and isinstance(step_args[i], dict) else {},
              "depends_on": (["s%d" % i] if i else []), "on_result": "stop"}
             for i, s in enumerate(card["steps"])]
    pipe = {"name": "proactive_%s" % pattern_id, "version": 1,
            "steps": steps, "schedule": schedule}
    pl.save_pipeline(ctl, pipe, pipe["name"])
    with _store_lock(ctl):
        state = _load_state(ctl)
        state[pattern_id] = {
            "state": "scheduled", "pipeline": pipe["name"],
            "schedule": schedule,
            "last_run": (state.get(pattern_id) or {}).get("last_run")}
        _save_state(ctl, state)
    return pipe


def _mode(ctl):
    try:
        settings = ctl._settings_load() or {}
    except Exception:
        settings = {}
    mode = str(settings.get("rebar_proactive_mode") or "observe").lower()
    return mode if mode in ("observe", "prepare", "act") else "observe"


def tick(ctl, specs=None, now=None):
    """One proactive pass: report due scheduled pipelines per mode."""
    mode = _mode(ctl)
    now = now or datetime.datetime.now(datetime.timezone.utc)
    if mode == "observe":
        return {"mode": mode, "actions": []}
    if _jobs(ctl) is None:
        # Degraded mode keeps the old single-host serialisation: without the
        # durable claims two ticks could both run one due item.
        with _tick_lock(ctl):
            return _tick_locked(ctl, specs, now, mode)
    # The durable claims are the mutual exclusion now. Keeping the whole-tick
    # flock would serialise every worker on one host and hide exactly the
    # concurrency the lease design exists for.
    return _tick_locked(ctl, specs, now, mode)


def _update_state(ctl, pattern_id, change):
    """Apply `change` to one entry of a freshly loaded state, under the lock.

    A tick runs pipelines for a long time. Saving its whole in-memory state at
    the end wrote over an approval or a reschedule that arrived meanwhile; this
    re-reads and touches only the entry the tick owns.
    """
    with _store_lock(ctl):
        state = _load_state(ctl)
        entry = state.get(pattern_id)
        if not isinstance(entry, dict):
            return None
        change(entry)
        state[pattern_id] = entry
        _save_state(ctl, state)
        return entry


def _apply_pipeline_outcome(ctl, pid, pipeline_name, pipeline_version,
                            before_last_run, result, run_at,
                            strict_slot=False):
    """Project one scheduled-pipeline run onto the JSON state.

    Shared by the live tick and by the replay of a job that committed before
    a crash. `strict_slot` makes the replay refuse when a newer run already
    advanced the slot, so an old result cannot overwrite a newer one.
    """
    status = (result or {}).get("status")

    def apply(entry_state):
        if entry_state.get("state") != "scheduled" \
                or entry_state.get("pipeline") != pipeline_name:
            return
        if strict_slot and entry_state.get("last_run") != before_last_run:
            return
        entry_state["last_status"] = status
        if status == "awaiting_harness":
            # A run that stopped for the harness has not happened yet.
            # Keeping its pending call only in the transient tick reply lost
            # it on the next tick and let a loop pipeline advance last_run as
            # if it had run.
            entry_state["pending"] = {
                "call": result.get("call"),
                "pending": result.get("pending"),
                "due": before_last_run,
                "version": pipeline_version,
                "results": result.get("results") or {}}
            entry_state.pop("retry_at", None)
            return
        entry_state.pop("pending", None)
        if status != "failed":
            entry_state["last_run"] = run_at.isoformat(timespec="seconds")
            entry_state["failures"] = 0
            entry_state.pop("retry_at", None)
            entry_state.pop("last_failure", None)
        else:
            fails = int(entry_state.get("failures") or 0) + 1
            entry_state["failures"] = fails
            entry_state["retry_at"] = _retry_at(
                run_at, fails).isoformat(timespec="seconds")
            entry_state["last_failure"] = str(
                result.get("reason") or status)[:300]

    return _update_state(ctl, pid, apply)


def _retry_at(now, failures):
    delay = min(RETRY_BASE_SECONDS * (2 ** max(failures - 1, 0)),
                RETRY_MAX_SECONDS)
    return now + datetime.timedelta(seconds=delay)


def _tick_locked(ctl, specs, now, mode):
    snapshot = _load_state(ctl)
    actions = []
    engine = _jobs(ctl)
    for pid, st in sorted(snapshot.items()):
        if not isinstance(st, dict):
            continue
        if st.get("state") != "scheduled" or not st.get("pipeline"):
            continue
        retry_at = _parse_dt(st.get("retry_at"))
        if retry_at is not None and retry_at > now:
            # A failing pipeline backs off instead of being retried every
            # tick forever: one tick per minute made a broken schedule a
            # permanent busy loop.
            continue
        try:
            pipe = pl.load_pipeline(ctl, st["pipeline"])
        except Exception:
            # A schedule whose pipeline file is gone can never run again.
            # Keeping it retried forever and hid the breakage.
            if engine is not None:
                try:
                    engine.cancel(subject="pipeline:%s" % st["pipeline"],
                                  reason="pipeline not found", now=now)
                except pj.JobStoreError:
                    pass
            def drop(entry):
                entry["state"] = "stale"
                entry["paused_reason"] = "pipeline not found"
            if _update_state(ctl, pid, drop) is not None:
                add_notification(
                    ctl, "pipeline",
                    "Scheduled pipeline missing: %s" % st["pipeline"],
                    "The proactive schedule was paused.",
                    status="stale", source="pipeline:%s" % pid)
            actions.append({"id": pid, "pipeline": st["pipeline"],
                            "action": "stale",
                            "status": "pipeline not found"})
            continue
        pending = st.get("pending")
        if pending and pending.get("version") not in (None, pipe.get("version")):
            # The pipeline changed while the run was paused: its stored step
            # results belong to the old version and must not be replayed.
            _update_state(ctl, pid, lambda entry: entry.pop("pending", None))
            pending = None
        try:
            due = pl.is_due(pipe, st.get("last_run"), now)
        except Exception:
            due = False
        if not due and pending:
            # a paused run whose harness result has arrived is not due by the
            # schedule, but it still has to be resumed
            due = True
        if not due:
            continue
        if mode == "prepare":
            try:
                verdict = pl.validate_pipeline(pipe, specs=specs)
            except Exception as e:
                verdict = {"valid": False, "violations": [str(e)]}
            actions.append({"id": pid, "pipeline": st["pipeline"],
                            "action": "prepared", "valid": verdict["valid"],
                            "violations": verdict["violations"]})
            continue
        prior = dict(pending.get("results") or {}) if pending else None
        job = None
        job_key = "pipeline:%s:v%s:slot:%s:g%s:p%s" % (
            st["pipeline"], pipe.get("version") or 0,
            st.get("last_run") or "never",
            int(st.get("failures") or 0), 1 if pending else 0)
        if engine is not None:
            try:
                job = engine.enqueue(
                    "pipeline", job_key,
                    {"pattern_id": pid, "pipeline": st["pipeline"],
                     "pipeline_version": pipe.get("version"),
                     "before_last_run": st.get("last_run"), "mode": mode},
                    subject="pipeline:%s" % st["pipeline"],
                    entity_version=int(pipe.get("version") or 0),
                    now=now)["job"]
                engine.cancel_other_keys(
                    "pipeline:%s" % st["pipeline"], job_key,
                    reason="superseded", now=now)
                if job.get("state") in (pj.SUCCEEDED, pj.AWAITING_APPROVAL):
                    # Its outcome is projected by _apply_pending_jobs, or the
                    # approval gate owns it; this tick must not run it again.
                    continue
                if job.get("state") in (pj.DEAD, pj.FAILED, pj.CANCELLED):
                    engine.reopen(job["id"], now=now)
                    job = engine.get_job(job["id"])
                claims = []
                if job is not None and job.get("state") == pj.PENDING:
                    claims = engine.claim(_worker_id(), 1, job_id=job["id"],
                                          now=now)
                if not claims:
                    continue
                job = claims[0]
            except pj.JobStoreError:
                job = None
        # The slot a run makes true is this pipeline at this due instant. Two
        # ticks that both see it due, or a tick after a crash before the state
        # save, hit the same key: the ledger runs it once and resumes it.
        gate = run_ledger.RunGate(getattr(ctl, "data", ".") or ".",
                                  st["pipeline"])
        key = run_ledger.slot_key(st["pipeline"], st.get("last_run") or "never")
        try:
            result = pl.run_pipeline(ctl, pipe, specs=specs, results=prior,
                                     gate=gate, key=key)
        except Exception as e:
            result = {"status": "failed", "reason": str(e)}
        finally:
            # An unfinished run (failed or paused for the harness) keeps its
            # ledger run open for the resume; its flock must not stay held.
            gate.release()
        status = result.get("status")
        entry = {"id": pid, "pipeline": st["pipeline"], "action": "act",
                 "status": status}
        actions.append(entry)
        if engine is not None and job is not None:
            try:
                if status in ("done", "skipped", "awaiting_harness"):
                    outcome = engine.complete(
                        job["id"], job["lease_token"], job["fence"],
                        {"status": status, "run_at": now.isoformat(
                            timespec="seconds"), "result": result}, now=now)
                else:
                    outcome = engine.fail(
                        job["id"], job["lease_token"], job["fence"],
                        result.get("reason") or status, retryable=True,
                        now=now)
                if not outcome.get("ok") and outcome.get("reason") in (
                        "stale_lease", "cancelled"):
                    entry["status"] = "superseded"
                    continue
                engine.mark_applied(job["id"], now=now)
            except pj.JobStoreError:
                pass
        _apply_pipeline_outcome(
            ctl, pid, st["pipeline"], pipe.get("version"),
            st.get("last_run"), result, now)
        if status == "awaiting_harness":
            entry["pending_call"] = result.get("call")
            add_notification(
                ctl, "pipeline",
                "Pipeline needs a harness step: %s" % st["pipeline"],
                "Step %s is waiting for the harness." % (
                    result.get("pending") or "?"),
                status="awaiting_harness", source="pipeline:%s" % pid)
        pl.record_entry(ctl, {"tool": "pipeline", "action": "run",
                              "args": {"pipeline": st["pipeline"]},
                              "status": status,
                              "result": str(result.get("reason")
                                            or status)[:500]})
    actions.extend(_tick_tasks(ctl, now, mode))
    return {"mode": mode, "actions": actions}


# ---------------------------------------------------------------------------
# General proactive tasks, brief, feedback, notifications
# ---------------------------------------------------------------------------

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


def _now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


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


def validate_quiet_hours(raw):
    """Normalise a quiet-hours object from the API, raising ValueError."""
    if not isinstance(raw, dict):
        raise ValueError("quiet_hours must be an object")
    out = {"enabled": bool(raw.get("enabled"))}
    for key in ("start", "end"):
        minutes = _clock_minutes(raw.get(key))
        if minutes is None:
            raise ValueError("%s must be a HH:MM time" % key)
        out[key] = "%02d:%02d" % divmod(minutes, 60)
    zone = str(raw.get("timezone") or "").strip() or pl.local_zone_name()
    if _zone(zone) is None:
        raise ValueError("unknown timezone %r" % (zone,))
    out["timezone"] = zone
    if out["start"] == out["end"]:
        raise ValueError("start and end must differ")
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


def _normalize_recipe(recipe):
    if isinstance(recipe, str):
        if recipe == "brief":
            return {"kind": "brief"}
        if recipe.startswith("pipeline:"):
            return {"kind": "pipeline", "name": recipe.split(":", 1)[1]}
        return {"kind": "pipeline", "name": recipe}
    if isinstance(recipe, list):
        return {"kind": "steps", "steps": list(recipe)}
    if isinstance(recipe, dict):
        kind = str(recipe.get("kind") or "brief").lower()
        if kind == "query":
            return {"kind": "steps", "steps": [{
                "id": "s1", "tool": recipe.get("tool"),
                "action": recipe.get("action") or "query",
                "args": dict(recipe.get("args") or {}),
                "depends_on": [], "on_result": "stop"}]}
        if kind in ("ask", "reason", "prompt"):
            return {"kind": "ask",
                    "text": str(recipe.get("text") or recipe.get("prompt") or "").strip(),
                    "requires_approval": recipe.get("requires_approval", True)}
        if kind in ("brief", "pipeline", "steps", "connection"):
            return dict(recipe, kind=kind)
    return {"kind": "brief"}


def _recipe_steps(ctl, recipe):
    kind = recipe.get("kind")
    if kind == "steps":
        return [s for s in (recipe.get("steps") or []) if isinstance(s, dict)]
    if kind == "pipeline":
        try:
            pipe = pl.load_pipeline(ctl, recipe.get("name") or "")
        except Exception:
            return None
        return pipe.get("steps") or []
    return []


def _recipe_needs_approval(ctl, recipe):
    kind = recipe.get("kind")
    if kind in ("brief", "connection"):
        return False
    if kind == "ask":
        return bool(recipe.get("requires_approval", True))
    steps = _recipe_steps(ctl, recipe)
    if steps is None:
        return True
    if not steps:
        return False
    for step in steps:
        action = str(step.get("action") or "").lower()
        tool = step.get("tool") or ""
        if action == "query":
            continue
        if tool not in (getattr(ctl, "tools", {}) or {}) and action in (
                "query", "read", "list", "search", "get"):
            continue
        return True
    return False


def _validate_trigger(trigger, payload=None):
    payload = payload or {}
    if isinstance(trigger, str):
        trigger = {"type": trigger}
    if not isinstance(trigger, dict):
        raise ValueError("trigger object is required")
    kind = str(trigger.get("type") or "time").lower()
    if kind == "time":
        schedule = trigger.get("schedule") or payload.get("schedule")
        if not isinstance(schedule, dict):
            raise ValueError("time task needs a schedule object")
        schedule = pl.normalize_schedule(schedule)
        problems = pl.validate_schedule(schedule)
        if problems:
            raise ValueError("; ".join(problems))
        return {"type": "time", "schedule": schedule}, schedule
    if kind == "record":
        tool = str(trigger.get("tool") or "").strip()
        if not tool:
            raise ValueError("record trigger needs a tool")
        conditions = trigger.get("conditions") or {}
        if not isinstance(conditions, dict):
            raise ValueError("record trigger conditions must be an object")
        return {"type": "record", "tool": tool,
                "conditions": conditions}, None
    if kind == "mcp":
        connection = str(trigger.get("connection") or "").strip()
        if not connection:
            raise ValueError("mcp trigger needs a connection id")
        conditions = trigger.get("conditions") or {}
        if not isinstance(conditions, dict):
            raise ValueError("mcp trigger conditions must be an object")
        return {"type": "mcp", "connection": connection,
                "conditions": conditions}, None
    if kind in ("api", "manual", "run_now"):
        return {"type": "api"}, None
    raise ValueError("trigger type must be time, record, mcp or api")


def _validate_triggers(payload):
    raw = payload.get("triggers")
    if isinstance(raw, list) and raw:
        items = raw
    else:
        items = [payload.get("trigger") or {"type": "time"}]
    if len(items) > TRIGGERS_MAX:
        raise ValueError("a task takes at most %d triggers" % TRIGGERS_MAX)
    triggers = []
    schedule = None
    seen = set()
    for item in items:
        trig, sched = _validate_trigger(item, payload)
        # Two identical triggers are one trigger: keeping both only made the
        # same event run twice in the same tick bookkeeping.
        signature = json.dumps(trig, sort_keys=True, default=str)
        if signature in seen:
            continue
        seen.add(signature)
        triggers.append(trig)
        if schedule is None and sched is not None:
            schedule = sched
    if not triggers:
        raise ValueError("at least one trigger is required")
    return triggers, schedule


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


def save_task(ctl, payload):
    """Create or update one general proactive task."""
    payload = payload or {}

    def change(store):
        task_id = str(payload.get("id") or "").strip()
        existing = next((t for t in store["tasks"]
                         if isinstance(t, dict)
                         and t.get("id") == task_id), None)
        merged = dict(existing or {})
        merged.update({k: v for k, v in payload.items() if v is not None})
        name = str(merged.get("name") or merged.get("title") or "").strip()
        if not name:
            raise ValueError("task name is required")
        # A singular update must win over the stored plural list (and the
        # reverse): keeping both made "trigger" silently ignored on update.
        trigger_source = merged
        if "trigger" in payload and "triggers" not in payload:
            trigger_source = dict(merged)
            trigger_source.pop("triggers", None)
        triggers, schedule = _validate_triggers(trigger_source)
        trigger = triggers[0]
        recipe_source = merged
        if "steps" in payload and "recipe" not in payload:
            recipe_source = dict(merged)
            recipe_source.pop("recipe", None)
        recipe = _normalize_recipe(
            recipe_source.get("recipe") or recipe_source.get("steps")
            or "brief")
        if recipe.get("kind") == "ask" and not recipe.get("text"):
            raise ValueError("ask/reason recipe needs a text prompt")
        recipe_changed = existing is None \
            or (existing.get("recipe") or {}) != recipe
        triggers_changed = existing is None \
            or _task_triggers(existing) != triggers
        if "requires_approval" in payload:
            requires = bool(payload.get("requires_approval"))
        elif recipe_changed:
            # An edit that turns a read-only recipe into a write must not
            # inherit the old approval: that was a write running ungated.
            requires = _recipe_needs_approval(ctl, recipe)
        else:
            requires = bool(merged.get("requires_approval"))
        if "approved" in payload:
            approved = bool(payload.get("approved"))
        elif recipe_changed:
            approved = not requires
        else:
            approved = bool(merged.get("approved", not requires))
        if task_id == "":
            nums = [int(str(t.get("id"))[1:]) for t in store["tasks"]
                    if isinstance(t, dict)
                    and str(t.get("id", "")).startswith("t")
                    and str(t.get("id", "t0"))[1:].isdigit()]
            task_id = "t%d" % (max(nums or [0]) + 1)
        if existing is None and len(store["tasks"]) >= TASKS_MAX:
            raise ValueError("at most %d proactive tasks per workspace"
                             % TASKS_MAX)
        task = {
            "id": task_id,
            "name": name,
            "trigger": trigger,
            "triggers": triggers,
            "recipe": recipe,
            "conditions": trigger.get("conditions") or {},
            "enabled": bool(merged.get("enabled", True)),
            "requires_approval": requires,
            "approved": approved,
            "last_run": merged.get("last_run"),
            "last_status": merged.get("last_status"),
            "last_result": merged.get("last_result"),
            "last_answer": merged.get("last_answer"),
            "last_reasoning": merged.get("last_reasoning"),
            "last_fingerprint": merged.get("last_fingerprint"),
            "fingerprints": {} if triggers_changed
            else (merged.get("fingerprints") or {}),
            "trigger_last_run": {} if triggers_changed
            else (merged.get("trigger_last_run") or {}),
            "consecutive_failures": int(
                merged.get("consecutive_failures") or 0),
            "history": list(merged.get("history") or [])[-5:],
            "paused_reason": (merged.get("paused_reason") or "")
            if approved or not requires else "requires approval",
            "version": int(merged.get("version") or 0) + 1,
            "created_at": merged.get("created_at") or _now_iso(),
            "updated_at": _now_iso(),
        }
        if isinstance(merged.get("_running"), dict):
            task["_running"] = merged["_running"]
        event_indexes = [i for i, t in enumerate(triggers)
                         if t.get("type") in ("record", "mcp")]
        if event_indexes and (existing is None or triggers_changed
                              or not task["fingerprints"]):
            try:
                task["fingerprints"] = _initial_fingerprints(ctl, triggers)
                task["last_fingerprint"] = task["fingerprints"].get(
                    str(event_indexes[0]))
            except Exception:
                pass
        if schedule is not None:
            task["schedule"] = schedule
        if existing is not None:
            store["tasks"] = [task if t.get("id") == task_id else t
                              for t in store["tasks"]]
        else:
            store["tasks"].append(task)
        return task

    return _mutate_store(ctl, change)


def delete_task(ctl, task_id):
    def change(store):
        store["tasks"] = [t for t in store["tasks"]
                          if isinstance(t, dict) and t.get("id") != task_id]
        return store["tasks"]
    out = _mutate_store(ctl, change)
    engine = _jobs(ctl)
    if engine is not None:
        try:
            engine.cancel(subject="task:%s" % task_id, reason="task deleted",
                          include_running=True)
            engine.decide_subject("task:%s" % task_id, False,
                                  decided_by="owner", reason="task deleted")
        except pj.JobStoreError:
            pass
    return out


def approve_task(ctl, task_id, approved=True):
    def change(store):
        found = None
        for task in store["tasks"]:
            if isinstance(task, dict) and task.get("id") == task_id:
                task["approved"] = bool(approved)
                task["paused_reason"] = "" if approved else "approval revoked"
                task["updated_at"] = _now_iso()
                found = task
                break
        return found
    task = _mutate_store(ctl, change)
    engine = _jobs(ctl)
    if engine is not None and task is not None:
        try:
            engine.decide_subject("task:%s" % task_id, bool(approved),
                                  decided_by="owner",
                                  reason="task approval")
            _deliver_outbox(ctl, engine)
        except pj.JobStoreError:
            pass
    return task


def list_tasks(ctl):
    return [t for t in _load_store(ctl)["tasks"] if isinstance(t, dict)]


def task_view(ctl, task, now=None):
    """One task as a client needs it: schedule, zone, next run and state.

    The store keeps only what was saved. A client that had to derive "when
    does this fire next" itself would reimplement the schedule rules (and
    get the DST edge wrong), so the view resolves them once, here.
    """
    now = now or datetime.datetime.now(datetime.timezone.utc)
    out = dict(task)
    out.pop("_applied_job", None)   # durable bookkeeping, not part of the view
    triggers = task.get("triggers") or [task.get("trigger") or {}]
    schedule = task.get("schedule")
    if not isinstance(schedule, dict):
        schedule = next((t.get("schedule") for t in triggers
                         if isinstance(t, dict) and t.get("type") == "time"
                         and isinstance(t.get("schedule"), dict)), None)
    out["schedule"] = schedule
    out["timezone"] = (schedule or {}).get("timezone") or pl.local_zone_name()
    out["next_run"] = None
    out["due"] = False
    nexts = []
    for idx, trig in enumerate(triggers):
        if not isinstance(trig, dict) or trig.get("type") != "time":
            continue
        sched = trig.get("schedule") or schedule
        if not isinstance(sched, dict) or not sched:
            continue
        try:
            # Per trigger, not the shared last_run: an event run must not move
            # the time trigger's due instant.
            if pl.is_due({"schedule": sched}, _trigger_last(task, idx), now):
                out["due"] = True
            nxt = pl.next_run(sched, now)
            if nxt is not None:
                nexts.append(nxt)
        except Exception:
            pass
    if nexts:
        out["next_run"] = min(nexts).isoformat(timespec="seconds")
    out["needs_approval"] = bool(task.get("requires_approval")) \
        and not task.get("approved")
    if not task.get("enabled", True):
        out["state"] = "paused"
    elif out["needs_approval"]:
        out["state"] = "awaiting_approval"
    elif task.get("paused_reason"):
        out["state"] = "attention"
    else:
        out["state"] = "active"
    return out


def task_views(ctl, now=None):
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return [task_view(ctl, t, now) for t in list_tasks(ctl)]


def set_task_enabled(ctl, task_id, enabled, reason=None):
    """Pause or resume one task without deleting it (cancel keeps the row)."""
    def change(store):
        found = None
        for task in store["tasks"]:
            if isinstance(task, dict) and task.get("id") == str(task_id):
                task["enabled"] = bool(enabled)
                task["updated_at"] = _now_iso()
                if enabled:
                    if task.get("paused_reason") in (
                            "cancelled", "paused by you", "approval revoked"):
                        task["paused_reason"] = ""
                else:
                    task["paused_reason"] = reason \
                        or task.get("paused_reason") or "paused by you"
                found = task
                break
        return found
    found = _mutate_store(ctl, change)
    engine = _jobs(ctl)
    if engine is not None and found is not None and not enabled:
        # Queued work stops with the task; a job already running keeps its
        # lease so its outcome can still be recorded as history, and the
        # version check decides whether it may touch the task's status.
        try:
            engine.cancel(subject="task:%s" % task_id, reason=reason
                          or "task paused")
        except pj.JobStoreError:
            pass
    return task_view(ctl, found) if found is not None else None


def cancel_task(ctl, task_id):
    """Cancel a task's future runs while keeping its history and settings."""
    return set_task_enabled(ctl, task_id, False, reason="cancelled")


def feedback_state(ctl):
    """What a person already said about brief items, keyed by item id."""
    return dict(_load_store(ctl).get("feedback") or {})


def _parse_dt(value):
    if not value:
        return None
    try:
        dt = datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except Exception:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt


def _parse_local_dt(value):
    """Parse a record date; a bare date means local midnight, not UTC.

    A person entering 2026-12-15 means that day where they are. Reading it as
    UTC midnight made an item dated today look overdue for hours in every
    zone west of UTC.
    """
    dt = _parse_dt(value)
    if dt is None:
        return None
    text = str(value)
    if "T" not in text and " " not in text:
        zone = pl.schedule_zone({"timezone": pl.local_zone_name()})
        if zone is not None:
            return dt.replace(tzinfo=zone)
    return dt


def _match_conditions(obj, conditions):
    if conditions is None or conditions == {}:
        return True
    # A non-object condition used to match everything, which turned a
    # malformed trigger into an unbounded one.
    if not isinstance(conditions, dict) or not isinstance(obj, dict):
        return False
    return all(obj.get(k) == v for k, v in conditions.items())


def _fingerprint(value):
    return hashlib.sha1(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _initial_fingerprint(ctl, trigger):
    """Baseline a new event task at creation, so a change right after it is
    not swallowed waiting for a first 'baseline' tick."""
    kind = trigger.get("type")
    if kind == "record":
        rows = ctl._read(trigger.get("tool"))
        if trigger.get("conditions"):
            rows = [r for r in rows
                    if _match_conditions(r, trigger.get("conditions"))]
        return _fingerprint(rows)
    if kind == "mcp":
        import dashboard_connections as dc
        feed = dc.feed(ctl.data, refresh=False)
        entry = next((c for c in feed.get("connections") or []
                      if c.get("id") == trigger.get("connection")), None)
        if entry is None:
            return None
        items = list(entry.get("items") or [])
        if trigger.get("conditions"):
            items = [i for i in items
                     if _match_conditions(i, trigger.get("conditions"))]
        return _fingerprint(items)
    return None


def _initial_fingerprints(ctl, triggers):
    out = {}
    for idx, trig in enumerate(triggers or []):
        if trig.get("type") in ("record", "mcp"):
            try:
                out[str(idx)] = _initial_fingerprint(ctl, trig)
            except Exception:
                out[str(idx)] = None
    return out


def _task_trigger_due(ctl, task, now):
    triggers = _task_triggers(task)
    fps = dict(task.get("fingerprints") or {})
    if not fps and task.get("last_fingerprint") is not None:
        fps["0"] = task.get("last_fingerprint")
    due_indexes = []
    event = {}
    for idx, trigger in enumerate(triggers):
        kind = trigger.get("type")
        key = str(idx)
        if kind == "time":
            schedule = trigger.get("schedule") or task.get("schedule")
            try:
                if pl.is_due({"schedule": schedule},
                             _trigger_last(task, idx), now):
                    due_indexes.append(idx)
            except Exception:
                pass
        elif kind == "record":
            tool = trigger.get("tool")
            try:
                rows = ctl._read(tool)
            except Exception:
                continue
            rows = list(rows or [])
            if trigger.get("conditions"):
                rows = [r for r in rows
                        if _match_conditions(r, trigger.get("conditions"))]
            fp = _fingerprint(rows)
            last = fps.get(key)
            fps[key] = fp
            if last is None:
                continue
            if fp != last:
                due_indexes.append(idx)
                event = {"records": rows, "trigger_index": idx,
                         "trigger_type": "record"}
        elif kind == "mcp":
            try:
                import dashboard_connections as dc
                feed = dc.feed(ctl.data, refresh=False)
            except Exception:
                continue
            entry = next((c for c in feed.get("connections") or []
                          if c.get("id") == trigger.get("connection")), None)
            if entry is None:
                continue
            items = list(entry.get("items") or [])
            if trigger.get("conditions"):
                items = [i for i in items
                         if _match_conditions(i, trigger.get("conditions"))]
            fp = _fingerprint(items)
            last = fps.get(key)
            fps[key] = fp
            if last is None:
                continue
            if fp != last:
                due_indexes.append(idx)
                event = {"items": items, "trigger_index": idx,
                         "trigger_type": "mcp"}
        # api/manual triggers only fire through run_task_now
    update = {}
    if fps:
        update["fingerprints"] = fps
        if "0" in fps:
            update["last_fingerprint"] = fps["0"]
    return bool(due_indexes), event, update, due_indexes


def _task_pipeline(ctl, task):
    recipe = task.get("recipe") or {}
    if recipe.get("kind") == "pipeline":
        try:
            return pl.load_pipeline(ctl, recipe.get("name") or "")
        except Exception:
            return None
    if recipe.get("kind") == "steps":
        return {"name": "task_%s" % task.get("id"), "version": 1,
                "steps": recipe.get("steps") or [], "schedule": None}
    return None


def _recipe_is_read_only(ctl, recipe):
    kind = recipe.get("kind")
    if kind in ("brief", "connection"):
        return True
    if kind == "ask":
        return False
    return not _recipe_needs_approval(ctl, recipe)


def _result_digest(result):
    if not isinstance(result, dict):
        return _safe_text(result)
    for key in ("answer", "value", "message"):
        value = result.get(key)
        if isinstance(value, str) and value.strip():
            return _safe_text(value.strip())
    if isinstance(result.get("records"), list):
        rows = result["records"]
        names = [str(r.get("item") or r.get("title") or r.get("name") or r.get("id"))
                 for r in rows[:5] if isinstance(r, dict)]
        return _safe_text("%d record(s): %s" % (len(rows), ", ".join(names)))
    if isinstance(result.get("record"), dict):
        return _safe_text(json.dumps(result["record"], default=str))
    if result.get("reason"):
        return _safe_text("%s: %s" % (result.get("status"), result["reason"]))
    return _safe_text(json.dumps(result, default=str))


def reasoning_turn(ctl, text):
    """Run a prompt through the model's normal reasoning path and keep the
    structured decision trace. Proactive tasks use this instead of a separate
    shortcut, so route/abstain/repair/gates behave the same as a chat turn."""
    result = ctl.handle(text)
    routed = result.get("tool") if isinstance(result, dict) else None
    events = []
    reasoning = ""
    try:
        from trace_render import compose_trace, format_event_line
        events = compose_trace(text, result, routed=routed)
        reasoning = "\n".join(format_event_line(i, e)
                              for i, e in enumerate(events, 1))
    except Exception:
        events = [{"step": "you", "text": text},
                  {"step": "doorman",
                   "verdict": (result or {}).get("status")
                   if isinstance(result, dict) else "done"}]
        reasoning = "1. you said: %s\n2. doorman: %s" % (
            text, (result or {}).get("status")
            if isinstance(result, dict) else "done")
    status = result.get("status") if isinstance(result, dict) else "done"
    return {
        "status": "done" if status in ("done", "pending_confirm") else "failed",
        "result_status": status,
        "answer": _result_digest(result),
        "result": result,
        "trace": events,
        "reasoning": reasoning,
    }


_RUN_CONTEXT = threading.local()


@contextlib.contextmanager
def _run_context(gate, key):
    """Hand the durable run identity to the recipe runner.

    Kept out of the call signature on purpose: ``_run_task_recipe`` is also a
    seam tests replace with a three-argument function, and a keyword would
    turn every such replacement into a TypeError.
    """
    previous = getattr(_RUN_CONTEXT, "value", None)
    _RUN_CONTEXT.value = (gate, key)
    try:
        yield
    finally:
        _RUN_CONTEXT.value = previous


def _run_task_recipe(ctl, task, now):
    recipe = task.get("recipe") or {}
    kind = recipe.get("kind")
    if kind == "brief":
        return {"status": "done", "brief": brief(ctl, now=now)}
    if kind == "ask":
        return reasoning_turn(ctl, recipe.get("text") or task.get("name") or "")
    if kind == "connection":
        try:
            import dashboard_connections as dc
            feed = dc.feed(ctl.data, refresh=True)
            return {"status": "done", "connections": len(feed.get("connections") or [])}
        except Exception as exc:
            return {"status": "failed", "reason": str(exc)}
    pipe = _task_pipeline(ctl, task)
    if pipe is None:
        return {"status": "failed", "reason": "task pipeline not found"}
    gate, key = getattr(_RUN_CONTEXT, "value", (None, None))
    try:
        # The run ledger is what makes a record mutation exactly-once when a
        # worker dies between the write and its checkpoint: a retry resumes
        # the same run and reconciles the pending intent from the journal.
        return pl.run_pipeline(ctl, pipe, gate=gate, key=key)
    except Exception as exc:
        return {"status": "failed", "reason": str(exc)}


def _safe_run_task_recipe(ctl, task, now):
    """Run one recipe; a broken task must not end the whole tick."""
    try:
        result = _run_task_recipe(ctl, task, now)
    except Exception as exc:
        return {"status": "failed",
                "reason": "%s: %s" % (type(exc).__name__, exc)}
    if not isinstance(result, dict):
        return {"status": "failed", "reason": "recipe returned no result"}
    return result


def _append_notification(ctl, store, kind, title, detail="", status="waiting",
                         source="", item_id=None, bypass_quiet=False,
                         now=None, outbox_key=None):
    notes = store.setdefault("notifications", [])
    if outbox_key:
        # At-least-once outbox delivery: an event that was projected before a
        # crash is recognised by its key even after a person read it, so a
        # retry cannot resurrect an acknowledged notification as a new one.
        for note in notes:
            if isinstance(note, dict) and note.get("outbox") == outbox_key:
                return None
    if source:
        # The same unresolved condition is noticed every tick. One unread
        # notification per source is the signal; a hundred copies are noise.
        for note in reversed(notes):
            if isinstance(note, dict) and note.get("source") == source \
                    and note.get("status") == status and not note.get("read"):
                return None
    nums = [int(str(n.get("id", "n0"))[1:]) for n in notes
            if isinstance(n, dict) and str(n.get("id", "n0"))[1:].isdigit()]
    quiet_until = None
    # An approval request is the one thing quiet hours must not swallow:
    # nothing moves until the person answers it.
    if not bypass_quiet and status != "awaiting_approval":
        end = quiet_window_end(ctl, now)
        quiet_until = end.isoformat(timespec="seconds") if end else None
    at = now or datetime.datetime.now(datetime.timezone.utc)
    if at.tzinfo is None:
        at = at.replace(tzinfo=datetime.timezone.utc)
    note = {
        "id": "n%d" % (max(nums or [0]) + 1),
        "kind": kind,
        "title": _safe_text(title),
        "detail": _safe_text(detail),
        "status": status,
        "source": source,
        "item_id": item_id,
        "at": at.isoformat(timespec="seconds"),
        "read": False,
        "acknowledged": False,
        "quiet_until": quiet_until,
    }
    if outbox_key:
        note["outbox"] = outbox_key
    notes.append(note)
    store["notifications"] = notes[-100:]
    return note


def add_notification(ctl, kind, title, detail="", status="waiting",
                     source="", item_id=None):
    def change(store):
        return _append_notification(ctl, store, kind, title, detail, status,
                                    source, item_id)
    return _mutate_store(ctl, change)


def notifications(ctl, include_read=False, include_quiet=False, now=None):
    now = now or datetime.datetime.now(datetime.timezone.utc)
    rows = [n for n in _load_store(ctl).get("notifications", [])
            if isinstance(n, dict) and (include_read or not n.get("read"))]
    if not include_quiet and in_quiet_hours(ctl, now):
        # A notification raised in quiet hours is kept, not delivered: it
        # appears once the window ends (or quiet hours are switched off)
        # instead of being lost.
        rows = [n for n in rows
                if not (n.get("quiet_until")
                        and (_parse_dt(n.get("quiet_until")) or now) > now)]
    return sorted(rows, key=lambda n: n.get("at") or "", reverse=True)


def mark_notifications_read(ctl, ids=None):
    def change(store):
        wanted = set(ids or [])
        for note in store.get("notifications", []):
            if isinstance(note, dict) and (not wanted
                                           or note.get("id") in wanted):
                note["read"] = True
    _mutate_store(ctl, change)
    return notifications(ctl)


def acknowledge_notifications(ctl, ids=None, dismiss=False):
    """Mark notifications handled (and optionally drop them).

    `read` says a person saw it; `acknowledged` says they dealt with it. The
    brief's waiting queue only keeps unacknowledged items, so acking is what
    makes a notification stop asking for attention.
    """
    def change(store):
        wanted = set(ids or [])
        kept = []
        at = _now_iso()
        for note in store.get("notifications", []):
            if not isinstance(note, dict):
                continue
            if not wanted or note.get("id") in wanted:
                note["read"] = True
                note["acknowledged"] = True
                note["acknowledged_at"] = at
                if dismiss:
                    continue
            kept.append(note)
        store["notifications"] = kept
    _mutate_store(ctl, change)
    return notifications(ctl)


def record_job_runs(ctl, runs):
    """Turn standing-job outcomes into coordinator notifications."""
    added = []
    for run in (runs or {}).get("runs", []) if isinstance(runs, dict) else []:
        if not isinstance(run, dict):
            continue
        status = str(run.get("status") or "done")
        note = add_notification(
            ctl, "job",
            "Job %s %s" % (run.get("job", "?"), run.get("kind", "")),
            "status: %s" % status,
            status=status,
            source="job:%s" % run.get("job", ""))
        if note:
            added.append(note)
    return added


def _daily_budget(settings):
    try:
        return max(0, int(settings.get("rebar_proactive_daily_budget") or 0))
    except (TypeError, ValueError):
        return 0


def validate_daily_budget(value):
    """Normalise a daily run budget, or raise ValueError."""
    if value in (None, ""):
        return 0
    try:
        budget = int(value)
    except (TypeError, ValueError):
        raise ValueError("daily_budget must be an integer")
    if budget < 0:
        raise ValueError("daily_budget must not be negative")
    return budget


def _usage_day(now):
    return now.astimezone().date().isoformat()


def _usage_today(store, now):
    usage = store.get("usage") if isinstance(store.get("usage"), dict) else {}
    day = _usage_day(now)
    if usage.get("day") != day:
        return {"day": day, "runs": 0}
    try:
        runs = int(usage.get("runs") or 0)
    except (TypeError, ValueError):
        runs = 0
    return {"day": day, "runs": max(0, runs)}


def _count_run(store, now):
    usage = _usage_today(store, now)
    usage["runs"] += 1
    store["usage"] = usage


def _find_task(store, task_id):
    return next((t for t in store.get("tasks", [])
                 if isinstance(t, dict) and t.get("id") == task_id), None)


def _running_fresh(task, now):
    running = task.get("_running")
    if not isinstance(running, dict):
        return False
    since = _parse_dt(running.get("since"))
    if since is None:
        return False
    return (now - since).total_seconds() < RUN_STALE_SECONDS


def _seed_trigger_last(task):
    """Migrate a legacy shared last_run onto its first time trigger."""
    triggers = _task_triggers(task)
    stored = dict(task.get("trigger_last_run") or {})
    first_time = next((i for i, t in enumerate(triggers)
                       if t.get("type") == "time"), None)
    if first_time is not None and str(first_time) not in stored \
            and task.get("last_run"):
        stored[str(first_time)] = task["last_run"]
    if stored:
        task["trigger_last_run"] = stored


def _mark_trigger_ran(task, due_indexes, now):
    triggers = _task_triggers(task)
    stored = dict(task.get("trigger_last_run") or {})
    stamp = now.isoformat(timespec="seconds")
    for idx in due_indexes:
        if 0 <= idx < len(triggers) and triggers[idx].get("type") == "time":
            stored[str(idx)] = stamp
    if stored:
        task["trigger_last_run"] = stored


def _append_history(task, result, mode, trigger, now, stale=False):
    entry = {"at": now.isoformat(timespec="seconds"), "mode": mode,
             "status": str(result.get("status") or "failed"),
             "trigger": trigger}
    if stale:
        entry["stale"] = True
    if result.get("reason"):
        entry["reason"] = _safe_text(result["reason"])[:400]
    history = list(task.get("history") or [])
    history.append(entry)
    task["history"] = history[-5:]


def _running_lease_lost(engine, task):
    """True when ``_running`` names a durable job this worker no longer owns.

    A manually written ``_running`` (older stores, tests) has no job id and
    keeps the old time-based meaning; only a lease-backed marker can be
    cleared early, and only because SQLite says the lease is gone.
    """
    running = task.get("_running")
    if engine is None or not isinstance(running, dict) \
            or running.get("job_id") is None:
        return False
    job = engine.get_job(running.get("job_id"))
    if job is None or job.get("state") != pj.LEASED:
        return True
    return job.get("lease_token") != running.get("token")


def _apply_task_outcome(ctl, engine, job, payload, result, now):
    """Project one durable task attempt onto the JSON task store.

    The marker makes the projection idempotent: a crash between applying the
    result and marking the job applied replays it on the next tick without
    appending a second history entry or counting the run twice.
    """
    task_id = payload.get("task_id")
    mode = payload.get("mode") or "act"
    trigger = payload.get("trigger") or "auto"
    due_indexes = payload.get("due_indexes") or []
    before_fps = payload.get("before_fps") or {}
    task_version = int(payload.get("task_version") or 0)
    status = str((result or {}).get("status") or "failed")
    inner = (result or {}).get("result") or {}
    durable = job.get("id") is not None
    marker = "%s:%s" % (job.get("id"), job.get("attempts"))
    with _store_lock(ctl):
        store = _load_store(ctl)
        task = _find_task(store, task_id)
        if task is None:
            pass
        elif durable and task.get("_applied_job") == marker:
            pass
        else:
            running = task.get("_running")
            if isinstance(running, dict) and running.get("job_id") == job.get("id"):
                task.pop("_running", None)
            if int(task.get("version") or 0) != task_version:
                # The task was edited while it ran. Its new definition owns
                # the status fields; the run only leaves history.
                _append_history(task, inner, mode, trigger, now, stale=True)
                task["last_status"] = "stale"
            else:
                _apply_task_result(task, inner, mode, trigger=trigger, now=now)
                if status == "done":
                    _mark_trigger_ran(task, due_indexes, now)
                else:
                    # The event that failed is not consumed: it is retried
                    # (and eventually auto-paused) rather than vanishing.
                    task["fingerprints"] = before_fps
                    task["last_fingerprint"] = before_fps.get("0")
                _count_run(store, now)
            if durable:
                task["_applied_job"] = marker
            _save_store(ctl, store)
    if durable and engine is not None:
        engine.mark_applied(job.get("id"), now=now)


def _apply_pending_jobs(ctl, engine, now):
    """Project succeeded jobs whose JSON update a crash interrupted."""
    if engine is None:
        return 0
    applied = 0
    try:
        rows = engine.pending_apply(limit=20)
    except pj.JobStoreError:
        return 0
    for job in rows:
        payload = job.get("payload") or {}
        result = job.get("result") or {}
        if job.get("kind") == "task":
            _apply_task_outcome(ctl, engine, job, payload, result, now)
            applied += 1
            continue
        if job.get("kind") == "pipeline" and payload.get("pattern_id"):
            run_at = _parse_dt(result.get("run_at")) or now
            _apply_pipeline_outcome(
                ctl, payload.get("pattern_id"), payload.get("pipeline"),
                payload.get("pipeline_version"),
                payload.get("before_last_run"), result.get("result") or {},
                run_at, strict_slot=True)
            engine.mark_applied(job.get("id"), now=now)
            applied += 1
            continue
        else:
            engine.mark_applied(job.get("id"), now=now)
    return applied


def _task_outbox(task_id, name, job, status, reason):
    return {"topic": "notification",
            "dedupe_key": "task:%s:fail:%s:%s" % (
                task_id, (job or {}).get("id"), (job or {}).get("attempts")),
            "payload": {"kind": "notification", "note_kind": "task",
                        "title": "Task failed: %s" % name,
                        "detail": str(reason or status),
                        "status": status,
                        "source": "task:%s" % task_id,
                        "item_id": "task:%s" % task_id}}


def _tick_tasks(ctl, now, mode):
    settings = _settings(ctl)
    budget = _daily_budget(settings)
    quotas = _job_quotas(ctl)
    actions = []
    engine = _jobs(ctl)
    if engine is not None:
        try:
            engine.recover_expired(now=now)
        except pj.JobStoreError:
            engine = None
        if engine is not None:
            try:
                engine.prune(now=now)
            except pj.JobStoreError:
                pass
            _apply_pending_jobs(ctl, engine, now)
    task_ids = [t.get("id") for t in _load_store(ctl).get("tasks", [])
                if isinstance(t, dict) and t.get("id")
                and t.get("enabled", True)]
    for task_id in task_ids:
        claimed = None
        with _store_lock(ctl):
            store = _load_store(ctl)
            task = _find_task(store, task_id)
            if task is None or not task.get("enabled", True):
                continue
            if _running_fresh(task, now):
                if not _running_lease_lost(engine, task):
                    continue
                # A worker died between claiming and saving: its lease is
                # gone, so the marker is stale rather than a reason to wait
                # out the old hour-long timeout.
                task.pop("_running", None)
                _save_store(ctl, store)
            _seed_trigger_last(task)
            before_fps = dict(task.get("fingerprints") or {})
            due, event, update, due_indexes = _task_trigger_due(ctl, task, now)
            if not due:
                if update:
                    task.update(update)
                    _save_store(ctl, store)
                continue
            key = _task_job_key(task, due_indexes, update)
            if engine is not None:
                try:
                    superseded = engine.cancel_other_keys(
                        "task:%s" % task_id, key, reason="superseded",
                        now=now)
                    if superseded:
                        engine.cancel_orphan_approvals(
                            "task:%s" % task_id, reason="task edited", now=now)
                except pj.JobStoreError:
                    pass
            payload = {"task_id": task_id, "mode": mode,
                       "trigger": "auto",
                       "task_version": int(task.get("version") or 0),
                       "due_indexes": list(due_indexes),
                       "before_fps": before_fps,
                       "name": task.get("name"),
                       "slot": _task_slot(task, due_indexes, update)}
            if task.get("requires_approval") and not task.get("approved"):
                # Never consume the trigger here: the event that woke the task
                # must still be there after the person approves it.
                job = _enqueue_task_job(engine, task, key, payload, now, quotas)
                if engine is not None and job and job.get("id") \
                        and job.get("state") in pj.ACTIVE_STATES:
                    try:
                        engine.ensure_approval(
                            "task:%s" % task_id, key,
                            title="Task needs approval: %s" % task.get("name"),
                            detail="Approve this task to let it run.",
                            payload={"task_id": task_id, "job_id": job.get("id")},
                            job_id=job.get("id"), now=now)
                    except pj.JobStoreError:
                        pass
                task["last_status"] = "awaiting_approval"
                task["paused_reason"] = "requires approval"
                task["updated_at"] = _now_iso()
                _append_notification(
                    ctl, store, "task",
                    "Task needs approval: %s" % task.get("name"),
                    "Switch to act and approve this task to let it run.",
                    status="awaiting_approval",
                    source="task:%s" % task_id, item_id="task:%s" % task_id,
                    bypass_quiet=True, now=now)
                _save_store(ctl, store)
                actions.append({"id": task_id, "name": task.get("name"),
                                "action": "awaiting_approval",
                                "status": "awaiting_approval"})
                continue
            if mode == "prepare" and not _recipe_is_read_only(
                    ctl, task.get("recipe") or {}):
                pipe = _task_pipeline(ctl, task)
                verdict = pl.validate_pipeline(pipe) if pipe else {
                    "valid": False, "violations": ["pipeline not found"]}
                task["last_status"] = "prepared"
                task["paused_reason"] = "requires act"
                _save_store(ctl, store)
                actions.append({"id": task_id, "name": task.get("name"),
                                "action": "prepared", "status": "prepared",
                                "valid": bool(verdict.get("valid")),
                                "violations": verdict.get("violations") or []})
                continue
            usage = _usage_today(store, now)
            if budget and usage["runs"] >= budget:
                actions.append({"id": task_id, "name": task.get("name"),
                                "action": "deferred", "status": "budget"})
                continue
            job = _enqueue_task_job(engine, task, key, payload, now, quotas)
            note = _job_action(job)
            if note is not None:
                actions.append(note)
                continue
            if engine is not None:
                if job is None:
                    continue
                if job.get("state") not in (pj.PENDING,):
                    # Already run, dead, superseded or waiting: the JSON
                    # projection is brought up to date by _apply_pending_jobs.
                    continue
                try:
                    claims = engine.claim(_worker_id(), 1,
                                          job_id=job.get("id"), now=now,
                                          quotas=quotas)
                except pj.JobStoreError:
                    claims = []
                if not claims:
                    continue
                job = claims[0]
                token = job.get("lease_token")
            else:
                job = None
                token = os.urandom(8).hex()
            task["_running"] = {
                "token": token,
                "since": now.isoformat(timespec="seconds"),
                "job_id": job.get("id") if job else None,
                "fence": job.get("fence") if job else None}
            if update:
                task.update(update)
            _save_store(ctl, store)
            claimed = (job, dict(task), before_fps, due_indexes, payload)
        if claimed is None:
            continue
        job, snapshot, before_fps, due_indexes, payload = claimed
        gate = None
        if job is not None:
            gate = run_ledger.RunGate(getattr(ctl, "data", ".") or ".",
                                      "task_%s" % task_id)
            run_key = run_ledger.slot_key("task", task_id,
                                         job.get("dedupe_key"))
        else:
            run_key = None
        try:
            with _run_context(gate, run_key):
                result = _safe_run_task_recipe(ctl, snapshot, now)
        finally:
            # A failed or paused run leaves the ledger run open; the flock it
            # holds must not outlive this attempt or the next retry from
            # another thread waits forever.
            if gate is not None:
                gate.release()
        status = str(result.get("status") or "failed")
        if engine is not None and job is not None:
            outbox = ([_task_outbox(task_id, snapshot.get("name"), job,
                                    status, result.get("reason") or status)]
                      if status != "done" else [])
            try:
                if status == "done":
                    outcome = engine.complete(
                        job["id"], job["lease_token"], job["fence"],
                        {"status": status, "result": result}, outbox=outbox,
                        now=now)
                else:
                    outcome = engine.fail(
                        job["id"], job["lease_token"], job["fence"],
                        result.get("reason") or status, retryable=True,
                        outbox=outbox, now=now)
            except pj.JobStoreError as exc:
                sys.stderr.write("rebar: proactive job finish failed (%s)\n"
                                 % exc)
                outcome = {"ok": True}
            if not outcome.get("ok") \
                    and outcome.get("reason") in ("stale_lease", "cancelled"):
                actions.append({"id": task_id, "name": snapshot.get("name"),
                                "action": "act", "status": "superseded"})
                continue
        _apply_task_outcome(ctl, engine, job or {}, payload,
                            {"status": status, "result": result}, now)
        actions.append({"id": task_id, "name": snapshot.get("name"),
                        "action": "act", "status": status})
        pl.record_entry(ctl, {
            "tool": "proactive_task", "action": "run",
            "args": {"task": task_id},
            "status": status,
            "result": _safe_text(json.dumps(result, default=str))[:500]})
        if status != "done" and engine is None:
            add_notification(
                ctl, "task", "Task failed: %s" % snapshot.get("name"),
                str(result.get("reason") or status),
                status=status, source="task:%s" % task_id,
                item_id="task:%s" % task_id)
    if engine is not None:
        _deliver_outbox(ctl, engine, now=now, limit=20)
    return actions


def _apply_task_result(task, result, mode, trigger="auto", now=None):
    now = now or datetime.datetime.now(datetime.timezone.utc)
    status = str(result.get("status") or "failed")
    task["last_run"] = now.isoformat(timespec="seconds")
    task["last_status"] = status
    if result.get("reasoning"):
        task["last_reasoning"] = _safe_text(result["reasoning"])[:2000]
    if result.get("answer"):
        task["last_answer"] = _safe_text(result["answer"])[:1200]
    task["last_result"] = _safe_text(json.dumps(result, default=str)[:1200])
    task["paused_reason"] = "" if status == "done" else str(
        result.get("reason") or status)
    hist = list(task.get("history") or [])
    entry = {"at": now.isoformat(timespec="seconds"), "mode": mode,
             "status": status, "trigger": trigger}
    if result.get("answer"):
        entry["answer"] = _safe_text(result["answer"])[:600]
    if result.get("reasoning"):
        entry["reasoning"] = _safe_text(result["reasoning"])[:1200]
    if result.get("reason") or task["paused_reason"]:
        entry["reason"] = _safe_text(
            result.get("reason") or task["paused_reason"])[:400]
    hist.append(entry)
    task["history"] = hist[-5:]
    if status == "done":
        task["consecutive_failures"] = 0
    else:
        fails = int(task.get("consecutive_failures") or 0) + 1
        task["consecutive_failures"] = fails
        if fails >= 3:
            task["enabled"] = False
            task["paused_reason"] = "auto-paused after 3 failures"
    return status


def run_task_now(ctl, task_id, now=None):
    """Run one proactive task immediately (Claude-style Run now / API trigger).

    Approval gates still apply, and a task that has been auto-paused can be
    run now to verify it without re-enabling its schedule.
    """
    now = now or datetime.datetime.now(datetime.timezone.utc)
    task_id = str(task_id)
    token = os.urandom(8).hex()
    engine = _jobs(ctl)
    if engine is not None:
        try:
            engine.recover_expired(now=now)
            _apply_pending_jobs(ctl, engine, now)
        except pj.JobStoreError:
            engine = None
    job = None
    run_key = None
    with _store_lock(ctl):
        store = _load_store(ctl)
        task = _find_task(store, task_id)
        if task is None:
            return None
        if _running_fresh(task, now):
            # The tick (or another click) is already running this task. A
            # second concurrent run would apply its write twice.
            if not _running_lease_lost(engine, task):
                return {"id": task_id, "action": "run_now",
                        "status": "busy"}
            task.pop("_running", None)
        if task.get("requires_approval") and not task.get("approved"):
            approval_key = "task:%s:run_now:approval:v%s:g%s" % (
                task_id, task.get("version", 0),
                int(task.get("consecutive_failures") or 0))
            if engine is not None:
                try:
                    queued = engine.enqueue(
                        "task", approval_key,
                        {"task_id": task_id, "mode": _mode(ctl),
                         "run_now": True, "trigger": "run_now",
                         "task_version": int(task.get("version") or 0),
                         "due_indexes": [],
                         "before_fps": dict(task.get("fingerprints") or {})},
                        subject="task:%s" % task_id,
                        entity_version=int(task.get("version") or 0), now=now)
                    engine.ensure_approval(
                        "task:%s" % task_id, approval_key,
                        title="Task needs approval: %s" % task.get("name"),
                        detail="Approve this task before running it.",
                        payload={"task_id": task_id,
                                 "job_id": queued["job"]["id"]},
                        job_id=queued["job"]["id"], now=now)
                except pj.JobStoreError:
                    pass
            task["last_status"] = "awaiting_approval"
            task["paused_reason"] = "requires approval"
            _append_notification(
                ctl, store, "task",
                "Task needs approval: %s" % task.get("name"),
                "Approve this task before running it.",
                status="awaiting_approval",
                source="task:%s" % task_id, item_id="task:%s" % task_id,
                bypass_quiet=True, now=now)
            _save_store(ctl, store)
            return {"id": task_id, "action": "run_now",
                    "status": "awaiting_approval"}
        _seed_trigger_last(task)
        if engine is not None:
            run_key = "task:%s:run_now:%s" % (task_id, os.urandom(8).hex())
            queued = _enqueue_task_job(
                engine, task, run_key,
                {"task_id": task_id, "mode": _mode(ctl), "run_now": True,
                 "trigger": "run_now",
                 "task_version": int(task.get("version") or 0),
                 "due_indexes": [],
                 "before_fps": dict(task.get("fingerprints") or {})},
                now, _job_quotas(ctl))
            claims = []
            if queued and queued.get("id") and queued.get("state") == pj.PENDING:
                try:
                    claims = engine.claim(_worker_id(), 1,
                                          job_id=queued["id"], now=now)
                except pj.JobStoreError:
                    claims = []
            if not claims:
                if queued and queued.get("state") == "quota":
                    return {"id": task_id, "action": "run_now",
                            "status": "quota", "reason": queued.get("reason")}
                return {"id": task_id, "action": "run_now", "status": "busy"}
            job = claims[0]
            token = job["lease_token"]
        task["_running"] = {
            "token": token,
            "since": now.isoformat(timespec="seconds"),
            "job_id": job.get("id") if job else None,
            "fence": job.get("fence") if job else None}
        _save_store(ctl, store)
        snapshot = dict(task)
    gate = None
    if job is not None:
        gate = run_ledger.RunGate(getattr(ctl, "data", ".") or ".",
                                  "task_%s_run_now" % task_id)
    try:
        with _run_context(gate, run_key):
            result = _safe_run_task_recipe(ctl, snapshot, now)
    finally:
        if gate is not None:
            gate.release()
    status = str(result.get("status") or "failed")
    out = {"id": task_id, "action": "run_now", "status": status}
    accepted = True
    if engine is not None and job is not None:
        try:
            if status == "done":
                outcome = engine.complete(
                    job["id"], job["lease_token"], job["fence"],
                    {"status": status, "result": result}, now=now)
            else:
                outcome = engine.fail(
                    job["id"], job["lease_token"], job["fence"],
                    result.get("reason") or status, retryable=True, now=now)
            accepted = bool(outcome.get("ok"))
        except pj.JobStoreError:
            accepted = True
    with _store_lock(ctl):
        store = _load_store(ctl)
        task = _find_task(store, task_id)
        if task is None:
            out["deleted"] = True
        elif not accepted:
            out["superseded"] = True
        elif (task.get("_running") or {}).get("token") == token:
            task.pop("_running", None)
            if int(task.get("version") or 0) != int(
                    snapshot.get("version") or 0):
                # An edit landed while the run was in flight: its fields win,
                # and the run is kept only as history.
                _append_history(task, result, _mode(ctl), "run_now", now,
                                stale=True)
                out["stale"] = True
            else:
                status = _apply_task_result(task, result, _mode(ctl),
                                            trigger="run_now", now=now)
                out["status"] = status
                _count_run(store, now)
                if task.get("last_answer"):
                    out["answer"] = task["last_answer"]
                if task.get("last_reasoning"):
                    out["reasoning"] = task["last_reasoning"]
                if status != "done":
                    _append_notification(
                        ctl, store, "task",
                        "Task failed: %s" % task.get("name"),
                        str(task.get("paused_reason") or result.get("reason")
                            or status),
                        status=status, source="task:%s" % task_id,
                        item_id="task:%s" % task_id, now=now)
            _save_store(ctl, store)
    if engine is not None and job is not None:
        try:
            engine.mark_applied(job["id"], now=now)
            _deliver_outbox(ctl, engine, now=now)
        except pj.JobStoreError:
            pass
    pl.record_entry(ctl, {
        "tool": "proactive_task", "action": "run_now",
        "args": {"task": task_id},
        "status": status,
        "result": _safe_text(json.dumps(result, default=str))[:500]})
    return out


def _hidden_by_feedback(store, item_id, now):
    fb = (store.get("feedback") or {}).get(item_id)
    if not isinstance(fb, dict):
        return False
    signal = fb.get("signal")
    if signal in ("dismiss", "not_useful"):
        return True
    if signal == "snooze":
        until = _parse_dt(fb.get("until"))
        if until is not None and until > now:
            return True
    return False


def _category_muted(store, category, now):
    if not category:
        return False
    until = ((store.get("prefs") or {}).get("category_muted_until") or {}).get(category)
    dt = _parse_dt(until)
    return dt is not None and dt > now


def brief(ctl, now=None):
    """Deterministic, source-cited proactive brief for the overview panel."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    store = _load_store(ctl)
    sections = {"needs_attention": [], "upcoming": [], "waiting": [],
                "suggestions": []}

    def add(section, item):
        item_id = item.get("id") or ""
        if _hidden_by_feedback(store, item_id, now):
            return False
        if _category_muted(store, item.get("reason") or item.get("category") or "", now):
            return False
        item["title"] = _safe_text(item.get("title") or "")
        item["detail"] = _safe_text(item.get("detail") or "")
        sections[section].append(item)
        return True

    groups = {}

    def add_grouped(section, item, key):
        existing = groups.get((section, key))
        if existing is not None:
            existing["_count"] = existing.get("_count", 1) + 1
            existing["detail"] = _safe_text(
                "%s · %d records" % (existing.get("_base_detail") or
                                     existing.get("detail"), existing["_count"]))
            return
        if add(section, item):
            item["_count"] = 1
            item["_base_detail"] = item.get("detail") or ""
            groups[(section, key)] = item

    # Dated records from every record tool.
    for tool, spec in (getattr(ctl, "tools", {}) or {}).items():
        fields = spec.get("fields") or {}
        date_fields = [f for f, t in fields.items() if str(t) == "date"]
        if not date_fields:
            continue
        try:
            rows = ctl._read(tool)
        except Exception:
            continue
        for rec in rows:
            if not isinstance(rec, dict):
                continue
            for field in date_fields:
                dt = _parse_local_dt(rec.get(field))
                if dt is None:
                    continue
                days = (dt - now).total_seconds() / 86400.0
                title = rec.get("item") or rec.get("title") or \
                    rec.get("name") or "%s %s" % (tool, rec.get("id", ""))
                date_text = str(rec.get(field))
                key = (tool, field, str(title), date_text)
                stable = hashlib.sha1(
                    "|".join(key).encode("utf-8")).hexdigest()[:10]
                item = {
                    "id": "record-group:%s:%s:%s" % (tool, stable, field),
                    "title": title,
                    "detail": "%s · %s" % (tool, field),
                    "date": date_text,
                    "source": "%s:%s" % (tool, rec.get("id", "")),
                    "reason": "overdue" if days < 0 else "due soon",
                }
                if days < 0 and days >= -30:
                    add_grouped("needs_attention",
                                dict(item, reason="overdue"), key)
                elif 0 <= days <= 3:
                    add_grouped("needs_attention",
                                dict(item, reason="due soon"), key)
                elif 3 < days <= 7:
                    add_grouped("upcoming", dict(item, reason="upcoming"), key)

    # Dated items from MCP connections (cached feed only; never blocks the brief).
    try:
        import dashboard_connections as dc
        feed = dc.feed(ctl.data, refresh=False)
        for entry in feed.get("connections") or []:
            for item in entry.get("items") or []:
                dt = _parse_local_dt(item.get("date"))
                if dt is None:
                    continue
                days = (dt - now).total_seconds() / 86400.0
                if -30 <= days <= 7:
                    add("needs_attention" if days <= 3 else "upcoming", {
                        "id": "connection:%s:%s" % (entry.get("id"), item.get("id") or item.get("title")),
                        "title": item.get("title") or "Connected item",
                        "detail": entry.get("title") or entry.get("name") or "connection",
                        "date": item.get("date"),
                        "source": "connection:%s" % entry.get("id"),
                        "reason": "from connected tool",
                    })
    except Exception:
        pass

    # Waiting-on-you: unread notifications plus tasks paused for approval.
    for note in notifications(ctl, now=now):
        add("waiting", {
            "id": "notification:%s" % note.get("id"),
            "title": note.get("title") or "Notification",
            "detail": note.get("detail") or note.get("status") or "",
            "date": note.get("at"),
            "source": note.get("source") or "notification",
            "reason": note.get("status") or "waiting",
        })
    for task in store.get("tasks", []):
        if isinstance(task, dict) and task.get("paused_reason"):
            add("waiting", {
                "id": "task:%s" % task.get("id"),
                "title": task.get("name") or "Proactive task",
                "detail": task.get("paused_reason"),
                "date": task.get("last_run"),
                "source": "task:%s" % task.get("id"),
                "reason": task.get("paused_reason"),
            })

    # Pattern suggestions, same cards the widget already understands.
    try:
        for card in cards(ctl):
            if card.get("state") in ("scheduled", "approved"):
                continue
            step_text = " → ".join("%s.%s" % (s.get("tool"), s.get("action"))
                                   for s in card.get("steps") or [])
            add("suggestions", {
                "id": "pattern:%s" % card.get("id"),
                "title": step_text or "Recurring pattern",
                "detail": "%d times · %d%% success" % (
                    card.get("count", 0),
                    round((card.get("success_rate") or 0) * 100)),
                "date": card.get("last_seen"),
                "source": "proactive_patterns",
                "reason": card.get("confidence") or "pattern",
                "pattern_id": card.get("id"),
            })
    except Exception:
        pass

    for key in sections:
        if key == "needs_attention":
            sections[key].sort(key=lambda i: i.get("date") or "")
        elif key == "upcoming":
            sections[key].sort(key=lambda i: i.get("date") or "")
        sections[key] = sections[key][:8]
        for item in sections[key]:
            item.pop("_count", None)
            item.pop("_base_detail", None)
    return {
        "generated_at": now.isoformat(timespec="seconds"),
        "sections": sections,
        "counts": {k: len(v) for k, v in sections.items()},
        "muted_categories": sorted(
            k for k, v in ((store.get("prefs") or {}).get(
                "category_muted_until") or {}).items()
            if (_parse_dt(v) or now) > now),
    }


def record_feedback(ctl, item_id, signal, category=None, until=None):
    signal = str(signal or "").strip().lower()
    if signal not in ("useful", "not_useful", "dismiss", "snooze"):
        raise ValueError("signal must be useful, not_useful, dismiss or snooze")
    item_id = str(item_id or "").strip()
    if not item_id:
        raise ValueError("item_id is required")

    def change(store):
        now = datetime.datetime.now(datetime.timezone.utc)
        snooze_until = until
        if signal == "snooze" and not snooze_until:
            snooze_until = (now + datetime.timedelta(days=1)).isoformat(
                timespec="seconds")
        entry = {"signal": signal, "category": category or "",
                 "at": now.isoformat(timespec="seconds")}
        if snooze_until:
            entry["until"] = snooze_until
        feedback = store.setdefault("feedback", {})
        feedback[item_id] = entry
        if len(feedback) > FEEDBACK_MAX:
            # Feedback is per item id and was never pruned; a long-lived
            # workspace grew the file without bound.
            keep = sorted(feedback.items(),
                          key=lambda kv: str((kv[1] or {}).get("at") or ""))
            store["feedback"] = dict(keep[-FEEDBACK_MAX:])
        prefs = store.setdefault("prefs", {})
        if category:
            if signal in ("not_useful", "dismiss"):
                counts = prefs.setdefault("category_dismissals", {})
                counts[category] = counts.get(category, 0) + 1
                if counts[category] >= 3:
                    muted = (now + datetime.timedelta(days=7)).isoformat(
                        timespec="seconds")
                    prefs.setdefault("category_muted_until",
                                     {})[category] = muted
            elif signal == "useful":
                (prefs.get("category_dismissals") or {}).pop(category, None)
                (prefs.get("category_muted_until") or {}).pop(category, None)
        return entry

    return _mutate_store(ctl, change)
