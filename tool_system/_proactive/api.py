"""Public task views, enablement, on-demand runs and feedback."""
from core_py.loud import fell_back as _fell_back
import datetime

import json

import os

import pipeline as pl

import proactive_jobs as pj

import run_ledger
from .storage import FEEDBACK_MAX, _enqueue_task_job, _job_quotas, _jobs, _load_store, _mutate_store, _safe_text, _save_store, _store_lock, _trigger_last, _worker_id
from .detection import _append_notification, _deliver_outbox, _mode, _now_iso, _parse_dt, add_notification
from .runtime import _count_run, _find_task, _run_context, _running_fresh, _running_lease_lost, _safe_run_task_recipe, _seed_trigger_last, notifications
from .outcomes import _append_history, _apply_pending_jobs, _apply_task_result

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
            _fell_back()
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

def _wanted_note_ids(ids):
    """The id filter for a notification call, or None for "all of them".

    An explicit list means exactly its ids. It used to mean every
    notification when it was empty, so an empty list silently cleared the
    whole queue, and one malformed id (a dict is unhashable) was a 500.
    """
    if ids is None:
        return None
    raw = ids if isinstance(ids, (list, tuple, set)) else [ids]
    return {str(i) for i in raw if isinstance(i, (str, int))}

def mark_notifications_read(ctl, ids=None):
    def change(store):
        wanted = _wanted_note_ids(ids)
        for note in store.get("notifications", []):
            if isinstance(note, dict) and (wanted is None
                                           or str(note.get("id")) in wanted):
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
        wanted = _wanted_note_ids(ids)
        kept = []
        at = _now_iso()
        for note in store.get("notifications", []):
            if not isinstance(note, dict):
                continue
            if wanted is None or str(note.get("id")) in wanted:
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

def record_feedback(ctl, item_id, signal, category=None, until=None):
    signal = str(signal or "").strip().lower()
    if signal not in ("useful", "not_useful", "dismiss", "snooze"):
        raise ValueError("signal must be useful, not_useful, dismiss or snooze")
    item_id = str(item_id or "").strip()
    if not item_id:
        raise ValueError("item_id is required")
    if category is not None and not isinstance(category, str):
        raise ValueError("category must be a string")
    if until is not None and _parse_dt(until) is None:
        raise ValueError("until must be an ISO timestamp")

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
