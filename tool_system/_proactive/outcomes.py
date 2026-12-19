"""Task and pipeline outcome application, pending jobs and the task outbox."""
import datetime

import json

import os

import sys

import pipeline as pl

import proactive_jobs as pj

import run_ledger
from .storage import _enqueue_task_job, _job_action, _job_quotas, _jobs, _load_store, _safe_text, _save_store, _settings, _store_lock, _task_job_key, _task_slot, _worker_id
from .detection import _append_notification, _apply_pipeline_outcome, _deliver_outbox, _now_iso, _parse_dt, _task_trigger_due, add_notification
from .runtime import _count_run, _daily_budget, _find_task, _mark_trigger_ran, _recipe_is_read_only, _run_context, _running_fresh, _running_lease_lost, _safe_run_task_recipe, _seed_trigger_last, _task_pipeline, _usage_today

def _append_history(task, result, mode, trigger, now, stale=False):
    """Append one attempt to the task's history, keeping only the newest five."""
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
    # The fence, not the attempt count: reopen resets attempts, so a
    # reopened job's first new attempt reused the old marker and its result
    # was discarded as "already applied". The fence only grows.
    marker = "%s:%s" % (
        job.get("id"),
        job.get("fence") if job.get("fence") is not None
        else job.get("attempts"))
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
            # An unknown or already-projected kind is marked applied so it
            # cannot be replayed on every tick.
            engine.mark_applied(job.get("id"), now=now)
    return applied

def _task_outbox(task_id, name, job, status, reason):
    """The failure notification for one attempt; the dedupe key is per attempt."""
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
    """Claim and run due tasks once, then project their outcomes.

    Recipes run outside the store lock: claiming is short, a turn is not. At
    most one attempt per task is started per tick, and the durable job row is
    what prevents a second worker from running the same slot.
    """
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
                running = task.get("_running") or {}
                stale_job = (engine.get_job(running.get("job_id"))
                             if engine is not None
                             and running.get("job_id") is not None else None)
                if stale_job is not None \
                        and stale_job.get("state") != pj.SUCCEEDED \
                        and "before_fps" in (stale_job.get("payload") or {}):
                    # The event fingerprints were advanced and saved before
                    # the run, so a crash in between consumed the trigger
                    # without a result and left its job pending forever.
                    # Restoring them makes the same slot due again, and the
                    # pending row is reused rather than duplicated.
                    task["fingerprints"] = dict(
                        stale_job["payload"].get("before_fps") or {})
                    task["last_fingerprint"] = task["fingerprints"].get("0")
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
                if job.get("state") in (pj.DEAD, pj.FAILED, pj.CANCELLED):
                    # Pausing a task cancels its queued job and an approval
                    # keeps the row; resuming used to leave it cancelled
                    # forever, so the due trigger could never run again for
                    # the same slot. Reopening keeps the idempotency key.
                    job = engine.reopen(job["id"], now=now)
                    if not job or job.get("state") != pj.PENDING:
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
        # The store lock ends with the block above; the recipe below may take
        # minutes and must not block other tasks or the server's UI reads.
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
    """Project one attempt onto the task and auto-pause after three failures."""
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
