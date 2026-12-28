"""The locked tick loop, quiet-hours and trigger validation, task persistence."""
from core_py.loud import fell_back as _fell_back
import datetime

import json

import pipeline as pl

import proactive_jobs as pj

import run_ledger
from .storage import TASKS_MAX, TRIGGERS_MAX, _clock_minutes, _jobs, _load_state, _mutate_store, _task_triggers, _tick_lock, _worker_id, _zone
from .detection import _apply_pipeline_outcome, _fingerprint, _match_conditions, _mode, _now_iso, _parse_dt, _update_state, add_notification
from .runtime import _recipe_needs_approval
from .outcomes import _tick_tasks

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
            _fell_back()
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
            _fell_back()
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
                _fell_back()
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
        # The version is part of the slot's identity: the job key already
        # carries it, and without it an edited pipeline resumed the old
        # run's stored step results (skipping every reused step id) or was
        # reported "already ran" and its slot consumed without executing.
        key = run_ledger.slot_key(st["pipeline"], pipe.get("version") or 0,
                                  st.get("last_run") or "never")
        try:
            result = pl.run_pipeline(ctl, pipe, specs=specs, results=prior,
                                     gate=gate, key=key)
        except Exception as e:
            _fell_back()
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
            raw_args = recipe.get("args")
            if raw_args is not None and not isinstance(raw_args, dict):
                raise ValueError("query recipe args must be an object")
            return {"kind": "steps", "steps": [{
                "id": "s1", "tool": recipe.get("tool"),
                "action": recipe.get("action") or "query",
                "args": dict(raw_args or {}),
                "depends_on": [], "on_result": "stop"}]}
        if kind in ("ask", "reason", "prompt"):
            return {"kind": "ask",
                    "text": str(recipe.get("text") or recipe.get("prompt") or "").strip(),
                    "requires_approval": recipe.get("requires_approval", True)}
        if kind in ("brief", "pipeline", "steps", "connection"):
            return dict(recipe, kind=kind)
    return {"kind": "brief"}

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
                _fell_back()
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
                _fell_back()
                out[str(idx)] = None
    return out
