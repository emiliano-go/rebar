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

import pipeline as pl
import run_ledger

STATE_NAME = "proactive_state.json"
TASKS_NAME = "proactive_tasks.json"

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
    state = _load_state(ctl)
    out = []
    changed = False
    for cand in detect(entries):
        stored = state.get(cand["id"], {})
        level = stored.get("state") or cand["confidence"]
        if level == "established" and not stored.get("state"):
            level = "suggested"
            state[cand["id"]] = {"state": "suggested"}
            changed = True
        card = dict(cand)
        card["state"] = level
        card["pipeline"] = stored.get("pipeline")
        card["approved"] = stored.get("state") == "approved" or level == "approved"
        card["scheduled"] = stored.get("state") == "scheduled"
        card["last_run"] = stored.get("last_run")
        card["schedule"] = stored.get("schedule")
        out.append(card)
    if changed:
        _save_state(ctl, state)
    return out


def approve(ctl, pattern_id, entries=None):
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
    state = _load_state(ctl)
    state[pattern_id] = {"state": "scheduled", "pipeline": pipe["name"],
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
    with _tick_lock(ctl):
        return _tick_locked(ctl, specs, now, mode)


def _tick_locked(ctl, specs, now, mode):
    state = _load_state(ctl)
    actions = []
    changed = False
    for pid, st in sorted(state.items()):
        if not isinstance(st, dict):
            continue
        if st.get("state") != "scheduled" or not st.get("pipeline"):
            continue
        try:
            pipe = pl.load_pipeline(ctl, st["pipeline"])
        except Exception:
            continue
        try:
            due = pl.is_due(pipe, st.get("last_run"), now)
        except Exception:
            due = False
        if not due and st.get("pending"):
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
        resumed = st.get("pending")
        prior = dict(resumed.get("results") or {}) if resumed else None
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
        entry = {"id": pid, "pipeline": st["pipeline"], "action": "act",
                 "status": result.get("status")}
        actions.append(entry)
        if result.get("status") == "awaiting_harness":
            # A run that stopped for the harness has not happened yet. Keeping
            # its pending call only in the transient tick reply lost it on the
            # next tick and let a loop pipeline advance last_run as if it had
            # run, so the pause a person is expected to resolve never came back.
            st["pending"] = {"call": result.get("call"),
                             "pending": result.get("pending"),
                             "due": st.get("last_run"),
                             "results": result.get("results") or {}}
            entry["pending_call"] = result.get("call")
            state[pid] = st
            changed = True
            continue
        if result.get("status") == "awaiting_harness" and prior is not None \
                and resumed.get("pending") == result.get("pending"):
            # the same harness step is still unanswered: keep waiting rather
            # than re-pausing forever or losing the stored progress
            entry["still_waiting"] = True
            continue
        if result.get("status") != "failed":
            # A failed run leaves the slot due, so the next tick retries it
            # instead of marking it done and never running it again.
            st.pop("pending", None)
            st["last_run"] = now.isoformat(timespec="seconds")
            state[pid] = st
            changed = True
        pl.record_entry(ctl, {"tool": "pipeline", "action": "run",
                              "args": {"pipeline": st["pipeline"]},
                              "status": result.get("status"),
                              "result": str(result.get("reason")
                                            or result.get("status"))[:500]})
    if changed:
        _save_state(ctl, state)
    actions.extend(_tick_tasks(ctl, now, mode))
    return {"mode": mode, "actions": actions}


# ---------------------------------------------------------------------------
# General proactive tasks, brief, feedback, notifications
# ---------------------------------------------------------------------------

def _store_path(ctl):
    return os.path.join(getattr(ctl, "data", ".") or ".", TASKS_NAME)


def _default_store():
    return {"tasks": [], "feedback": {}, "notifications": [], "polls": {},
            "prefs": {}}


def _load_store(ctl):
    path = _store_path(ctl)
    if not os.path.exists(path):
        return _default_store()
    try:
        store = json.load(open(path))
    except Exception:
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
    with open(path, "w") as fh:
        json.dump(store, fh, indent=1, sort_keys=True, default=str)


def _now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _safe_text(value):
    text = str(value or "")
    for pattern in _SENSITIVE_PATTERNS:
        text = pattern.sub("[redacted]", text)
    return text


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
        return {"type": "record", "tool": tool,
                "conditions": trigger.get("conditions") or {}}, None
    if kind == "mcp":
        connection = str(trigger.get("connection") or "").strip()
        if not connection:
            raise ValueError("mcp trigger needs a connection id")
        return {"type": "mcp", "connection": connection,
                "conditions": trigger.get("conditions") or {}}, None
    if kind in ("api", "manual", "run_now"):
        return {"type": "api"}, None
    raise ValueError("trigger type must be time, record, mcp or api")


def _validate_triggers(payload):
    raw = payload.get("triggers")
    if isinstance(raw, list) and raw:
        items = raw
    else:
        items = [payload.get("trigger") or {"type": "time"}]
    triggers = []
    schedule = None
    for item in items[:6]:
        trig, sched = _validate_trigger(item, payload)
        triggers.append(trig)
        if schedule is None and sched is not None:
            schedule = sched
    if not triggers:
        raise ValueError("at least one trigger is required")
    return triggers, schedule


def save_task(ctl, payload):
    """Create or update one general proactive task."""
    payload = payload or {}
    store = _load_store(ctl)
    task_id = str(payload.get("id") or "").strip()
    existing = next((t for t in store["tasks"]
                     if isinstance(t, dict) and t.get("id") == task_id), None)
    merged = dict(existing or {})
    merged.update({k: v for k, v in payload.items() if v is not None})
    name = str(merged.get("name") or merged.get("title") or "").strip()
    if not name:
        raise ValueError("task name is required")
    triggers, schedule = _validate_triggers(merged)
    trigger = triggers[0]
    recipe = _normalize_recipe(merged.get("recipe") or merged.get("steps") or "brief")
    if recipe.get("kind") == "ask" and not recipe.get("text"):
        raise ValueError("ask/reason recipe needs a text prompt")
    requires = bool(merged.get("requires_approval")) \
        if "requires_approval" in merged else _recipe_needs_approval(ctl, recipe)
    if task_id == "":
        nums = [int(t.get("id", "t0")[1:]) for t in store["tasks"]
                if isinstance(t, dict) and str(t.get("id", "")).startswith("t")
                and str(t.get("id", "t0")[1:]).isdigit()]
        task_id = "t%d" % (max(nums or [0]) + 1)
    task = {
        "id": task_id,
        "name": name,
        "trigger": trigger,
        "triggers": triggers,
        "recipe": recipe,
        "conditions": trigger.get("conditions") or {},
        "enabled": bool(merged.get("enabled", True)),
        "requires_approval": requires,
        "approved": bool(merged.get("approved", not requires)),
        "last_run": merged.get("last_run"),
        "last_status": merged.get("last_status"),
        "last_result": merged.get("last_result"),
        "last_answer": merged.get("last_answer"),
        "last_reasoning": merged.get("last_reasoning"),
        "last_fingerprint": merged.get("last_fingerprint"),
        "fingerprints": merged.get("fingerprints") or {},
        "consecutive_failures": int(merged.get("consecutive_failures") or 0),
        "history": list(merged.get("history") or [])[-5:],
        "paused_reason": merged.get("paused_reason") or "",
        "created_at": merged.get("created_at") or _now_iso(),
        "updated_at": _now_iso(),
    }
    if any(t.get("type") in ("record", "mcp") for t in triggers) \
            and not task.get("fingerprints"):
        try:
            task["fingerprints"] = _initial_fingerprints(ctl, triggers)
            for idx, trig in enumerate(triggers):
                if trig.get("type") in ("record", "mcp"):
                    task["last_fingerprint"] = task["fingerprints"].get(str(idx))
                    break
        except Exception:
            pass
    if schedule is not None:
        task["schedule"] = schedule
    if existing is not None:
        store["tasks"] = [task if t.get("id") == task_id else t
                          for t in store["tasks"]]
    else:
        store["tasks"].append(task)
    _save_store(ctl, store)
    return task


def delete_task(ctl, task_id):
    store = _load_store(ctl)
    store["tasks"] = [t for t in store["tasks"]
                      if isinstance(t, dict) and t.get("id") != task_id]
    _save_store(ctl, store)
    return store["tasks"]


def approve_task(ctl, task_id, approved=True):
    store = _load_store(ctl)
    found = None
    for task in store["tasks"]:
        if isinstance(task, dict) and task.get("id") == task_id:
            task["approved"] = bool(approved)
            task["paused_reason"] = "" if approved else "approval revoked"
            found = task
            break
    store["tasks"] = list(store["tasks"])
    _save_store(ctl, store)
    return found


def list_tasks(ctl):
    return [t for t in _load_store(ctl)["tasks"] if isinstance(t, dict)]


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


def _match_conditions(obj, conditions):
    if not isinstance(conditions, dict) or not conditions:
        return True
    if not isinstance(obj, dict):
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
    triggers = task.get("triggers") or [task.get("trigger") or {}]
    fps = dict(task.get("fingerprints") or {})
    if not fps and task.get("last_fingerprint") is not None:
        fps["0"] = task.get("last_fingerprint")
    due = False
    event = {}
    for idx, trigger in enumerate(triggers):
        if not isinstance(trigger, dict):
            continue
        kind = trigger.get("type")
        key = str(idx)
        if kind == "time":
            schedule = trigger.get("schedule") or task.get("schedule")
            try:
                if pl.is_due({"schedule": schedule}, task.get("last_run"), now):
                    due = True
            except Exception:
                pass
        elif kind == "record":
            tool = trigger.get("tool")
            try:
                rows = ctl._read(tool)
            except Exception:
                continue
            if trigger.get("conditions"):
                rows = [r for r in rows
                        if _match_conditions(r, trigger.get("conditions"))]
            fp = _fingerprint(rows)
            last = fps.get(key)
            fps[key] = fp
            if last is None:
                continue
            if fp != last:
                due = True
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
                due = True
                event = {"items": items, "trigger_index": idx,
                         "trigger_type": "mcp"}
        # api/manual triggers only fire through run_task_now
    update = {}
    if fps:
        update["fingerprints"] = fps
        if "0" in fps:
            update["last_fingerprint"] = fps["0"]
    return due, event, update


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
    try:
        return pl.run_pipeline(ctl, pipe)
    except Exception as exc:
        return {"status": "failed", "reason": str(exc)}


def _append_notification(store, kind, title, detail="", status="waiting",
                         source="", item_id=None):
    notes = store.setdefault("notifications", [])
    nums = [int(str(n.get("id", "n0"))[1:]) for n in notes
            if isinstance(n, dict) and str(n.get("id", "n0"))[1:].isdigit()]
    note = {
        "id": "n%d" % (max(nums or [0]) + 1),
        "kind": kind,
        "title": _safe_text(title),
        "detail": _safe_text(detail),
        "status": status,
        "source": source,
        "item_id": item_id,
        "at": _now_iso(),
        "read": False,
    }
    notes.append(note)
    store["notifications"] = notes[-100:]
    return note


def add_notification(ctl, kind, title, detail="", status="waiting",
                     source="", item_id=None):
    store = _load_store(ctl)
    note = _append_notification(store, kind, title, detail, status, source, item_id)
    _save_store(ctl, store)
    return note


def notifications(ctl, include_read=False):
    rows = [n for n in _load_store(ctl).get("notifications", [])
            if isinstance(n, dict) and (include_read or not n.get("read"))]
    return sorted(rows, key=lambda n: n.get("at") or "", reverse=True)


def mark_notifications_read(ctl, ids=None):
    store = _load_store(ctl)
    wanted = set(ids or [])
    for note in store.get("notifications", []):
        if isinstance(note, dict) and (not wanted or note.get("id") in wanted):
            note["read"] = True
    _save_store(ctl, store)
    return notifications(ctl)


def record_job_runs(ctl, runs):
    """Turn standing-job outcomes into coordinator notifications."""
    added = []
    for run in (runs or {}).get("runs", []) if isinstance(runs, dict) else []:
        if not isinstance(run, dict):
            continue
        status = str(run.get("status") or "done")
        added.append(add_notification(
            ctl, "job",
            "Job %s %s" % (run.get("job", "?"), run.get("kind", "")),
            "status: %s" % status,
            status=status,
            source="job:%s" % run.get("job", "")))
    return added


def _tick_tasks(ctl, now, mode):
    store = _load_store(ctl)
    actions = []
    changed = False
    for task in store["tasks"]:
        if not isinstance(task, dict) or not task.get("enabled", True):
            continue
        due, event, update = _task_trigger_due(ctl, task, now)
        if update:
            task.update(update)
            changed = True
        if not due:
            continue
        if task.get("requires_approval") and not task.get("approved"):
            task["last_run"] = now.isoformat(timespec="seconds")
            task["last_status"] = "awaiting_approval"
            task["paused_reason"] = "requires approval"
            _append_notification(
                store, "task", "Task needs approval: %s" % task.get("name"),
                "Switch to act and approve this task to let it run.",
                status="awaiting_approval",
                source="task:%s" % task.get("id"), item_id="task:%s" % task.get("id"))
            actions.append({"id": task.get("id"), "name": task.get("name"),
                            "action": "awaiting_approval",
                            "status": "awaiting_approval"})
            changed = True
            continue
        if mode == "prepare":
            if _recipe_is_read_only(ctl, task.get("recipe") or {}):
                result = _run_task_recipe(ctl, task, now)
                status = str(result.get("status") or "prepared")
                task["last_status"] = status
                task["paused_reason"] = ""
                actions.append({"id": task.get("id"), "name": task.get("name"),
                                "action": "prepared", "status": status,
                                "valid": status == "done"})
            else:
                pipe = _task_pipeline(ctl, task)
                verdict = pl.validate_pipeline(pipe) if pipe else {
                    "valid": False, "violations": ["pipeline not found"]}
                task["last_status"] = "prepared"
                task["paused_reason"] = "requires act"
                actions.append({"id": task.get("id"), "name": task.get("name"),
                                "action": "prepared", "status": "prepared",
                                "valid": bool(verdict.get("valid")),
                                "violations": verdict.get("violations") or []})
            task["last_run"] = now.isoformat(timespec="seconds")
            changed = True
            continue
        result = _run_task_recipe(ctl, task, now)
        status = _apply_task_result(task, result, mode, trigger="auto", now=now)
        actions.append({"id": task.get("id"), "name": task.get("name"),
                        "action": "act", "status": status})
        pl.record_entry(ctl, {
            "tool": "proactive_task", "action": "run",
            "args": {"task": task.get("id")},
            "status": status,
            "result": _safe_text(json.dumps(result, default=str))[:500]})
        if status != "done":
            _append_notification(
                store, "task", "Task failed: %s" % task.get("name"),
                str(task.get("paused_reason") or result.get("reason") or status),
                status=status, source="task:%s" % task.get("id"),
                item_id="task:%s" % task.get("id"))
        changed = True
    if changed:
        _save_store(ctl, store)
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
    store = _load_store(ctl)
    task = next((t for t in store.get("tasks", [])
                 if isinstance(t, dict) and t.get("id") == str(task_id)), None)
    if task is None:
        return None
    if task.get("requires_approval") and not task.get("approved"):
        task["last_status"] = "awaiting_approval"
        task["paused_reason"] = "requires approval"
        _append_notification(
            store, "task", "Task needs approval: %s" % task.get("name"),
            "Approve this task before running it.",
            status="awaiting_approval",
            source="task:%s" % task.get("id"),
            item_id="task:%s" % task.get("id"))
        _save_store(ctl, store)
        return {"id": task.get("id"), "action": "run_now",
                "status": "awaiting_approval"}
    result = _run_task_recipe(ctl, task, now)
    status = _apply_task_result(task, result, _mode(ctl),
                                trigger="run_now", now=now)
    pl.record_entry(ctl, {
        "tool": "proactive_task", "action": "run_now",
        "args": {"task": task.get("id")},
        "status": status,
        "result": _safe_text(json.dumps(result, default=str))[:500]})
    if status != "done":
        _append_notification(
            store, "task", "Task failed: %s" % task.get("name"),
            str(task.get("paused_reason") or result.get("reason") or status),
            status=status, source="task:%s" % task.get("id"),
            item_id="task:%s" % task.get("id"))
    _save_store(ctl, store)
    out = {"id": task.get("id"), "action": "run_now", "status": status}
    if task.get("last_answer"):
        out["answer"] = task["last_answer"]
    if task.get("last_reasoning"):
        out["reasoning"] = task["last_reasoning"]
    return out


def _hidden_by_feedback(store, item_id, now):
    fb = (store.get("feedback") or {}).get(item_id)
    if not isinstance(fb, dict):
        return False
    signal = fb.get("signal")
    if signal == "dismiss":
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
                dt = _parse_dt(rec.get(field))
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
                dt = _parse_dt(item.get("date"))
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
    for note in notifications(ctl):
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
    store = _load_store(ctl)
    now = datetime.datetime.now(datetime.timezone.utc)
    if signal == "snooze" and not until:
        until = (now + datetime.timedelta(days=1)).isoformat(timespec="seconds")
    entry = {"signal": signal, "category": category or "",
             "at": now.isoformat(timespec="seconds")}
    if until:
        entry["until"] = until
    store.setdefault("feedback", {})[item_id] = entry
    prefs = store.setdefault("prefs", {})
    if category:
        if signal in ("not_useful", "dismiss"):
            counts = prefs.setdefault("category_dismissals", {})
            counts[category] = counts.get(category, 0) + 1
            if counts[category] >= 3:
                until = (now + datetime.timedelta(days=7)).isoformat(
                    timespec="seconds")
                prefs.setdefault("category_muted_until", {})[category] = until
        elif signal == "useful":
            (prefs.get("category_dismissals") or {}).pop(category, None)
            (prefs.get("category_muted_until") or {}).pop(category, None)
    _save_store(ctl, store)
    return entry
