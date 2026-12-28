"""Outbox delivery, pattern detection, suggestion cards and tick state application."""
from core_py.loud import fell_back as _fell_back
import datetime

import hashlib

import json

import pipeline as pl

import proactive_jobs as pj
from .storage import RETRY_BASE_SECONDS, RETRY_MAX_SECONDS, _load_state, _load_store, _mutate_store, _safe_text, _save_state, _save_store, _store_lock, _task_triggers, _trigger_last, _worker_id, quiet_window_end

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
            _fell_back()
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
        _fell_back()
        settings = {}
    mode = str(settings.get("rebar_proactive_mode") or "observe").lower()
    return mode if mode in ("observe", "prepare", "act") else "observe"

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

def _now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

def _parse_dt(value):
    if not value:
        return None
    try:
        dt = datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except Exception:
        _fell_back()
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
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
                _fell_back()
                pass
        elif kind == "record":
            tool = trigger.get("tool")
            try:
                rows = ctl._read(tool)
            except Exception:
                _fell_back()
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
                _fell_back()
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
