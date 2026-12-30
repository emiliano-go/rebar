"""Task recipes, reasoning turns, notifications, brief and usage accounting."""
from core_py.loud import fell_back as _fell_back
import datetime

import contextlib

import hashlib

import json

import threading

import pipeline as pl

import proactive_jobs as pj
from .storage import RUN_STALE_SECONDS, _load_store, _safe_text, _task_triggers, in_quiet_hours
from .detection import _parse_dt, cards

def _recipe_steps(ctl, recipe):
    kind = recipe.get("kind")
    if kind == "steps":
        return [s for s in (recipe.get("steps") or []) if isinstance(s, dict)]
    if kind == "pipeline":
        try:
            pipe = pl.load_pipeline(ctl, recipe.get("name") or "")
        except Exception:
            _fell_back()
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

def _task_pipeline(ctl, task):
    recipe = task.get("recipe") or {}
    if recipe.get("kind") == "pipeline":
        try:
            return pl.load_pipeline(ctl, recipe.get("name") or "")
        except Exception:
            _fell_back()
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
    result = ctl.turn(text)
    routed = result.get("tool") if isinstance(result, dict) else None
    events = []
    reasoning = ""
    try:
        from trace_render import compose_trace, format_event_line
        events = compose_trace(text, result, routed=routed)
        reasoning = "\n".join(format_event_line(i, e)
                              for i, e in enumerate(events, 1))
    except Exception:
        _fell_back()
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
            _fell_back()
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
        _fell_back()
        return {"status": "failed", "reason": str(exc)}

def _safe_run_task_recipe(ctl, task, now):
    """Run one recipe; a broken task must not end the whole tick."""
    try:
        result = _run_task_recipe(ctl, task, now)
    except Exception as exc:
        _fell_back()
        return {"status": "failed",
                "reason": "%s: %s" % (type(exc).__name__, exc)}
    if not isinstance(result, dict):
        return {"status": "failed", "reason": "recipe returned no result"}
    return result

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

def _daily_budget(settings):
    try:
        return max(0, int(settings.get("rebar_proactive_daily_budget") or 0))
    except (TypeError, ValueError):
        return 0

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
            _fell_back()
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
        _fell_back()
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
        _fell_back()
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
