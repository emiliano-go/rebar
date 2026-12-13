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
import hashlib
import json
import os

import pipeline as pl

STATE_NAME = "proactive_state.json"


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
    with open(path, "w") as fh:
        json.dump(state, fh, indent=1, sort_keys=True)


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
    return {
        "id": _pattern_id(steps),
        "steps": steps,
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
    steps = [{"id": "s%d" % (i + 1), "tool": s.get("tool"),
              "action": s.get("action"), "args": {},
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
    state = _load_state(ctl)
    actions = []
    changed = False
    for pid, st in sorted(state.items()):
        if st.get("state") != "scheduled" or not st.get("pipeline"):
            continue
        try:
            pipe = pl.load_pipeline(ctl, st["pipeline"])
        except Exception:
            continue
        if not pl.is_due(pipe, st.get("last_run"), now):
            continue
        if mode == "prepare":
            verdict = pl.validate_pipeline(pipe, specs=specs)
            actions.append({"id": pid, "pipeline": st["pipeline"],
                            "action": "prepared", "valid": verdict["valid"],
                            "violations": verdict["violations"]})
            continue
        result = pl.run_pipeline(ctl, pipe, specs=specs)
        entry = {"id": pid, "pipeline": st["pipeline"], "action": "act",
                 "status": result.get("status")}
        if result.get("status") == "awaiting_harness":
            entry["pending_call"] = result.get("call")
        actions.append(entry)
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
    return {"mode": mode, "actions": actions}
