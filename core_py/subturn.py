"""Run one nested piece of work through the big-loop turn entry.

Compound clauses, plan steps, pending-gate replays and routing conditions are
each a turn of their own inside a turn already in progress.  They share the
outer turn's staging stage and lock, but still enter through the same public
engine path as every other turn.
"""
from __future__ import annotations

from organ.graph.trace import NULL_TURN


def run(ctl, text, files=None, fire_hooks=True):
    prev_off = getattr(ctl, "_subturn_hooks_off", False)
    if not fire_hooks:
        ctl._subturn_hooks_off = True
    active = fire_hooks and not prev_off
    snapshot = getattr(ctl, "_hooks_snapshot", None)
    if active and snapshot is not None and snapshot():
        from time import perf_counter
        from core_py.hooks import TurnContext
        prev_ctx = getattr(ctl, "_active_ctx", None)
        ctx = TurnContext(text=text, user=getattr(ctl, "user", "default"),
                          engine=ctl)
        ctl._active_ctx = ctx
        started = perf_counter()
        try:
            ctl._fire("on_turn_start", ctx)
            if ctx._skipped:
                result = ctx._skip_result
            else:
                result = _run(ctl, ctx.text, files)
        except BaseException as exc:
            ctx.error = exc
            ctx.elapsed_ms = (perf_counter() - started) * 1000
            ctl._fire("on_error", ctx, raise_errors=False)
            ctl._fire("on_turn_end", ctx, raise_errors=False)
            raise
        finally:
            ctl._active_ctx = prev_ctx
        ctx.result = result
        ctx.elapsed_ms = (perf_counter() - started) * 1000
        ctl._fire("on_turn_end", ctx)
        return ctx.result
    try:
        return _run(ctl, text, files)
    finally:
        if not fire_hooks:
            ctl._subturn_hooks_off = prev_off


def _run(ctl, text, files=None):
    import api_big_loop

    ctl._pending_files = []
    ctl._received_sources = []
    if files:
        ctl._pending_files = ctl._docs_receive(files)
    reply = api_big_loop.turn(
        {"messages": [{"role": "user", "content": text}]},
        ctl, getattr(ctl, "user", "default"), NULL_TURN)
    result = reply.get("result")
    if isinstance(result, dict):
        return result
    content = reply.get("content") or ""
    status = reply.get("status") or ("done" if content else "failed")
    return {"status": status, "text": content,
            "move": reply.get("move"), "trace": reply.get("trace")}


def parts(ctl, clauses):
    """Handle the clauses of a compound request as separate new-engine turns."""
    from core_py.handle_core import _TURN_TLS
    from core_py.shared import pure_confirm, pure_decline

    results = []
    resolved_pending = set()
    armed_index = None
    first_routed = None
    total_route_ms = 0
    pending_files = list(getattr(ctl, "_pending_files", None) or [])
    for index, clause in enumerate(clauses):
        is_decision = pure_confirm(clause) or pure_decline(clause)
        stashed = None
        if getattr(ctl, "pending", None) and not is_decision:
            stashed = ctl.pending
            ctl.pending = None
        had_pending = bool(getattr(ctl, "pending", None))
        ctl._pending_files = pending_files if index == 0 else []
        result = run(ctl, clause)
        results.append(result)
        part_routed, part_route_ms = ctl.last_route_info()
        if first_routed is None and part_routed is not None:
            first_routed = part_routed
        total_route_ms += part_route_ms
        if is_decision and had_pending and not getattr(ctl, "pending", None):
            if armed_index is not None:
                resolved_pending.add(armed_index)
                armed_index = None
        if getattr(ctl, "pending", None):
            armed_index = index
        elif stashed is not None:
            ctl.pending = stashed
    ctl._pending_files = pending_files
    served = [p for p in results if (p or {}).get("status") == "done"]
    records = []
    for part_result in results:
        records.extend((part_result or {}).get("records") or [])
    failed = [p for i, p in enumerate(results)
              if i not in resolved_pending
              and (p or {}).get("status") != "done"]
    pending_parts = ([p for i, p in enumerate(results)
                      if i not in resolved_pending
                      and (p or {}).get("status") == "pending_confirm"]
                     if getattr(ctl, "pending", None) else [])
    status = ("done" if not failed else
              "pending_confirm" if pending_parts else
              "partial" if served else
              ((failed[0] or {}).get("status") or "abstain"))
    if pending_parts:
        lead = (results[armed_index] if armed_index is not None
                else pending_parts[0]) or {}
    elif resolved_pending and served:
        lead = served[-1] or {}
    else:
        lead = results[0] or {}
    out = {
        "status": status,
        "tool": lead.get("tool"),
        "action": lead.get("action"),
        "tools": [(p or {}).get("tool") for p in results],
        "records": records,
        "parts": results,
        "note": "%d requests in one turn, %d served"
                % (len(results), len(served)),
    }
    if lead.get("record") is not None:
        out["record"] = lead["record"]
    _TURN_TLS.last_routed = first_routed
    _TURN_TLS.last_route_ms = total_route_ms
    return out
