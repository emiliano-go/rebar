"""The planning loop: decide the next call from all context, run it, feed the result back."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from organ.graph.trace import NULL_TURN, TurnTrace
from organ.internal.next_step import (FINISH, Done, Ranker, State, fits, tool_text,
                                      value_candidates, value_text)

MAX_STEPS = 10


@torch.inference_mode()
def choose_tool(model: Ranker, state: State, tools: Sequence[dict[str, Any]],
                use_context: bool = True) -> list[tuple[float, str]]:
    """Tools and finish, best first."""
    offered = list(tools) + [{"name": FINISH}]
    view = state if use_context else State(requests=state.requests[-1:])
    scores = model(view.text(), [tool_text(t, view) for t in offered], "tool").tolist()
    return sorted(((s, t["name"]) for s, t in zip(scores, offered)), reverse=True)


@torch.inference_mode()
def bind(model: Ranker, state: State, tool: dict[str, Any],
         use_context: bool = True) -> tuple[dict[str, Any], str]:
    """Arguments for `tool`, or ({}, name of the required argument nothing fits)."""
    schema = tool.get("parameters") or {}
    required = set(schema.get("required") or [])
    view = state if use_context else State(requests=state.requests[-1:])
    args: dict[str, Any] = {}
    for param, spec in (schema.get("properties") or {}).items():
        if param not in required:
            continue
        candidates = value_candidates(view)
        options = [c for c in candidates if fits(c.value, spec)[0]]
        if spec.get("enum"):  # enum members are candidates even when not quoted
            from organ.internal.next_step import Value
            options = [Value(v, "allowed values") for v in spec["enum"]]
        if not options:
            return {}, param
        scores = model(view.text(), [value_text(tool, param, c) for c in options], "value")
        args[param] = fits(options[int(scores.argmax())].value, spec)[1]
    return args, ""


def run_turn(model: Ranker, state: State, request: str, tools: Sequence[dict[str, Any]],
             execute: Callable[[str, dict[str, Any]], tuple[Any, bool]],
             trace: TurnTrace | None = None, use_context: bool = True,
             max_steps: int = MAX_STEPS) -> list[tuple[str, dict[str, Any]]]:
    """Loop until the ranker says finish. `execute` returns (result, failed)."""
    trace = trace or NULL_TURN
    by_name = {t["name"]: t for t in tools}
    state.requests.append(request)
    state.turn_start = len(state.done)
    made: list[tuple[str, dict[str, Any]]] = []
    tried: set[str] = set()
    for step in range(max_steps):
        ranked = choose_tool(model, state, tools, use_context)
        chosen = None
        for _, name in ranked[:4]:
            if name == FINISH:
                break
            args, missing = bind(model, state, by_name[name], use_context)
            mark = f"{name}{sorted(args.items())}@{len(state.done)}"
            repeat = any(d.name == name and d.args == args and not d.failed
                         for d in state.done[state.turn_start:])
            if missing or repeat or mark in tried:
                trace.decision("decision", "skip", name, reason=missing or "repeated call")
                continue
            tried.add(mark)
            chosen = (name, args)
            break
        trace.decision("decision", "next_step", chosen[0] if chosen else FINISH,
                       candidates=[n for _, n in ranked[:4]],
                       scores={n: round(s, 2) for s, n in ranked[:4]})
        if chosen is None:
            break
        result, failed = execute(*chosen)
        state.done.append(Done(chosen[0], chosen[1], result, failed))
        made.append(chosen)
    return made
