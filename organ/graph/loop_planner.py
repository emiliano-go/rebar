"""The planning loop: decide the next call from all context, run it, feed the result back."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from organ.graph.trace import NULL_TURN, TurnTrace
from organ.internal import goals, observe
from organ.internal.next_step import (FINISH, Done, Ranker, State, fits, sensible, tool_text,
                                      value_candidates, value_text)

MAX_STEPS = 10
PER_PART = 4  # enter a folder, look something up, act, and one retry
ATTEMPTS = 2  # identical failing calls before giving up: one retry covers a passing fault
_LOOKS = frozenset("get list search find read show view lookup check fetch query".split())
_LOOKS_ALONE = frozenset("ls cat grep pwd wc head tail du diff".split())


def _spent(state: State, name: str, args: dict[str, Any]) -> bool:
    """This exact call already worked this turn, or keeps failing with nothing changed."""
    failures = 0
    for done in state.done[state.turn_start:]:
        same = done.name == name and done.args == args
        if same and not done.failed:
            return True
        if same:
            failures += 1
        elif not done.failed:
            failures = 0
    return failures >= ATTEMPTS


def _guessing(state: State, part_start: int, name: str, args: dict[str, Any]) -> bool:
    """The tool already failed on this part and nothing has worked since: trying other
    values would be guessing. (The identical call may still be retried once.)"""
    for done in reversed(state.done[part_start:]):
        if not done.failed:
            return False
        if done.name == name:
            return done.args != args
    return False


def look(state: State, listing: str, execute: Callable[[str, dict[str, Any]], tuple[Any, bool]]
         ) -> None:
    """List the current place. Read-only, so it costs no step and is not part of the ledger."""
    result, failed = execute(listing, {})
    state.seen = None if failed else observe.names(result)


def _reads(name: str) -> bool:
    """Only looks: nothing is changed, sent, or moved."""
    words = name.lower().replace("-", "_").replace(".", "_").split("_")
    return any(w in _LOOKS for w in words) or (len(words) == 1 and words[0] in _LOOKS_ALONE)


def _supplier(model: Ranker, state: State, ranked, by_name, wanted: str,
              use_context: bool) -> tuple[str, dict[str, Any]] | None:
    """A read-only call, not yet made, that could bring the value `wanted` is missing."""
    for _score, name in ranked:
        if name in (FINISH, wanted) or not _reads(name):
            continue
        args, missing = bind(model, state, by_name[name], use_context)
        if not missing and not _spent(state, name, args):
            return name, args
    return None


@torch.inference_mode()
def asks(model: Ranker, request: str, part: str) -> bool:
    """Is there anything to do in this part, or is it only context, thanks or a remark?"""
    return float(model(part, [request], "asks")[0]) > 0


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
        options = sensible(param, options, list(args.values()))
        if view.seen is not None and observe.must_exist(tool["name"], param):
            options = [c for c in options if str(c.value) in view.seen]
        if not options:
            return {}, param
        scores = model(view.text(), [value_text(tool, param, c) for c in options], "value")
        args[param] = fits(options[int(scores.argmax())].value, spec)[1]
    return args, ""


def run_turn(model: Ranker, state: State, request: str, tools: Sequence[dict[str, Any]],
             execute: Callable[[str, dict[str, Any]], tuple[Any, bool]],
             trace: TurnTrace | None = None, use_context: bool = True,
             max_steps: int = MAX_STEPS, ledger: bool = True, recover: bool = True,
             resume: bool = False) -> list[tuple[str, dict[str, Any]]]:
    """Work through the request part by part; "finish" closes a part (the exit gate).

    `execute` returns (result, failed). Changing or sending actions run only when the
    request asked for them: the ranker proposes, code decides what is allowed.
    """
    trace = trace or NULL_TURN
    by_name = {t["name"]: t for t in tools}
    state.requests.append(request)
    if not resume:  # resuming a request: its earlier calls still count as made
        state.turn_start = len(state.done)
    made: list[tuple[str, dict[str, Any]]] = []
    steps = 0
    listing = observe.observer(tools)
    offered = [t for t in tools if t["name"] != listing]  # code looks; the ranker need not ask
    state.seen, stale = None, bool(listing)
    parts = goals.split(request) if ledger else [""]
    for part in parts:
        if len(parts) > 1 and not asks(model, request, part):
            trace.decision("decision", "skip", part, reason="asks for nothing")
            continue
        state.focus = part
        part_start = len(state.done)
        for _ in range(min(PER_PART, max_steps)):
            if steps >= max_steps:
                break
            if stale:
                look(state, listing, execute)
                stale = False
            ranked = choose_tool(model, state, offered, use_context)
            chosen = None
            # recover: a tool that cannot run is not the end of the part. The next one that
            # still beats finishing is tried, and a missing value is first looked up.
            for _score, name in ranked if recover else ranked[:1]:
                if name == FINISH:
                    break
                if not goals.asked_for(name, request):
                    trace.decision("decision", "blocked", name, reason="not asked for")
                    break  # an action nobody asked for ends the part: nothing is tried after it
                args, missing = bind(model, state, by_name[name], use_context)
                if missing and recover:
                    supplier = _supplier(model, state, ranked, by_name, name, use_context)
                    if supplier:
                        trace.decision("decision", "supply", supplier[0], reason=missing)
                        chosen = supplier
                        break
                if missing or _spent(state, name, args) or _guessing(state, part_start, name, args):
                    trace.decision("decision", "skip", name, reason=missing or "repeated call")
                    continue
                chosen = (name, args)
                break
            trace.decision("decision", "next_step", chosen[0] if chosen else FINISH,
                           candidates=[n for _, n in ranked[:4]],
                           scores={n: round(s, 2) for s, n in ranked[:4]}, reason=part)
            if chosen is None:
                break
            result, failed = execute(*chosen)
            steps += 1
            state.done.append(Done(chosen[0], chosen[1], result, failed))
            made.append(chosen)
            stale = bool(listing)
    state.focus = ""
    return made
