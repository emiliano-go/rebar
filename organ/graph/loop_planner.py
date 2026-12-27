"""The planning loop: decide the next call from all context, run it, feed the result back."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from organ.graph.trace import NULL_TURN, TurnTrace
from organ.internal import goals
from organ.internal.next_step import (FINISH, Done, Ranker, State, fits, tool_text,
                                      value_candidates, value_text)

MAX_STEPS = 10
SHORTLIST = 14
ATTEMPTS = 2  # identical failing calls before giving up: one retry covers a passing fault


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


@torch.inference_mode()
def shortlist(model: Ranker, query: str, tools: Sequence[dict[str, Any]],
              keep: int = SHORTLIST) -> list[dict[str, Any]]:
    """Cheap first pass for large catalogues: nearest tool descriptions to the request part.
    Tool embeddings are computed once, so the costly ranker only reads `keep` candidates."""
    if len(tools) <= keep:
        return list(tools)
    cache = model.__dict__.setdefault("_embeddings", {})
    texts = [f"{t['name'].replace('_', ' ')}: {t.get('description', '')[:200]}" for t in tools]
    new = [x for x in dict.fromkeys(texts + [query]) if x not in cache]
    if new:
        device = next(model.heads.parameters()).device
        batch = model.tokenizer(new, truncation=True, max_length=96, padding=True,
                                return_tensors="pt").to(device)
        hidden = model.encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)
        cache.update(zip(new, pooled.cpu()))
    scores = torch.stack([cache[x] for x in texts]) @ cache[query]
    best = sorted(scores.topk(keep).indices.tolist())
    return [tools[i] for i in best]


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
             max_steps: int = MAX_STEPS, ledger: bool = True) -> list[tuple[str, dict[str, Any]]]:
    """Work through the request part by part; "finish" closes a part (the exit gate).

    `execute` returns (result, failed). Changing or sending actions run only when the
    request asked for them: the ranker proposes, code decides what is allowed.
    """
    trace = trace or NULL_TURN
    by_name = {t["name"]: t for t in tools}
    state.requests.append(request)
    state.turn_start = len(state.done)
    made: list[tuple[str, dict[str, Any]]] = []
    steps = 0
    for part in (goals.split(request) if ledger else [""]):
        state.focus = part
        for _ in range(max_steps):
            if steps >= max_steps:
                break
            offered = shortlist(model, part or request, tools)
            # a tool already used this turn stays offered: later parts may need it again
            offered += [by_name[d.name] for d in state.done[state.turn_start:]
                        if by_name.get(d.name) is not None and by_name[d.name] not in offered]
            ranked = choose_tool(model, state, offered, use_context)
            chosen = None
            for _score, name in ranked[:4]:
                if name == FINISH:
                    break
                if not goals.asked_for(name, request):
                    trace.decision("decision", "blocked", name, reason="not asked for")
                    continue
                args, missing = bind(model, state, by_name[name], use_context)
                if missing or _spent(state, name, args):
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
    state.focus = ""
    return made
