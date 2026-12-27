"""The graph planner for requests that bring tools: one tool call per chat request.

REBAR_GRAPH_PLANNER=1 turns it on. It keeps nothing: the calls already made are read back from
the messages. When it has nothing (more) to call, the request goes on to the engine.
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Any

from api_text import extract_user_text

_MODEL: list = []


class _Chosen(Exception):
    def __init__(self, name: str, args: dict[str, Any]) -> None:
        super().__init__(name)
        # not `args`: Exception turns that into a tuple, which kept only the argument names
        self.name, self.arguments = name, args


def enabled() -> bool:
    return os.environ.get("REBAR_GRAPH_PLANNER", "0").strip() == "1"


def _model():
    if not _MODEL:
        from organ.internal.next_step import load
        _MODEL.append(load("cpu"))
    return _MODEL[0]


def _history(messages: list[dict[str, Any]]):
    """The requests and finished calls so far, and where the current request's calls start."""
    from organ.internal.next_step import Done, State

    state, waiting = State(), {}
    for message in messages:
        role = message.get("role")
        if role == "user":
            state.requests.append(extract_user_text([message]))
            state.turn_start = len(state.done)
        for call in message.get("tool_calls") or []:
            made = call.get("function") or {}
            waiting[call.get("id")] = (made.get("name", ""),
                                       json.loads(made.get("arguments") or "{}"))
        if role == "tool" and message.get("tool_call_id") in waiting:
            name, args = waiting.pop(message["tool_call_id"])
            result = str(message.get("content") or "")
            failed = result.lstrip().lower().startswith(("error", '{"error"', "traceback"))
            state.done.append(Done(name, args, result, failed))
    return state


def handle(req: dict[str, Any], trace: Any) -> dict[str, Any] | None:
    messages = req.get("messages") or []
    tools = [t.get("function") or {} for t in req.get("tools") or [] if isinstance(t, dict)]
    tools = [t for t in tools if t.get("name")]
    if not enabled() or not tools or not messages or messages[-1].get("role") not in ("user", "tool"):
        return None
    from organ.graph.loop_planner import run_turn
    from organ.internal import observe

    state = _history(messages)
    if not state.requests:
        return None
    request = state.requests.pop()
    listing = observe.observer(tools)

    def execute(name, args):
        if name == listing:
            return "", True  # looking round would be a call of its own here: go without
        raise _Chosen(name, args)

    try:
        run_turn(_model(), state, request, tools, execute, trace=trace,
                 resume=messages[-1].get("role") == "tool")
    except _Chosen as chosen:
        call = {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                "function": {"name": chosen.name,
                             "arguments": json.dumps(chosen.arguments, ensure_ascii=False)}}
        return {"content": "", "tool_calls": [call], "status": "call"}
    if messages[-1].get("role") == "tool":  # finished: the last result is the report
        return {"content": str(messages[-1].get("content") or ""), "tool_calls": None,
                "status": "finish"}
    return None
