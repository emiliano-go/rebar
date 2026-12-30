"""The graph planner for requests that bring tools: every call the request needs, per reply.

It keeps nothing: the calls already made are read back from
the messages. When it has nothing (more) to call, the request goes on to the engine.
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Any

from api_text import extract_user_text
from organ.graph.tool_schema import standard

_MODEL: list = []


def _model():
    if not _MODEL:
        load = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.internal.next_step', 'load')
        _MODEL.append(load("cpu"))
    return _MODEL[0]


def _history(messages: list[dict[str, Any]]):
    """The requests and finished calls so far, and where the current request's calls start."""
    Done = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.internal.next_step', 'Done')
    State = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.internal.next_step', 'State')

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


def handle(req: dict[str, Any], trace: Any, past: Any = None, attempt: int = 1) -> dict[str, Any] | None:
    """`past`: the chat so far as one graph (chat_graph.whole). `attempt`: which round of the loop
    asks. When the message itself calls for nothing and the request before it was left without a
    call, it may have brought what that one lacked: another round reads the two together."""
    messages = req.get("messages") or []
    tools = [t.get("function") or {} for t in req.get("tools") or [] if isinstance(t, dict)]
    tools = [t for t in tools if t.get("name")]
    tools = [t | {"parameters": standard(t.get("parameters") or {})} for t in tools]
    if not tools or not messages or messages[-1].get("role") not in ("user", "tool"):
        return None
    from organ.graph.loop_planner import run_turn
    observe = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.internal', 'observe')

    state = _history(messages)
    if not state.requests:
        return None
    # a new request goes to the trained call head; turns that follow tool results stay with the loop
    if os.environ.get("REBAR_CALL_HEAD", "1") == "1" and messages[-1].get("role") == "user":
        from organ.graph import call_head, chat_graph
        past = chat_graph.build(messages, lambda m: extract_user_text([m]) or "") if past is None else past
        waiting, request = chat_graph.left_open(past), state.requests[-1]
        if attempt > 1:
            if not waiting:
                return None
            request = "%s\n%s" % (waiting, request)
        origins: dict[str, str] = {}
        lacks: list = []
        chosen = call_head.calls(request, tools, past, origins, lacks)
        if lacks:
            trace.decision("call_head", "lacks", ",".join("%s.%s" % (t, p) for t, open_ in lacks for p in open_), reason="nobody has said it")
        if origins:
            trace.decision("call_head", "past graph", ",".join("%s<-%s" % (k, chat_graph.where(past, n)) for k, n in sorted(origins.items())), reason="left out of the message")
        trace.decision("call_head", "calls", ",".join(n for n, _ in chosen) or "none",
                       candidates=[t["name"] for t in tools], reason="call head")
        if not chosen:
            return {"status": "missing", "more": True, "why": "the request before this one is still open"} if waiting and attempt == 1 else None
        made = [{"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                 "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}} for n, a in chosen]
        return {"content": "", "tool_calls": made, "status": "call"}
    request = state.requests.pop()
    listing = observe.observer(tools)
    planned: list[tuple[str, dict[str, Any]]] = []

    def execute(name, args):
        if name == listing:
            return "", True  # looking round would be a call of its own here: go without
        planned.append((name, args))  # every call the request needs, returned together
        return "", False

    run_turn(_model(), state, request, tools, execute, trace=trace,
             resume=messages[-1].get("role") == "tool", batch=True)
    if planned:
        calls = [{"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                  "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
                 for name, args in planned]
        return {"content": "", "tool_calls": calls, "status": "call"}
    if messages[-1].get("role") == "tool":  # finished: the last result is the report
        return {"content": str(messages[-1].get("content") or ""), "tool_calls": None,
                "status": "finish"}
    return None
