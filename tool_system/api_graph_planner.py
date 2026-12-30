"""Requests that bring tools: the step head reads the loop graph and says the next steps.

It keeps nothing and has one way through, for a new message and for what a tool brought back alike:
the chat's graph goes in, steps come out (organ/graph/step_head.py). When there is no step to take
for a new message, the request goes on to the engine.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

from api_text import extract_user_text
from core_py.voice_lines import say
from organ.graph import chat_graph, step_head
from organ.graph.tool_schema import standard
from organ.graph.turn_graph import TurnGraph


def _words(message: dict[str, Any]) -> str:
    return extract_user_text([message]) or ""


def _graph(messages: list[dict[str, Any]], past: TurnGraph | None) -> TurnGraph:
    """The chat with the request in hand as its last turn."""
    past = chat_graph.whole(messages, [], _words) if past is None else past
    if messages[-1].get("role") == "tool":      # the turn in hand is the last one of the past
        return past
    now = TurnGraph()
    now.request(_words(messages[-1]))
    return chat_graph.extend(past, now)


def handle(req: dict[str, Any], trace: Any, past: TurnGraph | None = None) -> dict[str, Any] | None:
    """`past`: the chat so far as one graph (chat_graph.whole), as every round of the loop has it."""
    messages = req.get("messages") or []
    tools = [t.get("function") or {} for t in req.get("tools") or [] if isinstance(t, dict)]
    tools = [t | {"parameters": standard(t.get("parameters") or {})} for t in tools if t.get("name")]
    if not tools or not messages or messages[-1].get("role") not in ("user", "tool"):
        return None
    if not any(m.get("role") == "user" and _words(m).strip() for m in messages):
        return None
    graph = _graph(messages, past)
    got = step_head.plan(graph, tools, seen=lambda what, why: trace.decision("step_head", what, why, candidates=[t["name"] for t in tools], reason="read off the graph"))
    if got.steps:
        for step in got.steps:
            if step.origins:
                trace.decision("step_head", "origins", ",".join("%s.%s<-%s" % (step.tool, p, "+".join(chat_graph.where(graph, x) for x in n.split("+"))) for p, n in sorted(step.origins.items())), reason="not said in the message")
        return {"content": "", "status": "call", "tool_calls": [
            {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
             "function": {"name": s.tool, "arguments": json.dumps(s.args, ensure_ascii=False)}} for s in got.steps]}
    if got.end == step_head.ASK:
        what = ", ".join(p.replace("_", " ").replace(".", " ") for p in got.lacks[1]) if got.lacks else ""
        return {"content": say(None, "step.lacks", what=what, action=got.lacks[0]) if what else say(None, "step.ask"), "tool_calls": None, "status": "ask"}
    if messages[-1].get("role") == "tool":      # finished: the last result is the report
        return {"content": str(messages[-1].get("content") or ""), "tool_calls": None, "status": "finish"}
    return None
