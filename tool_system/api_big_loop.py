"""The big loop over today's organs (REBAR_BIG_LOOP=1, off by default).

Each organ's own `handle` is wrapped as a move of organ/graph/big_loop.py, in the order the chain
in api_dispatch tried them, so a request of one part is answered as before. What the loop adds: a
miss goes on to the next read move, and a request whose later part points back at an earlier result
may take that result from any organ, documents and records included.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from organ.graph import big_loop
from organ.graph.big_loop import Move, Obs
from organ.graph.heads import ACTIONS


def enabled() -> bool:
    return os.environ.get("REBAR_BIG_LOOP", "0").strip() == "1"


def _said(reply: dict | None, label: str, key: str = "text") -> Obs | None:
    """A handler's reply as an observation; None when the handler passed."""
    if reply is None:
        return None
    status = reply.get("status")
    status = {"missing": "missing", "failed": "failed", "ambiguous": "ambiguous",
              "abstain": "failed"}.get(status, "done")
    return Obs(status, str(reply.get(key) or ""), data={
        "tool_calls": reply.get("tool_calls"), "trace": "%s: %s" % (label, reply.get("status"))})


def moves(req: dict[str, Any], ctl: Any, user: str, trace: Any) -> list[Move]:
    import api_graph_assistant
    import api_graph_business
    import api_graph_math
    import api_graph_memory
    import api_graph_planner
    import api_graph_reason
    import api_graph_schedule
    import api_input_act
    from api_text import extract_user_text
    from organ.graph.memory_turn import record_like, statement_of
    from organ.graph.plan import _lookup

    original = req.get("messages") or [{}]
    asked = extract_user_text(original)

    def messages(part: str) -> list[dict]:
        return original if part == asked else [*original[:-1], {"role": "user", "content": part}]

    def before(part: str) -> str | None:
        return next((str(m.get("content")) for m in reversed(original[:-1]) if m.get("role") == "assistant"), None)

    def linked(part, state):
        if not api_graph_reason.enabled():
            return None
        return _said(api_graph_reason.handle(part, ctl, user, trace, linked_only=True), "Plan")

    def business(part, state):
        if not api_graph_business.enabled():
            return None
        return _said(api_graph_business.handle(part, user, ctl, before(part)), "Business")

    def planner(part, state):
        if not (api_graph_planner.enabled() and req.get("tools")):
            return None
        return _said(api_graph_planner.handle({**req, "messages": messages(part)}, trace), "Planner", "content")

    def math(part, state):
        return _said(api_graph_math.handle(part, user), "Math") if api_graph_math.enabled() else None

    def reason(part, state):
        return _said(api_graph_reason.handle(part, ctl, user, trace), "Math")

    def assistant(part, state):
        if not api_graph_assistant.enabled():
            return None
        return _said(api_graph_assistant.handle(messages(part), trace=trace), "Assistant")

    def memory(part, state):
        if not api_graph_memory.enabled():
            return None
        return _said(api_graph_memory.handle(part, ctl.data, user, trace=trace), "Memory (graph)")

    def schedule(part, state):
        if not api_graph_schedule.enabled():
            return None
        got = api_graph_schedule.handle(part, ctl, user, api_graph_schedule.offers_question(req), trace=trace)
        return _said(got, "Schedule (graph)", "content")

    def typed(part, state):
        if not (api_input_act.enabled() or record_like(part)):
            return None
        return _said(api_input_act.handle(messages(part), ctl, user, str(extract_user_text(original[:2]))[:80],
                                          trace), "Input head")

    # Reading moves for a part of a chain only: a request of one part reaches the files and
    # records through the engine's own pipeline, as before.
    def files(part, state):
        answer = getattr(ctl, "_docs_answer", None)
        if len(state.parts) < 2 or not callable(answer):
            return None
        got = answer(part)
        return _said(got, "Documents", "value") if got and got.get("status") == "done" else None

    def records(part, state):
        if len(state.parts) < 2:
            return None
        import datetime
        got = _lookup(part, lambda archive: list(ctl._load(archive) or []), datetime.date.today())
        return None if got is None else Obs("done", got.text, value=str(got.value), data={"trace": "Records: done"})

    def may_say(part: str) -> bool:
        # only a plain question is sure to change nothing
        return statement_of(part) is not None or not part.rstrip().endswith("?")

    return [Move("linked", linked), Move("business", business, writes=lambda p: True), Move("planner", planner,
            writes=lambda p: bool(api_graph_planner.enabled() and req.get("tools"))),
            Move("math", math), Move("reason", reason), Move("assistant", assistant),
            Move("memory", memory, writes=may_say), Move("schedule", schedule, writes=lambda p: True),
            Move("input", typed, writes=lambda p: bool(api_input_act.enabled() or record_like(p))),
            Move("records", records), Move("files", files)]


def record(root: str, user: str, request: str, result: big_loop.Result) -> None:
    """One line per turn: the request, how it ended and every commit, rolled-back ones included."""
    if not user or user != os.path.basename(user) or user.startswith("."):
        raise ValueError("bad user name")
    path = Path(root) / "users" / user / "turn_graphs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        out.write(json.dumps({"request": request, "status": result.status,
                              "commits": result.state.graph.commits}, ensure_ascii=False) + "\n")


def handle(req: dict[str, Any], ctl: Any, user: str, trace: Any) -> dict[str, Any] | None:
    """The reply for a plain user message, or None for the engine's own pipeline."""
    from api_text import extract_user_text

    request = extract_user_text(req.get("messages") or [{}])
    result = big_loop.run(request, moves(req, ctl, user, trace))
    record(ctl.data, user, request, result)
    for step in result.state.steps:
        trace.decision("big_loop", step.move, step.status, candidates=list(ACTIONS),
                       reason="part %d %s" % (step.part, step.action))
    if result.status == "pass":
        return None
    return {"content": result.text, "tool_calls": result.data.get("tool_calls"), "move": result.move,
            "trace": result.data.get("trace") or result.move}
