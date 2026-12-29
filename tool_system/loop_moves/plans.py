"""Steps that build on each other, and word problems."""
from __future__ import annotations

import api_graph_math
import api_graph_reason
from organ.graph.big_loop import Move, Obs

from .base import Turn, said, status_of

def moves(turn: Turn) -> dict[str, Move]:
    def linked(part, state):
        if not api_graph_reason.enabled():
            return None
        return said(api_graph_reason.handle(part, turn.ctl, turn.user, turn.trace, linked_only=True), "Plan")

    def math(part, state):
        if turn.plain:
            got = turn.ctl.loop_lane("currency", part)
            if got is None:
                got = turn.ctl.loop_lane("calculator", part)
            if got is not None:
                from api_core import render
                got.setdefault("ask", part)
                return Obs(status_of(got.get("status")), str(render(got)),
                           data={"trace": "Math: %s" % got.get("status"),
                                 "result": got})
            return None
        if api_graph_math.enabled():
            got = api_graph_math.handle(part, turn.user)
            if got is not None:
                return said(got, "Math")
        return None

    def reason(part, state):
        if turn.plain:
            return None
        return said(api_graph_reason.handle(part, turn.ctl, turn.user, turn.trace), "Math")

    def plan(part, state):
        got = turn.ctl.loop_lane("plan", part)
        if not got:
            return None
        from api_core import render
        return Obs(status_of(got.get("status")), str(render(got)),
                   data={"trace": "Plan: %s" % got.get("status"),
                         "result": got})

    return {"linked": Move("linked", linked), "math": Move("math", math),
            "reason": Move("reason", reason), "plan": Move("plan", plan, writes=lambda p: True)}
