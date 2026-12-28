"""Steps that build on each other, and word problems."""
from __future__ import annotations

import api_graph_math
import api_graph_reason
from organ.graph.big_loop import Move

from .base import Turn, said

def moves(turn: Turn) -> dict[str, Move]:
    def linked(part, state):
        if not api_graph_reason.enabled():
            return None
        return said(api_graph_reason.handle(part, turn.ctl, turn.user, turn.trace, linked_only=True), "Plan")

    def math(part, state):
        return said(api_graph_math.handle(part, turn.user), "Math") if api_graph_math.enabled() else None

    def reason(part, state):
        return said(api_graph_reason.handle(part, turn.ctl, turn.user, turn.trace), "Math")

    return {"linked": Move("linked", linked), "math": Move("math", math), "reason": Move("reason", reason)}
