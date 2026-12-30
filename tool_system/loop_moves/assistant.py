"""Assistant requests."""
from __future__ import annotations

import api_graph_assistant
from organ.graph.big_loop import Move

from .base import Turn, said

def moves(turn: Turn) -> dict[str, Move]:
    def assistant(part, state):
        if not api_graph_assistant.enabled():
            return None
        got = api_graph_assistant.handle(turn.messages(part), trace=turn.trace, kind=state.kind)
        return said({**got, "status": "done"}, "Assistant: %s" % got["status"]) if got else None

    return {"assistant": Move("assistant", assistant)}
