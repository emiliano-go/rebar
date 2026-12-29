"""Assistant requests."""
from __future__ import annotations

import api_graph_assistant
from organ.graph.big_loop import Move

from .base import Turn, said

def moves(turn: Turn) -> dict[str, Move]:
    def assistant(part, state):
        if turn.plain or not api_graph_assistant.enabled():
            return None
        return said(api_graph_assistant.handle(turn.messages(part), trace=turn.trace), "Assistant")

    return {"assistant": Move("assistant", assistant)}
