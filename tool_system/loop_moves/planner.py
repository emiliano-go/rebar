"""Tool calls for the client's own tools."""
from __future__ import annotations

import api_graph_planner
from organ.graph.big_loop import Move

from .base import Turn, said

def moves(turn: Turn) -> dict[str, Move]:
    def planner(part, state):
        if not turn.req.get("tools"):
            return None
        sent = turn.messages(part) if turn.plain else turn.original        # a tool's result comes back as it is
        return said(api_graph_planner.handle({**turn.req, "messages": sent}, turn.trace, always=True), "Planner", "content")

    return {"planner": Move("planner", planner, writes=lambda p: bool(turn.req.get("tools")), whole=True)}
