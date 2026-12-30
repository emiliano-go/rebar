"""What to remember and recall."""
from __future__ import annotations

import api_graph_memory
from organ.graph.big_loop import Move

from .base import Turn, said

def moves(turn: Turn) -> dict[str, Move]:
    def memory(part, state):
        if not api_graph_memory.enabled():
            return None
        return said(api_graph_memory.handle(part, turn.ctl.data, turn.user, trace=turn.trace, talk=turn.talk,
                                           facts=turn.ctl._read("facts") or []), "Memory (graph)")

    return {"memory": Move("memory", memory, writes=turn.may_say,
                           snapshot=lambda: api_graph_memory.snapshot(turn.user, turn.talk))}
