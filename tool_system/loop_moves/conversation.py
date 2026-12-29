"""Clock, help/status, and deterministic smalltalk."""
from __future__ import annotations

from organ.graph.big_loop import Move, Obs

from .base import Turn, status_of, said


def moves(turn: Turn) -> dict[str, Move]:
    def conversation(part, state):
        got = turn.ctl.loop_lane("conversation", part)
        if not got:
            return None
        from api_core import render
        return Obs(status_of(got.get("status")), str(render(got)),
                   data={"trace": "Conversation: %s" % got.get("status"),
                         "result": got})

    return {"conversation": Move("conversation", conversation)}
