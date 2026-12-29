"""Learn commands: teach, query, list, forget, and session context."""
from __future__ import annotations

from organ.graph.big_loop import Move, Obs

from .base import Turn, status_of


def moves(turn: Turn) -> dict[str, Move]:
    def learn(part, state):
        got = turn.ctl.loop_lane("learn", part)
        if not got:
            return None
        from api_core import render
        return Obs(status_of(got.get("status")), str(render(got)),
                   data={"trace": "Learn: %s" % got.get("status"),
                         "result": got})

    return {"learn": Move("learn", learn, writes=lambda p: True)}
