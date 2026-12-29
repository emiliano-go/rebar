"""The user's records, their confirmations and follow-ups."""
from __future__ import annotations

from organ.graph.big_loop import Move, Obs

from .base import Turn, status_of

def moves(turn: Turn) -> dict[str, Move]:
    def records(part, state):
        got = turn.ctl.loop_lane("records", part)
        if not got:
            return None
        from api_core import render
        return Obs(status_of(got.get("status")), str(render(got)),
                   data={"trace": "Records: %s" % got.get("status"),
                         "result": got})

    return {"records": Move("records", records, writes=lambda p: True)}
