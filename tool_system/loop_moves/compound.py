"""A turn that asks for more than one thing, handled as its parts."""
from __future__ import annotations

from organ.graph.big_loop import Move, Obs

from .base import Turn, status_of


def moves(turn: Turn) -> dict[str, Move]:
    def compound(part, state):
        got = turn.ctl.loop_lane("compound", part)
        if not got:
            return None
        from api_core import render
        return Obs(status_of(got.get("status")), str(render(got)),
                   data={"trace": "Compound: %s" % got.get("status"),
                         "result": got})

    return {"compound": Move("compound", compound, writes=lambda p: True)}
