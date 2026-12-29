"""Unresolved references: ask which candidate the user meant."""
from __future__ import annotations

from organ.graph.big_loop import Move, Obs

from .base import Turn, status_of


def moves(turn: Turn) -> dict[str, Move]:
    def referents(part, state):
        got = turn.ctl.loop_lane("referents", part)
        if not got:
            return None
        from api_core import render
        return Obs(status_of(got.get("status")), str(render(got)),
                   data={"trace": "Referents: %s" % got.get("status"),
                         "result": got})

    return {"referents": Move("referents", referents)}
