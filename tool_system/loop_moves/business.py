"""Business requests, and a figure straight from the records for one part of a chain."""
from __future__ import annotations

import datetime

import api_graph_business
from organ.graph.plan import _lookup
from organ.graph.big_loop import Move, Obs

from .base import Turn, said

def moves(turn: Turn) -> dict[str, Move]:
    def business(part, state):
        if not api_graph_business.enabled():
            return None
        return said(api_graph_business.handle(part, turn.user, turn.ctl, turn.before(part)), "Business")

    def figure(part, state):
        if len(state.parts) < 2:
            return None
        got = _lookup(part, lambda archive: list(turn.ctl._load(archive) or []), datetime.date.today())
        return None if got is None else Obs("done", got.text, value=str(got.value), data={"trace": "Records: done"})

    return {"business": Move("business", business, writes=lambda p: True,
                             snapshot=lambda: api_graph_business.snapshot(turn.user)),
            "figure": Move("records", figure)}
