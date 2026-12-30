"""Reminders and schedule."""
from __future__ import annotations

import re

import api_graph_schedule
from organ.graph.big_loop import Move

from .base import Turn, said

def moves(turn: Turn) -> dict[str, Move]:
    def schedule(part, state):
        if not api_graph_schedule.enabled():
            return None
        if not re.search(
                r"\b(?:remind|reminder|reminders|schedule|scheduled|"
                r"scheduling|calendar|meeting|meetings|appointment|"
                r"appointments|agenda|event|events|due)\b", part, re.I):
            return None
        if turn.ctl._code_commands_look_like(part):
            return None
        got = api_graph_schedule.handle(part, turn.ctl, turn.talk, api_graph_schedule.offers_question(turn.req), trace=turn.trace)
        return said(got, "Schedule (graph)", "content")

    return {"schedule": Move("schedule", schedule, writes=lambda p: True,
                             snapshot=lambda: api_graph_schedule.snapshot(turn.talk))}
