"""The input head: a yes or no to what it asked, and record requests in the user's own words."""
from __future__ import annotations

import api_input_act
from organ.graph.big_loop import Move

from .base import Turn, said

def moves(turn: Turn) -> dict[str, Move]:
    def confirm(part, state):
        # whatever asked for a yes is owed the answer
        return said(api_input_act.handle(turn.messages(part), turn.ctl, turn.user, turn.chat, turn.trace, answer_only=True), "Input head")

    def typed(part, state):
        got = said(api_input_act.handle(turn.messages(part), turn.ctl, turn.user, turn.chat, turn.trace,
                                         kind=state.kind, sure=state.sure), "Input head")
        if got:
            got.data["lost"] = bool(got.data["result"].get("lost"))
            got.data["store"] = True        # held to what the message states
        return got

    return {"confirm": Move("confirm", confirm, snapshot=lambda: api_input_act.snapshot(turn.user, turn.chat)),
            "input": Move("input", typed, writes=lambda p: True,
                          snapshot=lambda: api_input_act.snapshot(turn.user, turn.chat))}
