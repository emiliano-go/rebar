"""Clock, help/status, and deterministic smalltalk."""
from __future__ import annotations

from organ.graph.big_loop import Move, Obs

from core_py import voice_lines

from .base import Turn, status_of, said

SURE = 0.6      # below this the kind is a guess, and the other organs are asked


def moves(turn: Turn) -> dict[str, Move]:
    def conversation(part, state):
        got = turn.ctl.loop_lane("conversation", part)
        if not got:
            return None
        from api_core import render
        return Obs(status_of(got.get("status")), str(render(got)),
                   data={"trace": "Conversation: %s" % got.get("status"),
                         "result": got})

    def heard(part, state):
        """Small talk with nothing to answer: said so, not refused."""
        return Obs("done", voice_lines.say(None, "chat.heard", _extra=(part,)), data={"trace": "Chat"}) if state.sure >= SURE else None

    def decline(part, state):
        """What no store, page or sum can tell or do: said once, without trying the others."""
        return Obs("done", voice_lines.say(None, "refusal.out_of_reach", _extra=(part,)), data={"trace": "Out of reach"}) if state.sure >= SURE else None

    return {"conversation": Move("conversation", conversation), "heard": Move("heard", heard), "decline": Move("decline", decline)}
