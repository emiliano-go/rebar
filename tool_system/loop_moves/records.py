"""What is left in the engine's pipeline: the user's records, their confirmations and
follow-ups, and conversation."""
from __future__ import annotations

from organ.graph.big_loop import Move, Obs

from .base import Turn

def moves(turn: Turn) -> dict[str, Move]:
    def pipeline(part, state):
        if getattr(state, "documents_failed", False) and turn.plain:
            return Obs("failed", "No accepted answer in the documents.",
                       data={"trace": "Engine: skipped after documents miss"})
        turn.ctl.web_turn_begin()
        query = None
        try:
            got = turn.engine(turn.messages(part) if turn.plain else turn.original)
        finally:
            query = turn.ctl.web_turn_end()
        data = {"send": got, "tool_calls": got.get("tool_calls"), "trace": "Engine"}
        if query and got["status"] != "done":
            state.wanted[state.part] = query
            return Obs("missing", got["text"], data={**data, "wants": "web"})
        return Obs(got["status"], got["text"], data=data)

    return {"engine": Move("engine", pipeline, writes=lambda p: turn.plain and turn.may_say(p))}
