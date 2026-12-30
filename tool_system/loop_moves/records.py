"""The user's records, their confirmations and follow-ups."""
from __future__ import annotations

from organ.graph.big_loop import Move, Obs

from .base import Turn, status_of

# refusals that only say records could not use these words. The screens ("unsupported"), access
# and anything pending are answers, and stay final
NOT_MINE = ("no_action", "no_value", "no_subject", "nonexistent", "no_record", "no_field",
            "unsupported_field", "no_tool")

def moves(turn: Turn) -> dict[str, Move]:
    def records(part, state):
        got = turn.ctl.loop_lane("records", part)
        if not got:
            return None
        from api_core import render
        data = {"trace": "Records: %s" % got.get("status"), "result": got}
        if got.get("status") == "abstain" and got.get("reason") in NOT_MINE:
            return Obs("missing", str(render(got)), data={**data, "released": True})
        return Obs(status_of(got.get("status")), str(render(got)), data=data)

    # A statement gets the last word here. A question that changed nothing does not: a
    # miss in the user's records leaves the other moves their turn (a write still ends it).
    return {"records": Move("records", records, writes=lambda p: not p.rstrip().endswith("?"))}
