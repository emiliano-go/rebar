"""Pictures."""
from __future__ import annotations

from organ.graph.big_loop import Move, Obs

from .base import Turn, status_of

def moves(turn: Turn) -> dict[str, Move]:
    def vision(part, state):
        if not turn.shown:
            return None
        from api_core import render
        from organ.visual_organ import handle_visual_chat_turn

        got = handle_visual_chat_turn(turn.shown, part, ctl=turn.ctl, user=turn.user, on_event=None)
        status = got.get("status") if isinstance(got, dict) else None
        if not turn.images and status != "done":        # asked later, and the picture does not show it
            return Obs("missing", "", data={"trace": "Vision: %s" % status, "refused": True})
        return Obs(status_of(status), str(render(got)),
                   data={"trace": "Vision: %s" % status, "result": got,
                         "looked": status != "done"})      # its miss says what the picture lacks

    return {"vision": Move("vision", vision)}
