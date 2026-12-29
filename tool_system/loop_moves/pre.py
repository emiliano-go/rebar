"""Small pre-routing stages: machine notices, settings commands, offers, stock, ask-back, definitions."""
from __future__ import annotations

from organ.graph.big_loop import Move, Obs

from .base import Turn, status_of


def _stage(turn: Turn, name: str, label: str, after_a_miss: bool = False) -> Move:
    def run(part, state):
        if after_a_miss and not state.misses:
            return None
        got = turn.ctl.loop_lane(name, part)
        if not got:
            return None
        from api_core import render
        return Obs(status_of(got.get("status")), str(render(got)),
                   data={"trace": "%s: %s" % (label, got.get("status")),
                         "result": got})
    return Move(name, run, writes=lambda p: False)


def moves(turn: Turn) -> dict[str, Move]:
    return {
        "machine": _stage(turn, "machine", "Machine"),
        "autoweb": _stage(turn, "autoweb", "Auto-web"),
        "window": _stage(turn, "window", "Window"),
        "doc_window": _stage(turn, "doc_window", "Document window"),
        "docwindow": _stage(turn, "docwindow", "Document window"),
        "web_offer": _stage(turn, "web_offer", "Web offer"),
        "stock": _stage(turn, "stock", "Stock"),
        "askback": _stage(turn, "askback", "Ask-back"),
        "definition": _stage(turn, "definition", "Definition", after_a_miss=True),
        "explain_early": _stage(turn, "explain_early", "Explain early"),
    }
