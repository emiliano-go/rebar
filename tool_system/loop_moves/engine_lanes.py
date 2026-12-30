"""The engine's own jobs, one move each (engine side: core_py.registry_api.loop_lane)."""
from __future__ import annotations

from organ.graph.big_loop import Move, Obs

from .base import Turn, status_of

def _lane(turn: Turn, name: str, label: str, after_a_miss: bool = False,
          writes: bool = False, rescue: bool = False) -> Move:
    def run(part, state):
        if after_a_miss and not state.misses:      # only for what was tried and not answered
            return None
        if name == "claim" and state.documents_failed:     # a document question stays with the documents
            return None
        got = turn.ctl.loop_lane(name, part)
        if not got:
            return None
        if rescue:
            from core_py import explain_route
            got = explain_route.rescue(turn.ctl, part, got)
        if got.get("wants"):                       # a search the engine allows: the web move's to make
            state.wanted[state.part] = got["wants"]
            return Obs("missing", "", data={"trace": "%s: search" % label, "wants": "web"})
        from api_core import render
        return Obs(status_of(got.get("status")), str(render(got)),
                   data={"trace": "%s: %s" % (label, got.get("status")),
                         "result": got})

    return Move(name, run, writes=(lambda p: True) if writes else (lambda p: False))


def moves(turn: Turn) -> dict[str, Move]:
    return {"shell": _lane(turn, "shell", "Shell", writes=True), "code": _lane(turn, "code", "Code"),
            "document_commands": _lane(turn, "document_commands", "Documents", writes=True, rescue=True),
            "research": _lane(turn, "research", "Research"),
            "summarize": _lane(turn, "summarize", "Summarize"),
            "followup": _lane(turn, "followup", "Follow-up"),
            "models_a": _lane(turn, "models_a", "Models"),
            "models": _lane(turn, "models", "Models"),
            "route": _lane(turn, "route", "Route"),
            "claim": _lane(turn, "claim", "Claim check", True), "evidence": _lane(turn, "evidence", "Evidence", True),
            "explain": _lane(turn, "explain", "Explain", True)}
