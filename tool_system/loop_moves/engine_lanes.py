"""The engine's own jobs, one move each (engine side: core_py.registry_api.loop_lane)."""
from __future__ import annotations

from organ.graph.big_loop import Move, Obs

from .base import Turn, status_of

def _own_records(ctl, part: str, got: dict) -> dict:
    """"No tool" for a question about their own records says so, and that the web is not asked."""
    if not (got.get("status") == "abstain" and got.get("reason") == "no_tool"
            and ctl._personal_ask(part) and ctl._surface("web").get("may_answer_personal") is not True):
        return got
    from core_py.handle_core import _store_could_hold

    note = "asks about your own records, so it is not answered from the web"
    if _store_could_hold(part, ctl.tools):
        return {**got, "note": got.get("note") or note}
    return {"status": "abstain", "reason": "no_record", "detail": "nothing in your records mentions that",
            "note": note}


def _lane(turn: Turn, name: str, label: str, after_a_miss: bool = False,
          writes: bool = False, rescue: bool = False) -> Move:
    def run(part, state):
        if after_a_miss and not state.misses:      # only for what was tried and not answered
            return None
        if name == "claim":
            from .web import may_leave
            if not (may_leave(part) and turn.ctl.web_allowed(part)):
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
        if name == "route":
            got = _own_records(turn.ctl, part, got)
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
