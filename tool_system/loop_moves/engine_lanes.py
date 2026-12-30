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
        if name in ("models_a", "models") and getattr(state, "files", ()):
            return None             # they read every file, and the person said which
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


def _received(turn: Turn, name: str) -> Move:
    """What was handed over is read before anything outside is asked. A refusal about it is the
    answer: the web cannot know what the person's own file lacks."""
    def run(part, state):
        if turn.refused:
            return Obs("failed", "; ".join("%s: %s" % pair for pair in turn.refused[:3]), data={"trace": "Received: refused"})
        if name == "read_back" and (part, "documents") in state.tries:
            return None         # read, and it does not say: its first lines are no answer
        got = turn.ctl.loop_lane(name, part)
        if not got:
            return None
        from api_core import render
        if got.get("tables"):           # there is prose beside them, which may still say it
            state.tables = got["tables"]
            state.own_file.add(state.part)
            return Obs("missing", str(render(got)), data={"trace": "Received: not in the tables", "lacks": True, "result": {**got, "own_file": True}})
        status = "done" if got.get("status") == "done" and not got.get("refused") else "failed"
        state.own_file.add(state.part)
        return Obs(status, str(render(got)), data={"trace": "Received: %s" % got.get("status"), "result": {**got, "own_file": True}})
    return Move(name, run, writes=lambda p: bool(turn.files))


def moves(turn: Turn) -> dict[str, Move]:
    return {"received": _received(turn, "received"), "read_back": _received(turn, "read_back"),
            "export": _lane(turn, "export", "Export", writes=True),
            "database": _lane(turn, "database", "Database", writes=True),
            "shell": _lane(turn, "shell", "Shell", writes=True), "code": _lane(turn, "code", "Code"),
            "document_commands": _lane(turn, "document_commands", "Documents", writes=True, rescue=True),
            "research": _lane(turn, "research", "Research"),
            "summarize": _lane(turn, "summarize", "Summarize"),
            "followup": _lane(turn, "followup", "Follow-up"),
            "models_a": _lane(turn, "models_a", "Models"),
            "models": _lane(turn, "models", "Models"),
            "route": _lane(turn, "route", "Route"),
            "claim": _lane(turn, "claim", "Claim check", True), "evidence": _lane(turn, "evidence", "Evidence", True),
            "explain": _lane(turn, "explain", "Explain", True)}
