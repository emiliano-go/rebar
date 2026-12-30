"""The user's records, their confirmations and follow-ups."""
from __future__ import annotations

from datetime import datetime

from core_py.shared_words import _vocabulary, possessive_tail, store_forms, subject_word
from organ.graph.big_loop import Move, Obs
from organ.internal.timex import read_when

from .base import Turn, status_of

def _asked_for(ctl, part: str, got: dict) -> str:
    """The thing a lookup asks about, when it is none of the store's own words and no date."""
    if got.get("action") not in ("query", "total") or got.get("status") != "done":
        return ""
    tool = str(got.get("tool") or "")
    spec = (getattr(ctl, "tools", None) or {}).get(tool) or {"name": tool}
    known = _vocabulary(spec) | store_forms(tool, spec)
    rest = read_when(part, datetime.now().astimezone()).rest or part.lower()
    word = (subject_word(rest, known) or possessive_tail(rest) or "").lower()
    return "" if word in known or word.rstrip("s") in known else word


def moves(turn: Turn) -> dict[str, Move]:
    def records(part, state):
        got = turn.ctl.loop_lane("records", part)
        if not got:
            return None
        from api_core import render
        data = {"trace": "Records: %s" % got.get("status"), "result": got, "store": True}
        if asked := _asked_for(turn.ctl, part, got):
            data["asked"] = asked
        return Obs(status_of(got.get("status")), got.get("content") or str(render(got)), data=data)

    # A statement gets the last word here. A question that changed nothing does not: a
    # miss in the user's records leaves the other moves their turn (a write still ends it).
    return {"records": Move("records", records, writes=lambda p: not p.rstrip().endswith("?"))}
