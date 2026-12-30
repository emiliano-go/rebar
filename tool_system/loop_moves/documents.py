"""A question the loaded documents answer."""
from __future__ import annotations

import re

from core_py.voice_lines import say
from organ.graph.big_loop import Move, Obs

from .base import Turn

_QUESTION = re.compile(r"\s*(what|which|who|whom|whose|when|where|why|how)\b", re.I)


ROUNDS = 4      # batches of passages judged for one question, so that other moves keep their turns


def _nearest(why: dict | None) -> tuple[str, str] | None:
    """The line the reader picked and would not call an answer, because it does not name what was asked
    about: (the quote with its file, what it does not name). Shown only to who said it is in there."""
    for one in reversed((why or {}).get("tries", ())):
        said = one.get("why") or {}
        if said.get("stage") == "subject" and said.get("quoted"):
            return said["quoted"], " ".join(said["missing"])
    return None


def moves(turn: Turn) -> dict[str, Move]:
    readings: dict[str, dict] = {}      # this turn's reading: one record for each question

    def documents(part, state):
        # only a question: commands about documents are their own move
        if not (part.rstrip().endswith("?") or _QUESTION.match(part)):
            return None
        had_documents = getattr(turn.ctl, "docs", None) is not None
        number = getattr(state, "attempt", 1)     # each try reads passages no earlier one judged
        past = readings.get(part, {"judged": [], "more": True})
        if not past["more"]:
            return None
        got = turn.ctl.documents_answer(part, past["judged"], past.get("kept", []), getattr(state, "tables", ()))
        # refused, with passages it had not judged before: there may be others further down
        refused = got["answer"] is None and got["status"] == "abstain" and got["new"] > 0
        readings[part] = {"judged": got["judged"], "kept": got["kept"], "more": refused and number < ROUNDS,
                          "near": _nearest(got["why"]) or past.get("near")}
        if state is not None:      # web waits while passages are left to judge
            state.documents_reading = not got["answer"] and readings[part]["more"]
        if not got["answer"]:
            if state is not None and not readings[part]["more"] \
                    and (had_documents or getattr(turn.ctl, "docs", None) is not None):
                state.documents_failed = True    # read to the end: the reply says so
            near = readings[part]["near"] if getattr(state, "place", "") == "documents" else None
            if near and not readings[part]["more"]:
                return Obs("missing", say({"ask": part}, "elsewhere.nearest", quote=near[0], missing=near[1]),
                           data={"trace": "Documents: nearest line", "why": got["why"], "nearest": True})
            if not refused:
                return None
            text = "Documents: round %d, not stated in %d passages" % (number, got["new"])
            return Obs("missing", text, data={"trace": text, "why": got["why"], "refused": True,
                                              "more": readings[part]["more"]})
        from api_core import render
        return Obs("done", str(render(got["answer"])),
                   data={"trace": "Documents: done", "why": got["why"],
                         "round": number, "result": got["answer"]})

    return {"documents": Move("documents", documents)}
