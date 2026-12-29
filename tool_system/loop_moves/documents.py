"""A question the loaded documents answer."""
from __future__ import annotations

import re

from organ.graph.big_loop import Move, Obs

from .base import Turn

_QUESTION = re.compile(r"\s*(what|which|who|whom|whose|when|where|why|how)\b", re.I)


def moves(turn: Turn) -> dict[str, Move]:
    def documents(part, state):
        # only a question: commands about documents are their own move
        if not (part.rstrip().endswith("?") or _QUESTION.match(part)):
            return None
        had_documents = getattr(turn.ctl, "docs", None) is not None
        got = turn.ctl.documents_answer(part)
        if not got:
            if state is not None and (had_documents or getattr(turn.ctl, "docs", None) is not None):
                state.documents_failed = True
            return None
        from api_core import render
        return Obs("done", str(render(got)), data={"trace": "Documents: done"})

    return {"documents": Move("documents", documents)}
