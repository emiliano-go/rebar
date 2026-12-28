"""A yes answers only the question just asked.

Several parts of a chat turn can hold a change until the person agrees. Any other turn drops
it, whoever answers that turn, so a later "yes" can never run something forgotten.
"""
from __future__ import annotations

import re

from core_py.shared import DROP_PENDING, pure_confirm, pure_decline

_SPANISH = re.compile(r"\s*(?:sí|si|claro|confirmo|dale|hazlo)\s*[.!]?\s*$", re.IGNORECASE)
_ASIDE = re.compile(r"\s*(?:help|status|what(?:'s| is) pending|which one)\b", re.IGNORECASE)


def is_answer(text: str) -> bool:
    return bool(pure_confirm(text) or pure_decline(text) or _SPANISH.match(text))


def new_turn(user: str, text: str) -> None:
    """Call first on every chat turn: unless it is a bare answer, nothing stays waiting here."""
    if is_answer(text) or _ASIDE.match(text):
        return
    import api_graph_business
    import api_graph_memory
    import api_graph_schedule
    import api_input_act
    api_graph_business.drop(user)
    api_graph_memory.drop(user)
    api_graph_schedule.drop(user)
    api_input_act.drop(user)


def answered_elsewhere(ctl, text: str, session: str | None) -> None:
    """Call when something other than the record engine answered: the engine never saw this
    turn, so it must be told to forget what it was asking."""
    if not is_answer(text) and not _ASIDE.match(text):
        # the engine keeps what it asks per chat session: drop it there
        ctl.handle(DROP_PENDING, **({"session_id": session} if session else {}))
