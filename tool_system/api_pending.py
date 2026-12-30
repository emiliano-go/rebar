"""A yes answers only the question just asked.

Several parts of a chat turn can hold a change until the person agrees. Any other turn drops
it, whoever answers that turn, so a later "yes" can never run something forgotten.
"""
from __future__ import annotations

import re

import conversation_state
from core_py.shared import DROP_PENDING, pure_confirm, pure_decline

_ASIDE = re.compile(r"\s*(?:help|status|what(?:'s| is) pending|which one)\b", re.IGNORECASE)


def is_answer(text: str) -> bool:
    return bool(pure_confirm(text) or pure_decline(text))


def waits(ctl, user: str, chat: str) -> bool:
    """Whether anything put a question to this person in this chat that is still open."""
    import api_graph_business
    import api_graph_memory
    import api_graph_schedule
    import api_input_act
    talk = conversation_state.slot(user, chat)
    return bool(api_input_act._PENDING.get((user, chat)) or api_graph_business._WAITING.get(talk)
                or api_graph_memory._WAITING.get(talk)
                or any(t.pending or t.cancelling for t in api_graph_schedule._turns(talk))
                or ctl.pending)


def new_turn(user: str, chat: str, text: str) -> None:
    """Call first on every chat turn: unless it is a bare answer, nothing stays waiting here."""
    if is_answer(text) or _ASIDE.match(text):
        return
    import api_graph_business
    import api_graph_memory
    import api_graph_schedule
    import api_input_act
    talk = conversation_state.slot(user, chat)
    api_graph_business.drop(talk)
    api_graph_memory.drop(talk)
    api_graph_schedule.drop(talk)
    api_input_act.drop(user, chat)


def answered_elsewhere(ctl, text: str, user: str, chat: str) -> None:
    """Call when something other than the record engine answered: the engine never saw this
    turn, so it must be told to forget what it was asking."""
    if not is_answer(text) and not _ASIDE.match(text):
        # the engine keeps what it asks per chat session: drop it there
        ctl.turn(DROP_PENDING, actor=user, session_id=chat)
