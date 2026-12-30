"""The math organ on the chat path."""
from __future__ import annotations

import conversation_state

math_organ = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.internal', 'math_organ')

_LAST: dict[str, math_organ.Problem] = {}  # per person and chat, so "what markup is that?" works


def handle(text: str, user: str) -> dict | None:
    got = math_organ.solve(text, _LAST.get(user))
    if got is None:
        return None
    if got.problem is not None:
        _LAST[user] = got.problem
        conversation_state.bounded(_LAST)
    return {"text": got.text, "status": got.status, "steps": got.steps}
