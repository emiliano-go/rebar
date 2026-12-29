"""The input head, the math organ and the reasoner together on the chat path.

REBAR_GRAPH_REASON=0 turns it off. It answers only a finished result: anything it cannot work
out is left to the parts after it. It reads records and saved facts and never changes them.
"""
from __future__ import annotations

import datetime
import os
import re
from pathlib import Path
from typing import Any

from organ.graph import plan, reason_route

_HEAD: list = []
# only a message that asks something or states a figure is worth the head's third of a second
_ASKS = re.compile(r"\d|\?|^\s*(?:who|which|how|what|when|did|is|am|are|was|quién|cuál|cuánto|"
                   r"cuándo|qué)\b", re.IGNORECASE)


def enabled() -> bool:
    return os.environ.get("REBAR_GRAPH_REASON", "1").strip() != "0"


def head() -> reason_route.Head:
    if not _HEAD:
        from model.input_rust import RustInput
        from model.rust_encoder import MODELS

        _HEAD.append(reason_route.head_from(RustInput(MODELS / "operations")))
    return _HEAD[0]


def _statements(root: str, user: str) -> list:
    """The facts in force, the same ones the memory turn reasons over."""
    import api_graph_memory

    if not api_graph_memory.enabled():
        return []
    path = Path(api_graph_memory._path(root, user))
    return api_graph_memory._turn_for(path).memory.list_all()


def handle(text: str, ctl: Any, user: str, trace: Any, linked_only: bool = False
           ) -> dict[str, Any] | None:
    """`linked_only`: just a request whose later steps use an earlier result."""
    from api_pending import is_answer

    if not enabled() or is_answer(text) or not _ASKS.search(text):
        return None
    if linked_only and not any(n.needs is not None for n in plan.build(text)):
        return None
    import api_graph_math

    last = api_graph_math._LAST.get(user)
    if last is not None:  # a follow-up to the previous sum reuses its problem
        math_organ = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.internal', 'math_organ')

        follow = math_organ.solve(text, last)
        if follow is not None and follow.status == "done":
            trace.decision("reason_route", "follow_up", "done", candidates=["done", "pass"],
                           reason=follow.text[:120])
            return {"text": follow.text, "status": "done", "steps": follow.steps}
    ran, nodes = plan.answer(text, _statements(ctl.data, user),
                             lambda archive: list(ctl._load(archive) or []),
                             datetime.date.today(), head())
    done = ran is not None and ran.status == "done"
    trace.decision("reason_route", "plan" if linked_only else "answer",
                   "done" if done else "pass", candidates=["done", "pass"],
                   reason="; ".join(n.text for n in nodes) or
                   (ran.text[:120] if ran is not None else "not an operation"))
    if not done:
        return None
    return {"text": ran.text, "status": "done", "steps": ran.steps}
