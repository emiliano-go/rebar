"""Plan a request with several steps as a small graph: one node per part, an edge where a part
points back at an earlier result ("... and add 21% VAT to that").

The whole request is read first. It is split only when that fails or when it points back, and
a plan is answered only when every node ran: half a chain is not an answer.
"""
from __future__ import annotations

import datetime
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from core_py.voice_lines import say
from organ.graph import reason_route
from organ.internal import record_query, steps
from organ.internal.record_facts import Facts, of_record  # noqa: F401  (for the move that loads the records)

_JOIN = re.compile(r"(?:[?;.]+\s+|,?\s+\b(?:and then|then|and also|after that|y luego|luego)\b\s+"
                   r"|,\s+and\s+)", re.IGNORECASE)
_BACK = re.compile(r"\b(?:that (?:amount|total|figure|number|result|price)|the (?:result|total|"
                   r"answer)|that|it|this)\b", re.IGNORECASE)


@dataclass
class Node:
    text: str
    needs: int | None  # the node whose figure this one uses
    ran: steps.Ran | None = None


def parts(request: str) -> list[str]:
    return [p.strip(" ,.?!") for p in _JOIN.split(request) if len(p.strip(" ,.?!").split()) >= 2]


def build(request: str) -> list[Node]:
    out: list[Node] = []
    for text in parts(request):
        out.append(Node(text, len(out) - 1 if out and _BACK.search(text) else None))
    return out


def _lookup(text: str, rows, today) -> steps.Ran | None:
    """A part that only asks for a figure from the records."""
    asked = re.sub(r"^(?:what(?:'s| is| was| are)?|how much(?: is| are)?|show me|tell me|find|"
                   r"get|take)\s+", "", text, flags=re.IGNORECASE)
    try:
        found = record_query.number(asked, rows, today)
    except record_query.Unreadable:
        return None
    if not found:
        return None
    shown = f"{found.value:,}" + (f" {found.unit}" if found.unit else "")
    return steps.Ran(say(None, "steps.result", value=shown), "done", found.value, found.unit)


def answer(request: str, statements: Sequence, rows: Callable[[str], list[dict]],
           today: datetime.date, head=None):
    """(steps.Ran or None, the plan as nodes)."""
    nodes = build(request)
    linked = any(n.needs is not None for n in nodes)
    if not linked:
        ran, _ = reason_route.answer(request, statements, rows, today, head)
        if len(nodes) < 2 or (ran is not None and ran.status == "done"):
            return ran, []
    first_missing = None
    for node in nodes:
        text = node.text
        if node.needs is not None:
            value = nodes[node.needs].ran.value
            if value is None:
                return None, []
            text = _BACK.sub(f"{value}", text, count=1)
        node.ran, _ = reason_route.answer(text, statements, rows, today, head)
        if node.ran is None or node.ran.status != "done":
            looked = _lookup(text, rows, today)
            node.ran, first_missing = looked or node.ran, first_missing or node.ran
        if node.ran is None or node.ran.status != "done":
            return (first_missing if node.needs is None else None), []
    joined = "\n\n".join(n.ran.text for n in nodes)
    return steps.Ran(joined, "done", nodes[-1].ran.value, nodes[-1].ran.money), nodes
