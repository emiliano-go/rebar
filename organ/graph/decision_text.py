"""What the decision head reads: one text form of a GraphView, used for training and serving alike."""
from __future__ import annotations

from organ.graph.heads import GraphView

_LIMIT = 220


def view_text(view: GraphView) -> tuple[str, str]:
    """(the request, what has happened), newest first so truncation drops the oldest."""
    seen = ["%s [%s]: %s" % (o["move"], o["status"], str(o["text"])[:_LIMIT])
            for o in reversed(view.observations)]
    latest = seen[0] if seen else "nothing yet"
    before = " | ".join(seen[1:]) or "nothing"
    return view.request, "latest: %s | before: %s | steps left: %d" % (latest, before, view.steps_left)
