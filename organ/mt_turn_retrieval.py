"""Relevance-retrieved tool results for the multi-turn planner prompt.

The planner prompt has room for two ``Previous tool result`` lines.  The
naive choice is the two most recent results; that loses an earlier turn in a
long context when the current request refers back to it.  This organ picks
the most recent result plus the highest-scoring older result (or fills both
slots from relevance when there are only older rows).

Only observed results from ``DialogueState.tool_history`` are searched.  No
benchmark data or initial state is read.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

_STOP = frozenset("""
a an and are as at be been being but by can could did do does for from had has
have he her him his how i if in into is it its me my no not of on or our out
please she so some such than that the their them then there these they this to
too us was we were what when where which who will with would you your
""".split())
_WORD = re.compile(r"[a-z0-9_]+")


def _terms(text: Any) -> list[str]:
    return [w for w in _WORD.findall(str(text or "").lower())
            if len(w) > 2 and w not in _STOP]


def _row_text(row: dict[str, Any]) -> str:
    args = row.get("args") or {}
    if isinstance(args, dict):
        arg_text = " ".join(
            "%s %s" % (k, v) for k, v in args.items())
    else:
        arg_text = str(args)
    return " ".join((
        str(row.get("name") or ""),
        arg_text,
        str(row.get("result") or ""),
    ))


def _render(row: dict[str, Any], limit: int = 260) -> str:
    """Render the raw result, matching the planner's training prompt shape."""
    return " ".join(str(row.get("result") or "").split())[:limit]


def rank_history(query: str, history: list[dict[str, Any]],
                 limit: int = 0) -> list[tuple[float, int]]:
    """Return ``(score, index)`` for history rows, best first."""
    q_terms = Counter(_terms(query))
    if not q_terms or not history:
        return []
    docs = [Counter(_terms(_row_text(row))) for row in history]
    df = Counter()
    for doc in docs:
        df.update(set(doc))
    n = len(history)
    scored = []
    for index, doc in enumerate(docs):
        score = 0.0
        for term, qf in q_terms.items():
            if doc.get(term):
                idf = 1.0 + (n / (1.0 + df.get(term, 0)))
                score += (1.0 + qf) * idf * (1.0 + min(doc[term], 5))
        if score > 0:
            scored.append((score, index))
    scored.sort(key=lambda item: (-item[0], -item[1]))
    return scored[:limit] if limit else scored


def select_rows(query: str, state: Any, recent: int = 1,
                extra: int = 1) -> list[dict[str, Any]]:
    """Pick the latest rows plus relevant older rows, up to capacity.

    With the defaults (1 + 1) the prompt window stays exactly two results:
    the newest result always stays, and an older result displaces the
    second-newest only when it has a positive relevance score.
    """
    history = list(getattr(state, "tool_history", []) or [])
    history = [row for row in history if isinstance(row, dict)]
    if not history:
        return []
    recent = max(0, int(recent))
    extra = max(0, int(extra))
    capacity = max(1, recent + extra)
    picked: set[int] = set()
    for index in range(max(0, len(history) - recent), len(history)):
        picked.add(index)
    scored = rank_history(query, history)
    older = [index for index in range(len(history))
             if index not in picked]
    for _score, index in scored:
        if len(picked) >= capacity:
            break
        if index in older:
            picked.add(index)
    # Fill unused slots with the remaining most recent rows so a history
    # with no lexical overlap still keeps its latest two results.
    while len(picked) < capacity:
        remaining = [i for i in range(len(history)) if i not in picked]
        if not remaining:
            break
        picked.add(remaining[-1])
    return [history[i] for i in sorted(picked)]


def select_previous(query: str, state: Any, recent: int = 1,
                    extra: int = 1) -> list[str]:
    """Return prompt-ready previous results ordered oldest first."""
    rows = select_rows(query, state, recent=recent, extra=extra)
    return [_render(row) for row in rows]


def enabled(environ: Any = None) -> bool:
    import os
    env = os.environ if environ is None else environ
    return str(env.get("REBAR_MT_TURN_RETRIEVAL", "1")).strip() not in (
        "0", "false", "no", "off", "")
