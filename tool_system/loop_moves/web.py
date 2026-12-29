"""Search the web and quote what answers; the one door out of the user's own data."""
from __future__ import annotations

from organ.graph import context, scope
from organ.graph.big_loop import Move, Obs

from .base import Turn

WEB_BUDGET = {"seconds": 9.0}       # no new round after this long: an ordinary person is waiting


def web_answer(query: str, ctl) -> Obs:
    """The web finder's answer as an observation: page sentences verbatim with their source, or a
    miss. Nothing is written by a model. organ.web_research decides which finder runs."""
    from core_py.voice_lines import say

    got = ctl.web_look(query, WEB_BUDGET["seconds"])
    data = {"trace": "Web: %s" % (got.get("reason") or got.get("status"))}
    if got.get("status") != "done":
        key = "web.unreachable" if got.get("reason") == "web_unreachable" else "web.none"
        if str(got.get("reason", "")).startswith("weather_place"):      # say what is needed
            return Obs("missing", str(got["detail"]), data=data)
        return Obs("missing", say({"ask": query}, key), data=data)
    urls = [s["url"] for s in got.get("sources", []) if s.get("url")][:3]
    return Obs("done", "\n".join([str(got["value"]), *urls]), data={**data, "sources": urls})


def may_leave(part: str) -> bool:
    """May this request go outside at all, whoever wants it to?"""
    from organ import web_weather

    if context.unnamed(part):
        return False
    return not scope.own(part) or scope.asked_out(part) or web_weather.asked(part) is not None


def moves(turn: Turn) -> dict[str, Move]:
    def web(part, state):
        if getattr(state, "documents_failed", False) and not scope.asked_out(part):
            return None
        query = state.wanted.pop(state.part, None)
        if not may_leave(part):
            return None
        # a question nothing answered, or whose answer was rolled back: search, if it may
        if query is None and part.rstrip().endswith("?") and (state.misses or state.graph.rejected(part)) \
                and turn.ctl.web_allowed(part):
            query = part
        return None if query is None else web_answer(query, turn.ctl)

    def who(part, state):
        if not (context.unnamed(part) and state.misses):
            return None
        return Obs("ambiguous", "Who do you mean? Tell me the name and I'll look.", data={"trace": "Who"})

    return {"web": Move("web", web), "who": Move("who", who)}
