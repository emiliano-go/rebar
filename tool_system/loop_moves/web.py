"""Search the web and quote what answers."""
from __future__ import annotations

from organ.graph.big_loop import Move, Obs

from .base import Turn

WEB_BUDGET = {"seconds": 9.0}       # no new round after this long: an ordinary person is waiting


def web_answer(query: str) -> Obs:
    """The web finder's answer as an observation: page sentences verbatim with their source, or a
    miss. Nothing is written by a model. organ.web_research decides which finder runs."""
    from core_py.voice_lines import say
    from organ import web_research

    got = web_research.run_find_research(query, timeout_s=WEB_BUDGET["seconds"])
    data = {"trace": "Web: %s" % (got.get("reason") or got.get("status"))}
    if got.get("status") != "done":
        key = "web.unreachable" if got.get("reason") == "web_unreachable" else "web.none"
        if str(got.get("reason", "")).startswith("weather_place"):      # say what is needed
            return Obs("missing", str(got["detail"]), data=data)
        return Obs("missing", say({"ask": query}, key), data=data)
    urls = [s["url"] for s in got.get("sources", []) if s.get("url")][:3]
    return Obs("done", "\n".join([str(got["value"]), *urls]), data={**data, "sources": urls})


def moves(turn: Turn) -> dict[str, Move]:
    def web(part, state):
        query = state.wanted.pop(state.part, None)
        # something answered a question but did not fulfil it: search, if it may
        if query is None and part.rstrip().endswith("?") and state.graph.rejected(part) \
                and turn.ctl.web_allowed(part):
            query = part
        return None if query is None else web_answer(query)

    return {"web": Move("web", web)}
