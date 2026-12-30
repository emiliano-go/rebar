"""Search the web and quote what answers; the one door out of the user's own data."""
from __future__ import annotations

from core_py import secret_call
from core_py.voice_lines import say
from organ.graph import context, scope
from organ.graph.big_loop import Move, Obs

from .base import Turn

WEB_BUDGET = {"seconds": 9.0}       # no new round after this long: an ordinary person is waiting


def web_answer(query: str, ctl, token=None, number=1) -> Obs:
    """The web finder's answer as an observation: page sentences verbatim with their source, or a
    miss. Nothing is written by a model. organ.web_research decides which finder runs."""
    if not secret_call.asked(query):       # a password is not typed for a search service
        return Obs("missing", say(None, "secret.search"), data={"trace": "Web: a secret stays here"})
    got = ctl.web_look(query, WEB_BUDGET["seconds"], token)
    # "looked": the world was searched, so what it found or did not is what there is to say
    data = {"trace": "Web: %s" % (got.get("reason") or got.get("status")), "looked": True,
            "steps": (got.get("diagnostics") or {}).get("web_loop") or []}     # every search, read and judgement
    if got.get("more"):     # refused so far: on record, not said; the next try looks further
        return Obs("missing", "Web: try %d, no answer yet" % number,
                   data={**data, "refused": True, "more": True, "token": got["token"]})
    if got.get("status") != "done":
        key = "web.unreachable" if got.get("reason") == "web_unreachable" else "web.none"
        if str(got.get("reason", "")).startswith("weather_place"):      # say what is needed
            return Obs("missing", str(got["detail"]), data=data)
        return Obs("missing", say({"ask": query}, key), data=data)
    urls = [s["url"] for s in got.get("sources", []) if s.get("url")][:3]
    return Obs("done", "\n".join([str(got["value"]), *urls]), data={**data, "sources": urls})


def _same(text: str) -> str:
    """Two wordings that differ only in case, spacing or end marks are one question."""
    return " ".join(text.lower().split()).strip(" ?!.")


def may_leave(part: str, sent: bool = False) -> bool:
    """May this request go outside at all, whoever wants it to? `sent`: they said to look there."""
    from organ import web_weather

    if context.unnamed(part):
        return False
    return sent or not scope.own(part) or scope.asked_out(part) or web_weather.asked(part) is not None


def moves(turn: Turn) -> dict[str, Move]:
    asked: dict[str, Obs] = {}      # this turn's searches: one web run for each question

    pending: dict[str, tuple[str, str]] = {}    # part -> the run it is still waiting on

    def look(part, query, state, token=None):
        got = web_answer(query, turn.ctl, token, getattr(state, "attempt", 1))
        if got.data.get("more"):
            pending[part] = (query, got.data["token"])
        else:           # only a finished search answers for a wording again
            asked[_same(part)] = asked[_same(query)] = got
        return got

    def web(part, state):
        if part in pending:
            query, token = pending.pop(part)
            return look(part, query, state, token)
        sent = getattr(state, "place", "") == "web"         # the person said to look there
        if getattr(state, "documents_reading", False) and not (sent or scope.asked_out(part)):
            if not may_leave(part):
                return None
            text = "Web: waiting for the documents, round %d" % state.attempt
            return Obs("missing", text, data={"trace": text, "refused": True, "more": True})
        query = state.wanted.pop(state.part, None)
        if state.part in state.own_file and not (sent or scope.asked_out(part)):
            return None             # their file was read: the web cannot know what it lacks
        if not may_leave(part, sent):
            return None
        # their own records were read and hold nothing: that question stays here unless they ask
        if any(o.data.get("read_miss") for _, o in state.misses) and not (sent or scope.asked_out(part)):
            return None
        # a question about the world (the documents had their turn before this move), or one that
        # nothing answered or whose answer was rolled back: search, if it may
        if query is None and sent and turn.ctl.web_allowed(part, asked=True):
            query = part
        if query is None and not sent and part.rstrip().endswith("?") and turn.ctl.web_allowed(part) \
                and (state.kind == "lookup" or state.misses or state.graph.rejected(part)
                     or getattr(state, "documents_failed", False)):
            query = part
        if query is None:
            return None
        # under both names: what a move asked to have searched, and the question it was asked for
        got = asked.get(_same(part)) or asked.get(_same(query))
        return got or look(part, query, state)

    def who(part, state):
        if not (context.unnamed(part) and state.misses):
            return None
        return Obs("ambiguous", say(None, "web.who"), data={"trace": "Who"})

    return {"web": Move("web", web), "who": Move("who", who)}
