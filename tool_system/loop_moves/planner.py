"""Tool calls for the client's own tools."""
from __future__ import annotations

import api_graph_planner
import mcp_client
from organ.graph.big_loop import Move, Obs

from .base import Turn, said


def _allowed(turn: Turn, reply: dict | None) -> dict | None:
    """The reply, unless it calls a tool the access profile keeps closed: then it says which."""
    calls = (reply or {}).get("tool_calls") or []
    if not calls:
        return reply
    tools = turn.req["tools"]
    permit, profile = mcp_client.profile_permit(turn.ctl)
    if permit is None:          # an explicit allow list is set instead of a profile
        kept = mcp_client.allowed(tools, mcp_client.read_allow(turn.ctl), mcp_client.read_harmless(turn.ctl))
    else:
        kept = [t for t in tools if mcp_client._fn(t) is not None and permit(mcp_client._fn(t))]
    open_names = {mcp_client._fn(t)["name"] for t in kept}
    closed = sorted({c["function"]["name"] for c in calls} - open_names)
    if not closed:
        return reply
    rule = "the '%s' access profile" % profile["name"] if profile else "the list of allowed tools"
    turn.trace.decision("client_tools", "access", "closed: " + ",".join(closed), candidates=sorted(open_names), reason=rule)
    return {"content": "That needs %s, which %s does not allow. You can change it in the tool access settings."
                       % (", ".join(closed), rule), "tool_calls": None, "status": "declined"}


def moves(turn: Turn) -> dict[str, Move]:
    def planner(part, state):
        if not turn.req.get("tools"):
            return None
        sent = turn.messages(part) if turn.plain else turn.original        # a tool's result comes back as it is
        reply = api_graph_planner.handle({**turn.req, "messages": sent}, turn.trace, state.past, state.attempt)
        if reply and reply.get("more"):
            return Obs("missing", "Planner: " + reply["why"], data={"trace": "Planner: " + reply["why"], "refused": True, "more": True})
        reply = _allowed(turn, reply)
        blocked = mcp_client.secret_call_gate((reply or {}).get("tool_calls"), turn.original)
        if blocked:
            turn.trace.decision("client_tools", "secret", "held back", reason=blocked["trace"])
            return said({**blocked, "status": "declined"}, "Planner", "content")
        return said(reply, "Planner", "content")

    return {"planner": Move("planner", planner, writes=lambda p: bool(turn.req.get("tools")), whole=True)}
