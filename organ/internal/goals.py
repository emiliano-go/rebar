"""Splitting a request into parts, and deciding which actions it actually asked for."""
from __future__ import annotations

import re

_SPLIT = re.compile(
    r"(?:,?\s+and after that\s+|,?\s+after that,?\s+|,?\s+and then\s+|,?\s+then\s+|;\s+|"
    r"\.\s+Also,?\s+|\.\s+(?=[A-Z])|,?\s+and also\s+|,?\s+and\s+)", re.IGNORECASE)


# "compare a.txt and b.txt", "between Ana and Ben": this "and" joins two names, it is not a new part
_NAME_FIRST = re.compile(r"""^(?:['"]|\d|[\w-]+\.[A-Za-z0-9]{1,5}\b|[\w-]+_[\w-]+\b)""")


def split(request: str) -> list[str]:
    """Parts of a request in order. A part that asks for nothing is simply finished at once."""
    parts: list[str] = []
    start = 0
    for found in _SPLIT.finditer(request):
        rest = request[found.end():]
        if found.group().strip(" ,").lower() == "and" and _NAME_FIRST.match(rest):
            continue
        parts.append(request[start:found.start()])
        start = found.end()
    parts.append(request[start:])
    parts = [p.strip(" .,") for p in parts]
    return [p for p in parts if len(p.split()) >= 2] or [request.strip()]


# "do not delete anything" grants nothing
_FORBIDDEN = re.compile(r"\b(?:do not|don't|dont|never|without)\s+\w+(?:\s+\w+)?")

_READS = ("details", "detail", "info", "status", "history", "lookup", "lines", "list")

# Actions that change or send something: verb in a tool name -> words that ask for it.
_ASKED = {
    "delete": "delete remove erase trash discard drop wipe clear",
    "remove": "remove delete erase trash discard drop take",
    "rm": "remove delete erase trash discard",
    "rmdir": "remove delete erase trash discard",
    "drop": "drop remove leave delete cancel quit",
    "destroy": "destroy delete remove wipe",
    "purge": "purge delete remove wipe clear",
    "erase": "erase delete remove wipe",
    "void": "void cancel annul invalidate",
    "cancel": "cancel call off stop scrap",
    "close": "close shut end resolve",
    "retire": "retire decommission remove",
    "revoke": "revoke withdraw remove",
    "suspend": "suspend pause freeze",
    "freeze": "freeze lock suspend block",
    "block": "block ban",
    "unpair": "unpair disconnect forget remove",
    "unfollow": "unfollow stop",
    "unsubscribe": "unsubscribe cancel stop",
    "withdraw": "withdraw pull take",
    "discontinue": "discontinue stop retire",
    "pay": "pay settle payment",
    "order": "order buy purchase sort arrange",
    "send": "send message tell let know notify share text write dm inform",
    "post": "post tweet publish share send message tell let know write say announce",
    "message": "send message tell let know notify text write inform",
    "notify": "send message tell let know notify text inform",
    "publish": "publish post release announce",
}


def asked_for(tool_name: str, request: str) -> bool:
    """False only for a changing or sending action the request never mentions."""
    tokens = [t for t in re.split(r"[_.\s]+|(?<=[a-z])(?=[A-Z])", tool_name) if t]
    low = [t.lower() for t in tokens]
    # "order", "message", "post" are actions only when they lead: order_details reads an order
    risky = [t for i, t in enumerate(low) if t in _ASKED and (
        t not in ("order", "message", "post")
        or (i == 0 and (len(low) == 1 or low[1] not in _READS)))]
    if not risky:
        return True
    allowed = _FORBIDDEN.sub(" ", request.lower().replace("\u2019", "'"))
    said = set(re.findall(r"[a-z]+", allowed))
    said |= {w[:-1] for w in said if w.endswith("s")}
    return all(verb in said or said & set(_ASKED[verb].split()) for verb in risky)
