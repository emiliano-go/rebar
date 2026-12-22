"""The vocabulary behind a refusal's offer buttons.

A button and the words a person types instead must be the same request: the
button's `send` IS the typed equivalent, and both are read from
`offer_vocabulary.json` so a new offer is a data change, not a string hunt
through the renderer and the handler.
"""
import json
import os

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "offer_vocabulary.json")
_CACHE = None


def _data():
    """The whole vocabulary file, read once."""
    global _CACHE
    if _CACHE is None:
        with open(_PATH, encoding="utf-8") as fh:
            _CACHE = json.load(fh)
    return _CACHE


def commands():
    """Every offered command, in artifact order."""
    return _data().get("commands") or []


def typed_command(text):
    """The offered command a typed message means, or None.

    Matching is on the whole message, case and trailing punctuation aside:
    "web" is the offer, "web the meeting" is a new request.
    """
    low = " ".join(str(text or "").lower().strip(" ?!.").split())
    if not low:
        return None
    for entry in commands():
        if low in [str(w).lower() for w in entry.get("typed") or []]:
            return entry.get("send")
    return None


def next_offers(context=(), limit=2):
    """Contextual follow-up chips, in vocabulary order.

    ``context`` is a collection of tags the turn earned (``abstain``,
    ``no_tool``, ``web_results``, ``code``, ``has_sources``, ...).  An entry
    with no ``when`` is always eligible; an entry with tags is eligible when
    at least one of them is present.  Matching is deliberately any-of: a
    refusal that is both ``no_tool`` and ``off_domain`` should still see the
    web offer once.
    """
    wanted = {str(tag).lower() for tag in context or () if tag}
    out = []
    for entry in _data().get("next") or []:
        when = {str(tag).lower() for tag in entry.get("when") or []}
        if when and not (when & wanted):
            continue
        out.append(dict(entry))
        if len(out) >= max(0, int(limit)):
            break
    return out
