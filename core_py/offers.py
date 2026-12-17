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


def commands():
    """Every offered command, in artifact order."""
    global _CACHE
    if _CACHE is None:
        with open(_PATH, encoding="utf-8") as fh:
            _CACHE = json.load(fh).get("commands") or []
    return _CACHE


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
