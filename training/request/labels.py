"""The word-list labels the request head was first trained against (training only).

The served head must never label its own training, so these are kept here, apart from
organ/graph/scope.py. They are the old regex readings of "own" and "asked out".
"""
from __future__ import annotations

import re

# "tell me who...", "give us the...": the pronoun only says who is listening
_LISTENER = re.compile(r"\b(?:tell|show|give|let|excuse|remind|find) (?:me|us)\b", re.IGNORECASE)
# "how do I boil eggs", "can we freeze bread": about anyone, unless it also says "my" or "our"
_ANYONE = re.compile(r"^\s*(?:and )?(?:how (?:do|can|would|should|to)|can|could|should|is it)\b", re.IGNORECASE)
_MINE = re.compile(r"\b(?:my|mine|our|ours)\b", re.IGNORECASE)
_FIRST = re.compile(r"\b(?:I|[Mm]e|[Mm]y|[Mm]ine|[Ww]e|us|[Oo]ur|[Oo]urs)\b|\b(?:i|we|We|My|Our)\b")
_ASKED_OUT = re.compile(r"\b(?:search|look (?:it |this |that )?up|google|online|on the web|the internet)\b",
                        re.IGNORECASE)


def own(text: str) -> bool:
    """Is this about the asker, or about their household or business?"""
    said = _LISTENER.sub("", text)
    if _ANYONE.match(said):
        return bool(_MINE.search(said))
    return bool(_FIRST.search(said))


def asked_out(text: str) -> bool:
    """Did the asker themselves ask for an outside search?"""
    return bool(_ASKED_OUT.search(text))
