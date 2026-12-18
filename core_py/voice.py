"""The house voice: one fact, several honest ways to say it.

Phrasing is drawn from a small palette per answer shape, seeded by the
turn's own words - so the same request always reads the same - and rotated
against the last few choices, so two turns in a row do not open alike.

This module chooses a sentence frame and nothing else. It never holds a
number, a name, a label or a citation: the caller fills those into the
chosen template, which is why variety here cannot change an answer's
facts.
"""
import hashlib
import threading

_LOCK = threading.Lock()
# lane -> [(context key, choice), ...] for the last choice made there, so a
# repeated identical request is answered identically instead of rotating.
_LAST = {}
# one shared recent list: a confirmation and a refusal in consecutive turns
# should not both open with "Done"
_RECENT = []
_KEEP = 4


def _key(context):
    return "\x1f".join(str(c) for c in context)


def _seeded(options, key):
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % len(options)


def choose(lane, options, *context):
    """One phrasing for this lane and context, in the house voice.

    Deterministic for a repeated context, varied across different ones:
    the palette entry is seeded by the context, then the first entry not
    used in the last few turns is taken, wrapping to the seeded one when
    every entry was used recently. Empty options are dropped so a caller
    can leave a slot out with ``None``.
    """
    options = tuple(o for o in options if o)
    if not options:
        return ""
    if len(options) == 1:
        return options[0]
    key = _key(context)
    with _LOCK:
        last = _LAST.get(lane)
        if last is not None and last[0] == key:
            return last[1]
        start = _seeded(options, key)
        ordered = options[start:] + options[:start]
        picked = next((o for o in ordered if o not in _RECENT), None)
        if picked is None:
            # every entry was used recently: wrap, but never repeat the
            # sentence the previous turn opened with
            picked = next((o for o in ordered
                           if not _RECENT or o != _RECENT[0]), ordered[0])
        _LAST[lane] = (key, picked)
        _RECENT.insert(0, picked)
        del _RECENT[_KEEP:]
        return picked


def reset():
    """Forget the recent choices (a fresh conversation, or a test)."""
    with _LOCK:
        _LAST.clear()
        del _RECENT[:]
