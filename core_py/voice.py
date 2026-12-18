"""The house voice: one fact, several honest ways to say it.

Phrasing is drawn from a small palette per answer shape, seeded by the
turn's own words - so the same request always reads the same - and rotated
against the last few choices, so two turns in a row do not open alike.

This module chooses a sentence frame and nothing else. It never holds a
number, a name, a label or a citation: the caller fills those into the
chosen template, which is why variety here cannot change an answer's
facts.
"""
import contextvars
import hashlib
import threading

_LOCK = threading.Lock()
# The person this turn belongs to. One MCP server process answers many
# users, so rotation state that ignored the user would let one person's
# recent phrasings suppress another's - the "last few turns" are only a
# conversation when they are the same conversation.
_USER = contextvars.ContextVar("rebar_voice_user", default="")
# lane -> [(context key, choice), ...] for the last choice made there, so a
# repeated identical request is answered identically instead of rotating.
_LAST = {}
# one shared recent list: a confirmation and a refusal in consecutive turns
# should not both open with "Done"
_RECENT = {}
_KEEP = 4


def set_user(user):
    """Bind the voice rotation to the person this turn is for."""
    _USER.set(str(user or ""))


def _user():
    return _USER.get()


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
    user = _user()
    with _LOCK:
        last = _LAST.get((user, lane))
        if last is not None and last[0] == key:
            return last[1]
        recent = _RECENT.setdefault(user, [])
        start = _seeded(options, key)
        ordered = options[start:] + options[:start]
        picked = next((o for o in ordered if o not in recent), None)
        if picked is None:
            # every entry was used recently: wrap, but never repeat the
            # sentence the previous turn opened with
            picked = next((o for o in ordered
                           if not recent or o != recent[0]), ordered[0])
        _LAST[(user, lane)] = (key, picked)
        recent.insert(0, picked)
        del recent[_KEEP:]
        return picked


def reset():
    """Forget the recent choices (a fresh conversation, or a test)."""
    with _LOCK:
        _LAST.clear()
        _RECENT.clear()
    _USER.set("")
