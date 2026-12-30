"""What waits for an answer belongs to one person's conversation; the records belong to the workspace.

An organisation's members share one controller, and so do one person's chats. The entry of a turn says
once whose it is (`enter`); the controller then holds only what that conversation left (`converse`), so a
"yes" answers a question put to the same person in the same chat, or none. The caller holds the
workspace lock for the whole turn. Proven in proofs/RebarTalk.lean.
"""
from __future__ import annotations

from typing import Any

MOST = 512          # conversations put away; the one unused longest goes first


def enter(ctl: Any, user: str, chat: str) -> None:
    ctl.converse(str(user), str(chat or ""))
    ctl._talk = (str(user), str(chat or ""))


def name(ctl: Any) -> str:
    """The chat this turn belongs to, as its entry named it. Nothing else names a conversation."""
    return (getattr(ctl, "_talk", None) or ("", ""))[1]


def slot(user: str, chat: str) -> str:
    """The key under which an organ keeps what it asked."""
    return "%s\x1f%s" % (user, chat)


def bounded(table: dict) -> None:
    """Conversations are never closed: the ones that spoke longest ago go first."""
    while len(table) > MOST:
        del table[next(iter(table))]


def swap(held: dict, names: tuple, away: Any, was: tuple | None, now: tuple) -> None:
    """Put away what `was` left among `names` in `held`, and bring back what `now` had left."""
    if was is None or was == now:       # what was there before any conversation is the first one's
        return
    away[was] = {n: held.pop(n) for n in names if n in held}
    away.move_to_end(was)
    held.update(away.pop(now, {}))
    while len(away) > MOST:
        away.popitem(last=False)
