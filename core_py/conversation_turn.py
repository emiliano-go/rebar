"""Deterministic conversation: clock, help/status cards, and bare smalltalk."""
from __future__ import annotations

import re

from core_py import attest
from core_py.shared import HELP_RE, STATUS_RE
from core_py import small_talk
from core_py.voice_lines import month_name, say, weekday_name

_CLOCK_RE = re.compile(
    r"^\s*(?:what\s+time\s+is\s+it|what(?:'s| is)\s+the\s+(?:current\s+)?"
    r"(?:time|date|day)|what\s+day\s+is\s+(?:it|today))\s*[?!.]*\s*$",
    re.I)


class ConversationTurnMixin:
    def _clock_turn(self, text, low):
        if not _CLOCK_RE.match(low):
            return None
        import datetime as _dt
        now = _dt.datetime.now().astimezone()
        return {
            "status": "done",
            "tool": "clock",
            "action": "now",
            "value": say(None, "clock.now", **{k: attest.read("clock", v) for k, v in {
                "time": now.strftime("%H:%M"), "weekday": weekday_name(now.weekday()),
                "month": month_name(now.month), "day": now.strftime("%d"), "year": str(now.year),
                "zone": now.strftime("%Z")}.items()}),
        }

    def _help_status_turn(self, text, low):
        if HELP_RE.search(low):
            return self._help_card()
        if STATUS_RE.search(low):
            return self._status_card()
        return None

    def _smalltalk_turn(self, text, low):
        st = small_talk.reply(text)
        if st is None:
            registry_talk = getattr(self, "_smalltalk", None)
            st = registry_talk(low) if registry_talk else None
        if st:
            return {"status": "smalltalk", "reply": st}
        return None

    def _conversation_turn(self, text, low):
        return (self._clock_turn(text, low)
                or self._help_status_turn(text, low)
                or self._smalltalk_turn(text, low))
