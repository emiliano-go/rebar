"""Typed pending-goal records for MT turns.

Each unresolved request becomes one record: method name, missing function or
parameter list, origin turn, and a fired bit.  The agent may fire the record
once when a later turn supplies the missing dependency; records never cross
episode boundaries.  REBAR_MT_PENDING_ORGAN=0 disables bookkeeping.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


def enabled() -> bool:
    return str(os.environ.get("REBAR_MT_PENDING_ORGAN", "1")).strip().lower() not in (
        "0", "false", "off", "no")


@dataclass
class PendingGoal:
    text: str
    reason: str
    method: str = ""
    missing_function: str = ""
    missing_params: list[str] = field(default_factory=list)
    origin_turn: int = 0
    fired: bool = False
    payload: Any = None

    @classmethod
    def from_item(cls, item: Any, origin_turn: int = 0) -> "PendingGoal":
        reason = str(getattr(item, "reason", "") or "")
        method = getattr(getattr(item, "method", None), "name", "") or ""
        missing_function = ""
        missing_params = []
        if reason.startswith("missing_function:"):
            missing_function = reason.split(":", 1)[1]
        elif reason.startswith("missing:"):
            missing_params = [p for p in reason.split(":", 1)[1].split(",") if p]
        return cls(text=str(getattr(item, "text", "") or ""), reason=reason,
                   method=method, missing_function=missing_function,
                   missing_params=missing_params, origin_turn=origin_turn,
                   payload=item)

    def fire(self) -> bool:
        if self.fired:
            return False
        self.fired = True
        return True
