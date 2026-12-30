"""Empty-turn guard for role-gated MT planning.

A conservative role gate can make an episode fail by skipping the only action in
a turn.  Retry without role skipping only when there is action evidence, an
available method, and a ranker score above a threshold.  Set
REBAR_EMPTY_TURN_GUARD=0 to disable it for an ablation.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import os


def enabled() -> bool:
    return str(os.environ.get("REBAR_EMPTY_TURN_GUARD", "1")).strip().lower() not in (
        "0", "false", "off", "no")


def threshold() -> float:
    try:
        return float(os.environ.get("REBAR_EMPTY_TURN_GUARD_THRESHOLD", "2.0"))
    except Exception:
        _fell_back()
        return 2.0


def should_retry(method, ranked, *, action_evidence: bool) -> bool:
    if not enabled() or not action_evidence or method is None:
        return False
    score = 0.0
    try:
        if ranked:
            score = float(ranked[0][0])
    except Exception:
        _fell_back()
        score = 0.0
    return score >= threshold()
