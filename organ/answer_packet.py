"""Canonical organ-neutral AnswerPacket for the central answer head.

Every organ that wants prose (web, archive/consumer, tools, explain, vision,
memory) builds one of these from its result and hands it to
``organ.answer_head.AnswerComposer``.  The packet separates the facts the organ
owns (short ``answer`` + ``evidence`` spans + metadata) from the tone the
composer may add (``style`` / ``length``).  It never carries free-form prose.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Sequence

from organ.web_answer_packet import build_answer_packet as _web_packet


@dataclass
class AnswerPacket:
    """Organ-neutral facts for one verbose answer."""

    organ: str = ""
    question: str = ""
    answer: str = ""
    kind: str = ""
    confidence: str = "medium"
    grounded: bool = False
    facts: List[Dict[str, Any]] = field(default_factory=list)
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    sources: List[Dict[str, Any]] = field(default_factory=list)
    caveats: List[str] = field(default_factory=list)
    next_action: str = ""
    style: str = "explain"
    length: str = "medium"
    format: str = "explain"
    abstain_reason: str = ""
    forbidden_claims: List[str] = field(default_factory=list)
    citation_scheme: str = "[S#]"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AnswerPacket":
        fields = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**fields)


@dataclass
class ComposedAnswer:
    """What the composer returns; ``prose`` is the complete final text."""

    prose: str = ""
    style: str = "explain"
    length: str = "medium"
    source: str = "card_fallback"  # composer | generator | card_fallback | deterministic
    citations: List[str] = field(default_factory=list)
    fallback_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _web_style() -> str:
    import os
    return os.environ.get("REBAR_WEB_ANSWER_STYLE", "explain").strip().lower() or "explain"


def from_web_result(result: Dict[str, Any], style: str = "") -> AnswerPacket:
    """Adapt the web runner's result dict to the canonical packet."""
    base = _web_packet(result)
    style = (style or _web_style()).lower()
    fmt = "brief" if (style == "brief" or not base.get("evidence")) else "explain"
    return AnswerPacket(
        organ="web",
        question=str(base.get("question") or ""),
        answer=str(base.get("answer") or ""),
        kind=str(base.get("kind") or ""),
        confidence=str(base.get("confidence") or "medium"),
        grounded=bool(base.get("grounded")),
        facts=list(base.get("facts") or []),
        evidence=list(base.get("evidence") or []),
        sources=list(base.get("sources") or []),
        caveats=list(base.get("caveats") or []),
        next_action=str(base.get("next_action") or ""),
        style=style,
        length="medium",
        format=fmt,
    )


def from_result(organ: str, result: Dict[str, Any], style: str = "explain") -> AnswerPacket:
    """Generic adapter: expects the web-like result shape for now."""
    packet = from_web_result(result, style=style)
    packet.organ = str(organ or "")
    return packet


__all__ = [
    "AnswerPacket",
    "ComposedAnswer",
    "from_web_result",
    "from_result",
]
