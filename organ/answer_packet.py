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
    section_topic: str = ""
    state: str = ""
    word_limit: int = 0
    # Optional web handoff cargo (composer may use or ignore; additive).
    chunks: List[Dict[str, Any]] = field(default_factory=list)
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    format_hint: str = ""
    answer_raw: str = ""
    abstain_recommended: bool = False
    confidence_signals: Dict[str, Any] = field(default_factory=dict)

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
        chunks=[dict(x) for x in (result.get("chunks") or [])
                if isinstance(x, dict)],
        candidates=[dict(x) for x in (result.get("candidates") or [])
                    if isinstance(x, dict)],
        format_hint=str(result.get("format_hint") or ""),
        answer_raw=str(result.get("answer_raw") or ""),
        abstain_recommended=bool(result.get("abstain_recommended")),
        confidence_signals=dict(result.get("confidence_signals") or {}),
    )


def from_result(organ: str, result: Dict[str, Any], style: str = "explain") -> AnswerPacket:
    """Generic adapter: expects the web-like result shape for now."""
    packet = from_web_result(result, style=style)
    packet.organ = str(organ or "")
    return packet


# ------------------------------------------------- organ adapters (M1)

def _evidence_rows(items: Sequence[Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i, ev in enumerate(items or [], 1):
        if isinstance(ev, dict):
            text = str(ev.get("text") or ev.get("quote") or ev.get("sentence")
                       or ev.get("row") or "")
            if not text.strip():
                continue
            rows.append({
                "text": " ".join(text.split()),
                "citation": str(ev.get("citation") or "S%d" % i),
                "url": str(ev.get("url") or ""),
                "title": str(ev.get("title") or ""),
                "section": str(ev.get("section") or ""),
                "block": bool(ev.get("block")),
                "lang": str(ev.get("lang") or ""),
            })
        else:
            text = " ".join(str(ev or "").split())
            if text:
                rows.append({"text": text, "citation": "S%d" % i,
                             "url": "", "title": ""})
    return rows


def _source_rows(items: Sequence[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i, src in enumerate(items or [], 1):
        if isinstance(src, dict):
            out.append({
                "index": int(src.get("index") or i),
                "title": str(src.get("title") or src.get("label") or ""),
                "url": str(src.get("url") or ""),
            })
        else:
            out.append({"index": i, "title": str(src or ""), "url": ""})
    return out


def section_packet(base: AnswerPacket, topic: str, evidence: Sequence[Any],
                   sources: Sequence[Any] = (), state: str = "",
                   word_limit: int = 0) -> AnswerPacket:
    """Build one long-document section packet from a base organ packet.

    The section writer gets its own evidence subset and no short answer; the
    verifier uses ``section_ok`` (citation + copy gate) instead of short-answer
    projection.  ``state`` is the plain-text running outline/claims summary.
    """
    rows = _evidence_rows(evidence)
    srcs = _source_rows(sources if sources else base.sources)
    return AnswerPacket(
        organ=base.organ or "document",
        question=base.question,
        answer="",
        kind="section",
        confidence=base.confidence,
        grounded=base.grounded,
        facts=list(rows[:2]),
        evidence=list(rows),
        sources=srcs,
        caveats=list(base.caveats),
        next_action=base.next_action,
        style=base.style,
        length=base.length,
        format="section",
        abstain_reason=base.abstain_reason,
        forbidden_claims=list(base.forbidden_claims),
        citation_scheme=base.citation_scheme,
        section_topic=str(topic or ""),
        state=str(state or ""),
        word_limit=int(word_limit or 0),
    )


def from_generic_result(organ: str, result: Dict[str, Any],
                        style: str = "explain") -> AnswerPacket:
    """Adapt a dict result from tools/archive/memory/vision/explain.

    The answer key may be ``answer``, ``value``, ``text`` or ``summary``;
    evidence spans may be dict rows or strings.  The short answer is never
    rewritten; callers only get a grounded card when prose is needed.
    """
    data = result if isinstance(result, dict) else {}
    answer = str(data.get("answer") or data.get("value") or data.get("text")
                 or data.get("summary") or "").strip()
    evidence = _evidence_rows(data.get("evidence") or data.get("rows")
                              or data.get("spans") or [])
    sources = _source_rows(data.get("sources") or [])
    answer_low = answer.lower()
    supporting = [ev for ev in evidence if answer_low and answer_low in ev["text"].lower()]
    facts = (supporting or evidence)[:3]
    grounded = bool(answer) and (not evidence or bool(supporting))
    caveats = [str(c) for c in (data.get("caveats") or []) if str(c)]
    if answer and not evidence:
        caveats.append("No supporting evidence was returned.")
    next_action = str(data.get("next_action") or "").strip()
    if not next_action and answer:
        next_action = "Open the cited source to verify the quoted evidence before relying on it."
    return AnswerPacket(
        organ=str(organ or ""),
        question=str(data.get("question") or data.get("query")
                     or data.get("final_question") or ""),
        answer=answer,
        kind=str(data.get("kind") or ""),
        confidence=str(data.get("confidence") or "medium"),
        grounded=grounded,
        facts=facts,
        evidence=evidence,
        sources=sources,
        caveats=caveats,
        next_action=next_action,
        style=style,
    )


def from_explain_card(card: Any, style: str = "explain") -> AnswerPacket:
    """Adapt an explain_card.Card (already copy-gated) to a packet."""
    rows: List[Dict[str, Any]] = []
    row_sources: List[Any] = []
    seen_src = set()
    for section in getattr(card, "sections", []) or []:
        title = str(getattr(section, "title", "") or "")
        for row in getattr(section, "rows", []) or []:
            text = " ".join(str(getattr(row, "text", "") or "").split())
            if text:
                rsrc = getattr(row, "source", None)
                rows.append({"text": text, "citation": "S%d" % (len(rows) + 1),
                             "url": str(getattr(rsrc, "url", "") or ""),
                             "title": (str(getattr(rsrc, "label", "") or "")
                                       or title),
                             "section": title,
                             "block": bool(getattr(row, "block", False)),
                             "lang": str(getattr(row, "lang", "") or "")})
                if rsrc is not None:
                    key = (getattr(rsrc, "kind", ""), getattr(rsrc, "label", ""),
                           getattr(rsrc, "url", ""), getattr(rsrc, "path", ""))
                    if key not in seen_src:
                        seen_src.add(key)
                        row_sources.append(rsrc)
    evidence = _evidence_rows(rows)
    sources: List[Dict[str, Any]] = []
    for i, src in enumerate(getattr(card, "sources", []) or row_sources, 1):
        sources.append({"index": i,
                        "title": str(getattr(src, "label", "") or ""),
                        "url": str(getattr(src, "url", "") or "")})
    return AnswerPacket(
        organ="explain",
        question=str(getattr(card, "title", "") or ""),
        answer="",
        kind="explain",
        confidence="high" if evidence else "low",
        grounded=bool(evidence),
        facts=evidence[:3],
        evidence=evidence,
        sources=sources,
        caveats=[],
        next_action="",
        style=style,
        format="explain",
    )


def from_archive_result(result: Dict[str, Any], style: str = "explain") -> AnswerPacket:
    return from_generic_result("archive", result, style=style)


def from_memory_result(result: Dict[str, Any], style: str = "explain") -> AnswerPacket:
    return from_generic_result("memory", result, style=style)


def from_tool_result(result: Dict[str, Any], style: str = "explain") -> AnswerPacket:
    return from_generic_result("tool", result, style=style)


def from_vision_result(result: Dict[str, Any], style: str = "explain") -> AnswerPacket:
    return from_generic_result("vision", result, style=style)


def from_explain_result(result: Any, style: str = "explain") -> AnswerPacket:
    if hasattr(result, "sections") and hasattr(result, "render"):
        return from_explain_card(result, style=style)
    return from_generic_result("explain", result, style=style)


# Serving loop budget by requested length.  k=1 is the default for every
# length: on the 10k val set it had the best gate pass-rate (96.7% vs
# 91.7-93.3% for k>1) and the lowest latency, and the length presets were not
# trained with distinct targets.  Opt into deeper loops explicitly with
# REBAR_ANSWER_LOOPS=1..4.
LENGTH_LOOPS = {"short": 1, "medium": 1, "long": 1, "longest": 1}


def loops_for_length(length: str) -> int:
    return LENGTH_LOOPS.get(str(length or "medium").strip().lower(), 2)


def serialize_prompt(packet: AnswerPacket, max_evidence: int = 5) -> str:
    """Versioned serialization of a packet for a learned composer."""
    parts = ["ANSWER: %s" % packet.answer]
    ev = " ".join("[%s] %s" % (row.get("citation") or "S%d" % i,
                               str(row.get("text") or "")[:300])
                  for i, row in enumerate(packet.evidence[:max(1, int(max_evidence))], 1))
    parts.append("EVIDENCE: %s" % ev)
    parts.append("KIND: %s" % (packet.kind or "answer"))
    parts.append("STYLE: %s" % (packet.style or "explain"))
    parts.append("LENGTH: %s" % (packet.length or "medium"))
    if packet.section_topic:
        parts.append("SECTION: %s" % packet.section_topic)
    if packet.state:
        parts.append("STATE: %s" % str(packet.state)[:600])
    if packet.word_limit:
        parts.append("WORDS: %d" % int(packet.word_limit))
    if packet.next_action:
        parts.append("NEXT: %s" % packet.next_action)
    return " | ".join(parts)


__all__ = [
    "AnswerPacket",
    "ComposedAnswer",
    "from_archive_result",
    "from_explain_card",
    "from_explain_result",
    "from_generic_result",
    "from_memory_result",
    "from_result",
    "from_tool_result",
    "from_vision_result",
    "from_web_result",
    "loops_for_length",
    "section_packet",
    "serialize_prompt",
]
