"""Grounded AnswerPacket and deterministic verbose answer card.

This is the P0 style layer: it never invents facts.  Every bullet is an
evidence sentence supplied by the web runner, and the card only adds labels,
confidence, source links and a verification next step.
"""
from __future__ import annotations

import re

from core_py.voice_lines import has, say
from typing import Any, Dict, List, Sequence


def _norm(text: str) -> str:
    return " ".join(str(text or "").split())


def _citation_label(value: Any) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"\d+", text):
        return "S" + text
    if re.fullmatch(r"S\d+", text, re.I):
        return text.upper()
    return "S?"


def _answer_in_text(answer: str, text: str) -> bool:
    answer = _norm(answer).lower().strip(" .,;:!?")
    text = _norm(text).lower()
    if not answer or not text:
        return False
    if answer in text:
        return True
    # Dates are often rendered as "2024-10-25" while the evidence says
    # "October 25, 2024".  Compare the year and day, and accept an ISO date
    # when both appear in the evidence.
    iso = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", answer)
    if iso:
        year, month, day = iso.groups()
        months = (
            "january", "february", "march", "april", "may", "june", "july",
            "august", "september", "october", "november", "december")
        month_name = months[int(month) - 1]
        if year in text and (month_name in text or (" " + month + " ") in text):
            if re.search(r"\b" + str(int(day)) + r"\b", text) or day in text:
                return True
    return False


def confidence_word(level: str) -> str:
    """A confidence level in the reply language."""
    key = "confidence." + str(level).lower()
    return say(None, key) if has(key) else str(level)


def build_answer_packet(result: Dict[str, Any]) -> Dict[str, Any]:
    answer = _norm(str(result.get("answer") or ""))
    evidence_rows: List[Dict[str, Any]] = []
    for ev in result.get("evidence") or []:
        text = _norm(str(ev.get("text") or ""))
        if not text:
            continue
        evidence_rows.append({
            "text": text,
            "citation": _citation_label(ev.get("citation")),
            "url": str(ev.get("url") or ""),
            "title": str(ev.get("title") or ""),
        })
    supporting = [ev for ev in evidence_rows
                  if answer and _answer_in_text(answer, ev["text"])]
    facts = (supporting or evidence_rows)[:3]
    sources = []
    seen = set()
    for src in result.get("sources") or []:
        idx = int(src.get("index") or 0)
        if idx in seen:
            continue
        seen.add(idx)
        sources.append({
            "index": idx,
            "title": str(src.get("title") or ""),
            "url": str(src.get("url") or ""),
        })
    if not sources:
        for ev in evidence_rows:
            m = re.search(r"S(\d+)", ev["citation"])
            idx = int(m.group(1)) if m else len(sources) + 1
            if idx in seen:
                continue
            seen.add(idx)
            sources.append({"index": idx, "title": ev["title"],
                            "url": ev["url"]})
    cited = {int(re.search(r"(\d+)", ev["citation"]).group(1))
             for ev in facts if re.search(r"(\d+)", ev["citation"])}
    sources.sort(key=lambda item: (item["index"] not in cited, item["index"]))
    confidence = str(result.get("confidence") or "medium")
    grounded = bool(answer) and any(
        _answer_in_text(answer, ev["text"]) for ev in evidence_rows)
    caveats: List[str] = []
    if answer and not evidence_rows:
        caveats.append(say(None, "caveat.no_evidence"))
    elif answer and not grounded:
        caveats.append(say(None, "caveat.normalized"))
    if confidence.lower() not in ("high", "medium"):
        caveats.append(say(None, "caveat.confidence",
                           confidence=confidence_word(confidence)))
    if len(sources) == 1:
        caveats.append(say(None, "caveat.one_source"))
    next_action = str(result.get("next_action") or "").strip()
    if not next_action:
        next_action = say(None, "card.next_open")
    return {
        "question": str(result.get("final_question")
                        or result.get("question") or ""),
        "answer": answer,
        "kind": str(result.get("kind") or ""),
        "confidence": confidence,
        "grounded": grounded,
        "facts": facts,
        "evidence": evidence_rows,
        "sources": sources,
        "caveats": caveats,
        "next_action": next_action,
    }


def render_answer_card(result: Dict[str, Any],
                       style: str = "explain") -> str:
    """Render a readable, evidence-grounded card (default EXPLAIN)."""
    packet = build_answer_packet(result)
    answer = packet["answer"]
    if not answer:
        return ""
    style = (style or "explain").lower()
    top_citation = (packet["facts"][0]["citation"]
                    if packet["facts"] else "S1")
    lines = ["The answer is **%s** [%s]." % (answer, top_citation)]
    if packet["grounded"]:
        lines.append("The quoted evidence below directly supports it.")
    elif packet["facts"]:
        lines.append("The answer is normalized from the cited evidence; "
                     "its exact wording may differ.")
    if style != "brief":
        for fact in packet["facts"][:2]:
            text = fact["text"]
            if len(text) > 260:
                text = text[:257].rstrip() + "..."
            lines.append("")
            lines.append("- \"%s\" [%s]" % (text, fact["citation"]))
    lines.append("")
    lines.append("Sources:")
    for src in packet["sources"][:5]:
        label = "S%d" % src["index"]
        title = src["title"] or "source"
        if src["url"]:
            lines.append("- [%s] %s — %s" % (label, title, src["url"]))
        else:
            lines.append("- [%s] %s" % (label, title))
    lines.append("")
    lines.append("Confidence: %s" % packet["confidence"])
    for caveat in packet["caveats"][:2]:
        lines.append("Caveat: %s" % caveat)
    lines.append("Next step: %s" % packet["next_action"])
    return "\n".join(lines).strip()


def render_answer_sources(result: Dict[str, Any]) -> str:
    """Sources + confidence/caveat/next-step block (no answer/facts)."""
    packet = build_answer_packet(result)
    if not packet["answer"]:
        return ""
    lines = ["Sources:"]
    for src in packet["sources"][:5]:
        label = "S%d" % src["index"]
        title = src["title"] or "source"
        if src["url"]:
            lines.append("- [%s] %s — %s" % (label, title, src["url"]))
        else:
            lines.append("- [%s] %s" % (label, title))
    lines.append("Confidence: %s" % packet["confidence"])
    for caveat in packet["caveats"][:2]:
        lines.append("Caveat: %s" % caveat)
    if packet["next_action"]:
        lines.append("Next step: %s" % packet["next_action"])
    return "\n".join(lines).strip()


def render_web_answer(result: Dict[str, Any],
                      style: str = "explain") -> str:
    """P0 entry point: readable card with no ungrounded claims."""
    return render_answer_card(result, style=style)


__all__ = [
    "build_answer_packet",
    "render_answer_card",
    "render_web_answer",
]
