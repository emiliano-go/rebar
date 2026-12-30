"""One central AnswerComposer for every generated prose answer.

The composer receives an organ-neutral ``AnswerPacket`` and returns a
``ComposedAnswer``.  It owns the only prose-generation path: the legacy web
T5 generator (until the looped composer replaces it), the deterministic verbose
card, and the fallback rule.  Serving never imports torch; the generator
backend talks to its CPU runtime through its own module.

Env:
  REBAR_ANSWER_HEAD      1 enables the central path for migrated organs
  REBAR_ANSWER_BACKEND   auto (default) | card | legacy | looped
  REBAR_WEB_ANSWER_GENERATOR  legacy web generator switch (unchanged)
"""
from __future__ import annotations

from core_py import attest
from core_py.loud import fell_back as _fell_back

import os
import re
from typing import Any, Dict, Optional

from core_py.voice_lines import say
from organ.web_answer_packet import confidence_word
from organ.answer_packet import (
    AnswerPacket,
    ComposedAnswer,
    from_web_result,
    loops_for_length,
    serialize_prompt,
)


def enabled() -> bool:
    raw = os.environ.get("REBAR_ANSWER_HEAD", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def backend_name() -> str:
    raw = os.environ.get("REBAR_ANSWER_BACKEND", "auto").strip().lower()
    return raw if raw in ("auto", "card", "legacy", "looped") else "auto"


def _generator_enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_ANSWER_GENERATOR", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


# ---------------------------------------------------------------- citations

_CITE_RE = re.compile(r"\[S(\d+)\]")
_SUPERSCRIPT_DIGITS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_CITATION_MODES = ("html", "plain", "internal")


def citation_mode() -> str:
    """Final citation rendering: HTML links, Unicode superscripts, or internal."""
    raw = os.environ.get("REBAR_ANSWER_CITATION_MODE", "html")
    val = raw.strip().lower()
    return val if val in _CITATION_MODES else "html"


def citation_number(citation: Any) -> int:
    if isinstance(citation, int):
        return max(1, citation)
    text = str(citation or "").strip().lstrip("[").rstrip("]")
    if text[:1].upper() == "S":
        text = text[1:]
    try:
        return max(1, int(text))
    except ValueError:
        return 1


def superscript_number(number: Any) -> str:
    return str(int(number)).translate(_SUPERSCRIPT_DIGITS)


def citation_marker(citation: Any, mode: Optional[str] = None) -> str:
    """Render one citation in the selected final-output mode."""
    mode = (mode or citation_mode()).lower()
    n = citation_number(citation)
    if mode == "internal":
        return "[S%d]" % n
    if mode == "plain":
        return superscript_number(n)
    return say(None, "cite.html", number=attest.read("table", str(n)))


def format_citations(text: str, mode: Optional[str] = None) -> str:
    """Convert the model's internal ``[S#]`` markers to final citation markup."""
    mode = (mode or citation_mode()).lower()
    return _CITE_RE.sub(
        lambda match: citation_marker(int(match.group(1)), mode),
        str(text or ""),
    )


# ------------------------------------------------------------------ renderers

def render_card(packet: AnswerPacket, mode: Optional[str] = None) -> str:
    """Deterministic verbose card; byte-compatible with the web card."""
    mode = (mode or citation_mode()).lower()
    answer = packet.answer
    if not answer:
        return ""
    if mode == "internal":
        style = (packet.style or "explain").lower()
        top_citation = packet.facts[0]["citation"] if packet.facts else "S1"
        lines = ["The answer is **%s** [%s]." % (answer, top_citation)]
        if packet.grounded:
            lines.append("The quoted evidence below directly supports it.")
        elif packet.facts:
            lines.append("The answer is normalized from the cited evidence; "
                         "its exact wording may differ.")
        if style != "brief":
            for fact in packet.facts[:2]:
                text = fact["text"]
                if len(text) > 260:
                    text = text[:257].rstrip() + "..."
                lines.append("")
                lines.append("- \"%s\" [%s]" % (text, fact["citation"]))
        lines.append("")
        lines.append("Sources:")
        for src in packet.sources[:5]:
            label = "S%d" % src["index"]
            title = src["title"] or "source"
            if src["url"]:
                lines.append("- [%s] %s — %s" % (label, title, src["url"]))
            else:
                lines.append("- [%s] %s" % (label, title))
        lines.append("")
        lines.append("Confidence: %s" % packet.confidence)
        for caveat in packet.caveats[:2]:
            lines.append("Caveat: %s" % caveat)
        lines.append("Next step: %s" % packet.next_action)
        return "\n".join(lines).strip()

    style = (packet.style or "explain").lower()
    top_citation = packet.facts[0]["citation"] if packet.facts else "S1"
    lines = [say(None, "card.answer", _extra=(packet.question,),
                 answer=answer, cite=citation_marker(top_citation, mode))]
    if packet.grounded:
        lines.append(say(None, "card.grounded", _extra=(packet.question,)))
    elif packet.facts:
        lines.append(say(None, "card.normalized"))
    if style != "brief":
        for fact in packet.facts[:2]:
            text = fact["text"]
            if len(text) > 260:
                text = text[:257].rstrip() + "..."
            lines.append("")
            lines.append("- %s%s" % (
                text, citation_marker(fact["citation"], mode)))
    lines.append("")
    block = render_sources(packet, mode=mode)
    if block:
        lines.append(block)
    return "\n".join(lines).strip()


def render_sources(packet: AnswerPacket, mode: Optional[str] = None) -> str:
    """Sources + confidence/caveat/next-step block (no answer/facts)."""
    if not packet.answer and not packet.evidence and not packet.section_topic:
        return ""
    mode = (mode or citation_mode()).lower()
    lines = ["Sources:" if mode == "internal"
             else say(None, "card.sources")]
    limit = 5 if mode == "internal" else 8
    for src in packet.sources[:limit]:
        n = citation_number(src.get("index", src.get("citation", "S1")))
        title = src["title"] or "source"
        if mode == "internal":
            label = "S%d" % n
            if src["url"]:
                lines.append("- [%s] %s — %s" % (label, title, src["url"]))
            else:
                lines.append("- [%s] %s" % (label, title))
            continue
        if mode == "plain":
            marker = superscript_number(n)
        else:
            marker = say(None, "cite.target", number=attest.read("table", str(n)))
        if src["url"]:
            lines.append("%s %s — %s" % (marker, title, src["url"]))
        else:
            lines.append("%s %s" % (marker, title))
    lines.append("")
    if mode == "internal":
        lines.append("Confidence: %s" % packet.confidence)
        for caveat in packet.caveats[:2]:
            lines.append("Caveat: %s" % caveat)
        if packet.next_action:
            lines.append("Next step: %s" % packet.next_action)
    else:
        lines.append(say(None, "card.confidence", _extra=(packet.question,),
                         confidence=confidence_word(packet.confidence)))
        for caveat in packet.caveats[:2]:
            lines.append(say(None, "card.caveat", _extra=(caveat,),
                             caveat=caveat))
        if packet.next_action:
            lines.append(packet.next_action)
    return "\n".join(lines).strip()


def render_section_card(packet: AnswerPacket, mode: Optional[str] = None) -> str:
    """Deterministic fallback for one long-document section packet."""
    mode = (mode or citation_mode()).lower()
    if not packet.answer and not packet.evidence:
        return ""
    lines = []
    if packet.section_topic:
        lines.append("**%s**" % packet.section_topic)
    rows = packet.facts or packet.evidence
    for fact in rows[:3]:
        text = str(fact.get("text") or "")
        if len(text) > 260:
            text = text[:257].rstrip() + "..."
        if text:
            lines.append("%s%s" % (
                text, citation_marker(fact.get("citation") or "S1", mode)))
    lines.append("")
    block = render_sources(packet, mode=mode)
    if block:
        lines.append(block)
    return "\n".join(lines).strip()


def render_explain_card(packet: AnswerPacket, mode: Optional[str] = None) -> str:
    """Deterministic fallback for an explain-card packet."""
    mode = (mode or citation_mode()).lower()
    if not packet.answer and not packet.evidence:
        return ""
    lines = []
    if packet.question:
        lines.append("## %s" % packet.question)
        lines.append("")
    if packet.answer:
        lines.append(packet.answer)
        lines.append("")
    current = None
    for fact in packet.evidence[:8]:
        section = str(fact.get("section") or "")
        if section and section != current:
            lines.append("**%s**" % section)
            lines.append("")
            current = section
        text = str(fact.get("text") or "")
        if not text:
            continue
        marker = citation_marker(fact.get("citation") or "S1", mode)
        if fact.get("block"):
            lang = str(fact.get("lang") or "")
            lines.extend(["```%s" % lang, text, "```%s" % marker])
        else:
            lines.append("- %s%s" % (text, marker))
    block = render_sources(packet, mode=mode)
    if block:
        lines.append("")
        lines.append(block)
    return "\n".join(lines).strip()


def render_summary_card(packet: AnswerPacket, mode: Optional[str] = None) -> str:
    """Deterministic summary renderer; output stays extractive and cited."""
    facts = packet.facts or packet.evidence
    if not facts:
        if packet.caveats:
            return "I could not summarize that: %s." % "; ".join(packet.caveats)
        return "I could not find anything to summarize in that."
    mode_name = packet.state or "bullets"
    out = []
    if mode_name == "key_facts":
        out.append("**Key facts**")
        for item in facts:
            out.append("- %s %s" % (_summary_line(item.get("text")),
                                    item.get("provenance", "")))
        return "\n".join(out)
    if mode_name == "diff_summary":
        out.append("**Diff summary**")
        for item in facts:
            if item.get("kind") in ("file", "tests"):
                text = str(item.get("text") or "")
            else:
                text = _summary_line(item.get("text"))
            out.append("- %s %s" % (text, item.get("provenance", "")))
        return "\n".join(out)
    if mode_name == "tldr":
        head = ""
        for item in facts:
            if item.get("section"):
                head = _summary_line(item.get("section"))[:80]
                break
        if head:
            out.append("**%s**" % head)
        out.append("**TL;DR**")
        for item in facts:
            out.append("- %s %s" % (_summary_line(item.get("text")),
                                    item.get("provenance", "")))
        return "\n".join(out)
    section = None
    for item in facts:
        current = str(item.get("section") or "")
        if current and current != section:
            section = current
            out.append("**%s**" % _summary_line(section))
        out.append("- %s %s" % (_summary_line(item.get("text")),
                                item.get("provenance", "")))
    return "\n".join(out)


def _summary_line(text: Any) -> str:
    return " ".join(str(text or "").split())


def generator_evidence(packet: AnswerPacket):
    """Evidence rows in the legacy generator's source format.

    ``web_answer_generator.build_source`` formats citations as ``[S%s]``, so it
    expects a bare number (``1``), while packets carry ``S1``.  Strip the
    prefix here to keep the prompt identical to the generator's training data.
    """
    rows = []
    for i, ev in enumerate(packet.evidence, 1):
        cite = str(ev.get("citation") or "")
        if cite[:1].upper() == "S" and cite[1:].isdigit():
            cite = cite[1:]
        if not cite:
            cite = str(i)
        rows.append({
            "citation": cite,
            "title": ev.get("title") or "",
            "text": ev.get("text") or "",
        })
    return rows


# ------------------------------------------------------------------- composer

class AnswerComposer:
    """Turn an AnswerPacket into final prose, with a grounded fallback."""

    def compose(self, packet: AnswerPacket, backend: Optional[str] = None) -> ComposedAnswer:
        choice = (backend or backend_name()).lower()
        if choice not in ("auto", "card", "legacy", "looped"):
            choice = "auto"
        is_section = packet.format == "section"
        is_explain = packet.organ == "explain"
        if is_section:
            fallback_prose = render_section_card(packet)
        elif packet.format == "summary":
            fallback_prose = render_summary_card(packet)
        elif is_explain:
            fallback_prose = render_explain_card(packet)
        else:
            fallback_prose = render_card(packet)
        if not packet.answer and not packet.evidence:
            return ComposedAnswer(prose="", style=packet.style,
                                  length=packet.length, source="deterministic",
                                  fallback_reason="empty packet")
        if packet.format == "brief" or (packet.organ == "web" and not packet.evidence):
            # Deterministic brief/templated shapes stay outside the writer; the
            # migrated organ keeps its brief renderer.
            return ComposedAnswer(prose="", style=packet.style,
                                  length=packet.length, source="deterministic",
                                  fallback_reason="brief-format")

        if choice in ("auto", "legacy") and not is_section \
                and packet.organ == "web" \
                and _generator_enabled() and packet.evidence:
            try:
                from organ import web_answer_generator as _gen
                from organ import answer_verify as _verify
                text = _gen.generate(packet.question, packet.answer,
                                     generator_evidence(packet))
                text = str(text or "").strip()
                ok, reason = _verify.generated_ok(text, packet)
                if ok:
                    mode = citation_mode()
                    rendered = format_citations(text, mode)
                    block = render_sources(packet, mode=mode)
                    prose = (rendered + ("\n\n" + block if block else "")).strip()
                    return ComposedAnswer(
                        prose=prose, style=packet.style, length=packet.length,
                        source="generator",
                        citations=_verify.citations(text))
                reason = "gate: " + reason
            except Exception as exc:  # generator unavailable -> card fallback
                _fell_back()
                reason = "generator error: %s: %s" % (type(exc).__name__, exc)
            return ComposedAnswer(
                prose=render_card(packet), style=packet.style,
                length=packet.length, source="card_fallback",
                citations=[], fallback_reason=reason)

        if ((choice == "looped" and packet.organ == "web" and packet.evidence)
                or (choice in ("auto", "looped") and is_section
                    and packet.evidence)):
            reason = ""
            try:
                from organ import web_cpu_runtime as _rt
                from organ import answer_verify as _verify
                prompt = serialize_prompt(packet)
                raw_loops = os.environ.get("REBAR_ANSWER_LOOPS", "").strip()
                loops = (max(1, min(4, int(raw_loops))) if raw_loops.isdigit()
                         else loops_for_length(packet.length))
                text = _rt.generate_looped(prompt, loops)
                text = str(text or "").strip()
                if not text:
                    reason = "looped backend unavailable: empty output"
                else:
                    if is_section:
                        ok, reason = _verify.section_ok(text, packet)
                    else:
                        ok, reason = _verify.generated_ok(text, packet)
                    if ok:
                        mode = citation_mode()
                        rendered = format_citations(text, mode)
                        block = render_sources(packet, mode=mode)
                        prose = (rendered + ("\n\n" + block if block else "")).strip()
                        return ComposedAnswer(
                            prose=prose, style=packet.style,
                            length=packet.length, source="looped",
                            citations=_verify.citations(text))
                    reason = "gate: " + reason
            except Exception as exc:
                _fell_back()
                reason = "looped backend unavailable: %s: %s" % (
                    type(exc).__name__, exc)
            return ComposedAnswer(
                prose=fallback_prose, style=packet.style,
                length=packet.length, source="card_fallback",
                citations=[], fallback_reason=reason)

        if choice == "looped":
            return ComposedAnswer(
                prose=fallback_prose, style=packet.style,
                length=packet.length, source="card_fallback",
                citations=[], fallback_reason="looped backend unavailable")
        return ComposedAnswer(prose=fallback_prose, style=packet.style,
                              length=packet.length, source="card_fallback",
                              citations=[])


_COMPOSER = AnswerComposer()


def compose(packet: AnswerPacket, backend: Optional[str] = None) -> ComposedAnswer:
    return _COMPOSER.compose(packet, backend=backend)


def compose_web_result(result: Dict[str, Any], style: str = "",
                       backend: Optional[str] = None) -> ComposedAnswer:
    """Web adapter: build the canonical packet and compose."""
    packet = from_web_result(result, style=style)
    return compose(packet, backend=backend)


def compose_result(organ: str, result: Dict[str, Any], style: str = "explain",
                   backend: Optional[str] = None) -> ComposedAnswer:
    """Generic organ adapter: archive/memory/tool/vision/explain result dict."""
    from organ.answer_packet import from_generic_result
    packet = from_generic_result(organ, result, style=style)
    return compose(packet, backend=backend)


def compose_summary(summary: Any, backend: Optional[str] = None) -> ComposedAnswer:
    """Summarizer adapter: central composer owns summary prose."""
    facts = []
    for item in getattr(summary, "items", []) or []:
        facts.append({
            "text": str(getattr(item, "text", "") or ""),
            "citation": "",
            "provenance": str(getattr(item, "provenance", "") or ""),
            "section": str(getattr(item, "section", "") or ""),
            "kind": str(getattr(item, "kind", "") or ""),
        })
    packet = AnswerPacket(
        organ="summarize",
        answer="",
        kind="summary",
        confidence="high",
        grounded=True,
        facts=facts,
        evidence=facts,
        caveats=[str(n) for n in (getattr(summary, "notes", []) or []) if str(n)],
        style="explain",
        length="short",
        format="summary",
        state=str(getattr(summary, "mode", "") or ""),
    )
    out = compose(packet, backend=backend)
    if not out.prose:
        out = ComposedAnswer(prose=render_summary_card(packet), style="explain",
                             length="short", source="deterministic")
    return out


def compose_explain_card(card: Any, style: str = "explain",
                         backend: Optional[str] = None) -> ComposedAnswer:
    """Explain-card adapter: central composer owns the final prose."""
    from organ.answer_packet import from_explain_card
    if getattr(card, "abstained", False):
        return ComposedAnswer(prose="", style=style, length="medium",
                              source="deterministic",
                              fallback_reason="abstained")
    packet = from_explain_card(card, style=style)
    out = compose(packet, backend=backend)
    if not out.prose:
        out = ComposedAnswer(prose=render_explain_card(packet), style=style,
                             length="medium", source="deterministic")
    return out


__all__ = [
    "AnswerComposer",
    "backend_name",
    "citation_marker",
    "citation_mode",
    "citation_number",
    "compose",
    "compose_explain_card",
    "compose_result",
    "compose_summary",
    "compose_web_result",
    "enabled",
    "format_citations",
    "generator_evidence",
    "render_card",
    "render_explain_card",
    "render_section_card",
    "render_summary_card",
    "render_sources",
    "superscript_number",
]
