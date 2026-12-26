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

import os
from typing import Any, Dict, Optional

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


# ------------------------------------------------------------------ renderers

def render_card(packet: AnswerPacket) -> str:
    """Deterministic verbose card; byte-compatible with the web card."""
    answer = packet.answer
    if not answer:
        return ""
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


def render_sources(packet: AnswerPacket) -> str:
    """Sources + confidence/caveat/next-step block (no answer/facts)."""
    if not packet.answer:
        return ""
    lines = ["Sources:"]
    for src in packet.sources[:5]:
        label = "S%d" % src["index"]
        title = src["title"] or "source"
        if src["url"]:
            lines.append("- [%s] %s — %s" % (label, title, src["url"]))
        else:
            lines.append("- [%s] %s" % (label, title))
    lines.append("Confidence: %s" % packet.confidence)
    for caveat in packet.caveats[:2]:
        lines.append("Caveat: %s" % caveat)
    if packet.next_action:
        lines.append("Next step: %s" % packet.next_action)
    return "\n".join(lines).strip()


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

        if choice in ("auto", "legacy") and packet.organ == "web" \
                and _generator_enabled() and packet.evidence:
            try:
                from organ import web_answer_generator as _gen
                from organ import answer_verify as _verify
                text = _gen.generate(packet.question, packet.answer,
                                     generator_evidence(packet))
                text = str(text or "").strip()
                ok, reason = _verify.generated_ok(text, packet)
                if ok:
                    block = render_sources(packet)
                    prose = (text + ("\n\n" + block if block else "")).strip()
                    return ComposedAnswer(
                        prose=prose, style=packet.style, length=packet.length,
                        source="generator",
                        citations=_verify.citations(text))
                reason = "gate: " + reason
            except Exception as exc:  # generator unavailable -> card fallback
                reason = "generator error: %s: %s" % (type(exc).__name__, exc)
            return ComposedAnswer(
                prose=render_card(packet), style=packet.style,
                length=packet.length, source="card_fallback",
                citations=[], fallback_reason=reason)

        if choice == "looped" and packet.organ == "web" and packet.evidence:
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
                    ok, reason = _verify.generated_ok(text, packet)
                    if ok:
                        block = render_sources(packet)
                        prose = (text + ("\n\n" + block if block else "")).strip()
                        return ComposedAnswer(
                            prose=prose, style=packet.style,
                            length=packet.length, source="looped",
                            citations=_verify.citations(text))
                    reason = "gate: " + reason
            except Exception as exc:
                reason = "looped backend unavailable: %s: %s" % (
                    type(exc).__name__, exc)
            return ComposedAnswer(
                prose=render_card(packet), style=packet.style,
                length=packet.length, source="card_fallback",
                citations=[], fallback_reason=reason)

        if choice == "looped":
            return ComposedAnswer(
                prose=render_card(packet), style=packet.style,
                length=packet.length, source="card_fallback",
                citations=[], fallback_reason="looped backend unavailable")
        return ComposedAnswer(prose=render_card(packet), style=packet.style,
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


__all__ = [
    "AnswerComposer",
    "backend_name",
    "compose",
    "compose_web_result",
    "enabled",
    "generator_evidence",
    "render_card",
    "render_sources",
]
