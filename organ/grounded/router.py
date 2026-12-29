"""Shared deterministic route: QuestionPlan -> structure executor or grounding."""
from __future__ import annotations

from dataclasses import dataclass
import re

from organ.grounded import engine, structure
from organ.grounded.decision import (
    Citation,
    DerivedEvidence,
    DeterministicChecks,
    VetoReason,
    decision_to_dict,
    finalize,
)
from organ.grounded.question import QuestionPlan, parse_question


@dataclass(frozen=True)
class RouteResult:
    route: str
    handled: bool
    plan: QuestionPlan
    result: dict | None = None
    unsupported_reason: str | None = None


def route_structure(question: str, doc_text: str | None = None,
                    source: str = "documents") -> RouteResult:
    plan = parse_question(question)
    if plan.operation != "structure":
        return RouteResult("grounded", False, plan)
    if doc_text is None:
        return RouteResult("structure", False, plan,
                           unsupported_reason="no_document_text")
    result = structure.answer_documents(question, doc_text, source)
    if result is None:
        return RouteResult("structure", True, plan,
                           unsupported_reason="unsupported_structure")
    return RouteResult("structure", True, plan, result=result)


_QUOTE_RE = re.compile(r"“([^”]+)”")


def _sources_from_result(result: dict) -> dict[str, str]:
    sources: dict[str, str] = {}
    if result.get("source") and result.get("source_text"):
        sources[str(result["source"])] = str(result["source_text"])
    for item in result.get("evidence") or ():
        if isinstance(item, dict) and item.get("file") and item.get("text"):
            sources.setdefault(str(item["file"]), str(item["text"]))
    return sources


def _finalize_routed(result: dict, plan: QuestionPlan) -> dict:
    sources = _sources_from_result(result)
    if result.get("status") != "done":
        raw_reason = str(result.get("reason") or "insufficient_evidence")
        try:
            veto = VetoReason(raw_reason)
        except ValueError:
            veto = VetoReason.INSUFFICIENT_EVIDENCE
        if veto is VetoReason.NONE:
            veto = VetoReason.INSUFFICIENT_EVIDENCE
        decision = finalize(answer="", checks=DeterministicChecks(),
                            requested_veto=veto, sources=sources,
                            trace_id="router:abstain")
        return result | {"decision": decision_to_dict(decision)}
    derived = []
    for item in result.get("derived_evidence") or ():
        cdict = item.get("citation")
        citation = None
        if cdict and cdict.get("offset") is not None:
            source_name = str(cdict.get("source") or result.get("source") or "")
            offset = int(cdict["offset"])
            length = int(cdict.get("length") or 0)
            quote = str(cdict.get("quote") or "")
            if not quote:
                quote = sources.get(source_name, "")[offset:offset + length]
            citation = Citation(source_name, offset, offset + len(quote), quote)
        derived.append(DerivedEvidence(
            str(item.get("operation") or "structure"),
            (str(item.get("question") or plan.to_dict()),),
            str(item.get("value") or ""),
            citation,
        ))
    citations: list[Citation] = []
    quotes: list[str] = []
    if not derived:
        for match in _QUOTE_RE.finditer(str(result.get("value") or "")):
            quote = match.group(1)
            for source_name, source_text in sources.items():
                pos = source_text.find(quote)
                if pos >= 0:
                    citations.append(Citation(source_name, pos, pos + len(quote), quote))
                    quotes.append(quote)
                    break
    computed = result.get("grounded") == "computed"
    if computed and not derived and not citations:
        derived.append(DerivedEvidence(
            "computed_reply", (str(result.get("value") or ""),),
            str(result.get("value") or "")))
    answer = (str(derived[0].value) if derived
              else (quotes[0] if quotes else str(result.get("value") or "")))
    if derived:
        checks = DeterministicChecks(evidence_visible=True, quote_valid=True,
                                     answer_in_quote=True)
    elif computed:
        checks = DeterministicChecks(evidence_visible=True, quote_valid=True,
                                     answer_in_quote=True)
    else:
        checks = DeterministicChecks(
            evidence_visible=bool(citations),
            quote_valid=bool(citations),
            answer_in_quote=bool(citations),
        )
    decision = finalize(answer=answer, evidence=tuple(citations),
                        derived_evidence=tuple(derived), checks=checks,
                        sources=sources, trace_id="router:" + plan.operation)
    if not decision.supported:
        return result | {
            "status": "abstain", "grounded": "declined", "value": "",
            "reason": decision.veto_reason.value,
            "decision": decision_to_dict(decision),
        }
    return result | {"decision": decision_to_dict(decision)}


def answer_document_question(question: str, docs: list[str], names: list[str],
                             search=None, concept=None, expand=None,
                             lang: str = "en") -> dict:
    """Production-shaped docs answer using the shared route.

    Structural plans execute first against the loaded document text; other
    plans go through engine.answer_question (which owns retrieval/grounding).
    """
    doc_text = "\n\n".join(docs) if docs else None
    source = names[0] if names else "documents"
    routed = route_structure(question, doc_text, source)
    if routed.handled:
        if routed.result is not None:
            return _finalize_routed(
                routed.result | {"route": "structure", "plan": routed.plan.to_dict()},
                routed.plan)
        return _finalize_routed({
            "tool": "docs", "action": "query", "grounded": "declined",
            "status": "abstain", "value": "",
            "reason": routed.unsupported_reason or "unsupported_structure",
            "route": "structure", "plan": routed.plan.to_dict(),
        }, routed.plan)
    if search is None:
        search = _docs_search(docs, names)
    out = engine.answer_question(question, search, concept=concept,
                                 expand=expand, lang=lang)
    plan = parse_question(question)
    return _finalize_routed(out | {"route": "grounded", "plan": plan.to_dict()}, plan)


def _docs_search(docs: list[str], names: list[str]):
    def search(query: str, limit: int = 16):
        return [("### " + name + "\n" + text, name)
                for name, text in zip(names, docs)][:limit]
    return search


__all__ = ["RouteResult", "answer_document_question", "route_structure"]
