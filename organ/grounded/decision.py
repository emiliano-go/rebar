"""Deterministic final answer/abstain contract.

Only deterministic checks own ``veto_reason``. Neural model scores are carried
alongside for trace/ranking but can never clear a deterministic veto or produce
a supported decision on their own.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping


class Status(str, Enum):
    SUPPORTED = "supported"
    ABSTAIN = "abstain"


class VetoReason(str, Enum):
    NONE = "none"
    UNSUPPORTED_STRUCTURE = "unsupported_structure"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    INCOMPLETE_COVERAGE = "incomplete_coverage"
    UNRESOLVED_CONFLICT = "unresolved_conflict"
    INVALID_SPAN = "invalid_span"
    CITATION_MISMATCH = "citation_mismatch"
    CONSTRAINT_VIOLATION = "constraint_violation"
    LOW_SEMANTIC_SUPPORT = "low_semantic_support"


@dataclass(frozen=True)
class Citation:
    document_id: str
    start: int
    end: int
    quote: str
    section_id: str = ""


@dataclass(frozen=True)
class DerivedEvidence:
    operation: str
    inputs: tuple[str, ...]
    value: str
    citation: Citation | None = None


@dataclass(frozen=True)
class DeterministicChecks:
    evidence_visible: bool = True
    quote_valid: bool = True
    citation_roundtrip: bool = True
    answer_in_quote: bool = True
    answer_type_ok: bool = True
    relation_ok: bool = True
    completeness_ok: bool = True
    conflict_free: bool = True
    structure_supported: bool = True
    coverage_complete: bool = True
    semantic_support_ok: bool = True

    def first_failure(self) -> VetoReason:
        ordered = (
            ("evidence_visible", VetoReason.INSUFFICIENT_EVIDENCE),
            ("quote_valid", VetoReason.INVALID_SPAN),
            ("citation_roundtrip", VetoReason.CITATION_MISMATCH),
            ("answer_in_quote", VetoReason.INVALID_SPAN),
            ("answer_type_ok", VetoReason.CONSTRAINT_VIOLATION),
            ("relation_ok", VetoReason.CONSTRAINT_VIOLATION),
            ("completeness_ok", VetoReason.INCOMPLETE_COVERAGE),
            ("conflict_free", VetoReason.UNRESOLVED_CONFLICT),
            ("structure_supported", VetoReason.UNSUPPORTED_STRUCTURE),
            ("coverage_complete", VetoReason.INCOMPLETE_COVERAGE),
            ("semantic_support_ok", VetoReason.LOW_SEMANTIC_SUPPORT),
        )
        for name, reason in ordered:
            if not getattr(self, name):
                return reason
        return VetoReason.NONE

    def all_passed(self) -> bool:
        return self.first_failure() is VetoReason.NONE


@dataclass(frozen=True)
class Decision:
    status: Status
    answer: str = ""
    evidence: tuple[Citation, ...] = ()
    derived_evidence: tuple[DerivedEvidence, ...] = ()
    checks: DeterministicChecks = field(default_factory=DeterministicChecks)
    veto_reason: VetoReason = VetoReason.NONE
    nn_scores: Mapping[str, float] = field(default_factory=dict)
    trace_id: str = ""

    def __post_init__(self) -> None:
        if self.status is Status.SUPPORTED:
            if self.veto_reason is not VetoReason.NONE:
                raise ValueError("supported decision cannot carry a veto reason")
            if not self.checks.all_passed():
                raise ValueError(f"supported decision has failed check: {self.checks.first_failure().value}")
            if not self.evidence and not self.derived_evidence:
                raise ValueError("supported decision requires evidence or derived evidence")
            if not self.answer:
                raise ValueError("supported decision requires an answer")
            if self.evidence and self.derived_evidence:
                # Both are allowed when a derived answer cites supporting quotes,
                # but the answer must still satisfy the deterministic checks.
                pass
        else:
            if self.veto_reason is VetoReason.NONE:
                raise ValueError("abstain decision requires a deterministic veto reason")
            failure = self.checks.first_failure()
            if failure is not VetoReason.NONE and self.veto_reason is not failure:
                raise ValueError("veto reason does not match deterministic checks")

    @property
    def supported(self) -> bool:
        return self.status is Status.SUPPORTED


def verify_citation(citation: Citation,
                    sources: Mapping[str, str] | None) -> bool:
    if sources is None:
        return False
    source = sources.get(citation.document_id)
    if source is None:
        return False
    if not (0 <= citation.start < citation.end <= len(source)):
        return False
    return source[citation.start:citation.end] == citation.quote


def finalize(*, answer: str | None = None,
             evidence: tuple[Citation, ...] = (),
             derived_evidence: tuple[DerivedEvidence, ...] = (),
             checks: DeterministicChecks | None = None,
             sources: Mapping[str, str] | None = None,
             nn_scores: Mapping[str, float] | None = None,
             trace_id: str = "",
             requested_veto: VetoReason | None = None) -> Decision:
    """Deterministically finalize an answer or abstention.

    ``requested_veto`` is accepted for callers to report a deterministic veto
    from an organelle; it cannot be cleared by NN scores. Unknown/absent
    evidence fails closed.
    """
    check = checks or DeterministicChecks()
    citations = tuple(evidence)
    derived = tuple(derived_evidence)
    all_sources_ok = all(verify_citation(c, sources) for c in citations)
    derived_sources_ok = all(
        item.citation is None or verify_citation(item.citation, sources)
        for item in derived
    )
    citation_ok = all_sources_ok and derived_sources_ok
    if citations or any(item.citation is not None for item in derived):
        if not citation_ok:
            check = DeterministicChecks(
                **{**check.__dict__, "citation_roundtrip": False})
    if citations and answer:
        if not any(answer in c.quote for c in citations):
            if not derived:
                check = DeterministicChecks(
                    **{**check.__dict__, "answer_in_quote": False})
    if not citations and not derived:
        check = DeterministicChecks(
            **{**check.__dict__, "evidence_visible": False})
    if citations and not all(c.quote for c in citations):
        check = DeterministicChecks(**{**check.__dict__, "quote_valid": False})
    failure = check.first_failure()
    if requested_veto is not None and requested_veto is not VetoReason.NONE:
        # A deterministic organelle veto wins; NN scores cannot clear it.
        # Build a checks value whose first failure is that deterministic veto.
        flags = {name: True for name in DeterministicChecks.__dataclass_fields__}
        flag = {
            VetoReason.UNSUPPORTED_STRUCTURE: "structure_supported",
            VetoReason.INSUFFICIENT_EVIDENCE: "evidence_visible",
            VetoReason.INCOMPLETE_COVERAGE: "coverage_complete",
            VetoReason.UNRESOLVED_CONFLICT: "conflict_free",
            VetoReason.INVALID_SPAN: "quote_valid",
            VetoReason.CITATION_MISMATCH: "citation_roundtrip",
            VetoReason.CONSTRAINT_VIOLATION: "answer_type_ok",
            VetoReason.LOW_SEMANTIC_SUPPORT: "semantic_support_ok",
        }.get(requested_veto)
        if flag:
            flags[flag] = False
        check = DeterministicChecks(**flags)
        failure = requested_veto
    scores = dict(nn_scores or {})
    if failure is not VetoReason.NONE:
        return Decision(
            status=Status.ABSTAIN,
            answer=answer or "",
            evidence=citations,
            derived_evidence=derived,
            checks=check,
            veto_reason=failure,
            nn_scores=scores,
            trace_id=trace_id,
        )
    return Decision(
        status=Status.SUPPORTED,
        answer=answer or "",
        evidence=citations,
        derived_evidence=derived,
        checks=check,
        veto_reason=VetoReason.NONE,
        nn_scores=scores,
        trace_id=trace_id,
    )


def decision_to_dict(decision: Decision) -> dict:
    return {
        "status": decision.status.value,
        "answer": decision.answer,
        "evidence": [
            {"document_id": c.document_id, "section_id": c.section_id,
             "start": c.start, "end": c.end, "quote": c.quote}
            for c in decision.evidence
        ],
        "derived_evidence": [
            {"operation": d.operation, "inputs": list(d.inputs),
             "value": d.value,
             "citation": (None if d.citation is None else {
                 "document_id": d.citation.document_id,
                 "section_id": d.citation.section_id,
                 "start": d.citation.start, "end": d.citation.end,
                 "quote": d.citation.quote})}
            for d in decision.derived_evidence
        ],
        "checks": dict(decision.checks.__dict__),
        "veto_reason": decision.veto_reason.value,
        "nn_scores": dict(decision.nn_scores),
        "trace_id": decision.trace_id,
    }
