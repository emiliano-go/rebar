import pytest

from organ.grounded.decision import (
    Citation,
    Decision,
    DerivedEvidence,
    DeterministicChecks,
    Status,
    VetoReason,
    finalize,
    verify_citation,
)


def _citation(source="Alice married Bob.", start=0, end=18):
    return Citation("doc", start, end, source[start:end], "sec")


def test_supported_requires_roundtrip_and_checks_and_nn_cannot_clear_veto():
    source = {"doc": "Alice married Bob."}
    c = _citation()
    assert verify_citation(c, source)
    ok = finalize(answer="Bob", evidence=(c,), sources=source,
                  nn_scores={"reader": 9.0, "verifier": 9.0})
    assert ok.status is Status.SUPPORTED and ok.supported
    bad_checks = DeterministicChecks(answer_type_ok=False)
    veto = finalize(answer="Bob", evidence=(c,), sources=source,
                    checks=bad_checks, nn_scores={"reader": 9.0, "verifier": 9.0})
    assert veto.status is Status.ABSTAIN
    assert veto.veto_reason is VetoReason.CONSTRAINT_VIOLATION
    assert veto.nn_scores["reader"] == 9.0


def test_bad_offsets_and_answer_not_in_quote_abstain():
    source = {"doc": "Alice married Bob."}
    bad = Citation("doc", 1, 19, "lice married Bob.")
    out = finalize(answer="Bob", evidence=(bad,), sources=source)
    assert out.veto_reason is VetoReason.CITATION_MISMATCH
    c = _citation()
    out = finalize(answer="Carol", evidence=(c,), sources=source)
    assert out.veto_reason is VetoReason.INVALID_SPAN
    out = finalize(answer="Bob", evidence=(c,), sources=None)
    assert out.veto_reason is VetoReason.CITATION_MISMATCH


def test_missing_evidence_abstains_and_derived_evidence_supported():
    out = finalize(answer="2", checks=DeterministicChecks(), sources={})
    assert out.veto_reason is VetoReason.INSUFFICIENT_EVIDENCE
    derived = DerivedEvidence("count", ("outline:parts",), "2", _citation())
    ok = finalize(answer="2", derived_evidence=(derived,),
                  sources={"doc": "Alice married Bob."})
    assert ok.status is Status.SUPPORTED


def test_direct_constructed_supported_with_failed_check_is_rejected():
    with pytest.raises(ValueError):
        Decision(status=Status.SUPPORTED, answer="Bob",
                 evidence=(_citation(),),
                 checks=DeterministicChecks(conflict_free=False))
    with pytest.raises(ValueError):
        Decision(status=Status.ABSTAIN, veto_reason=VetoReason.NONE)
