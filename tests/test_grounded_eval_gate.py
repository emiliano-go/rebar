"""Measured promotion-gate metrics for the grounded production path."""
from __future__ import annotations

import pytest

from organ.grounded import choose
from organ.grounded.quote import spans
from training import eval_production_grounded as production_eval
from training import promote_open_v3 as promotion


class _Ranker:
    def __call__(self, question, sentences):
        return [0.0 for _ in sentences]


class _Reader:
    def __init__(self, max_length):
        self.max_length = max_length

    def answer(self, question, texts):
        return [None for _ in texts]


def _result(**overrides):
    result = {
        "metric_schema_version": 2,
        "data_sha256": "frozen-data",
        "overall": {"right": 100, "wrong": 5},
        "by_kind": {"unanswerable": {"wrong": 2}},
        "citation_validity": 1.0,
        "citation_coverage": 0.75,
        "citation_answered": 75,
        "answerable_rows": 100,
        "silent_truncation": 0,
        "latency_p95_seconds": 1.0,
    }
    result.update(overrides)
    return result


def _freeze():
    return {
        "candidate": "A",
        "final_subset_sha256": "frozen-data",
        "gate": {
            "min_right_delta": 3,
            "max_wrong_delta": 0,
            "max_unanswerable_false_delta": 0,
            "citation_validity": 1.0,
            "citation_coverage": 0.5,
            "silent_truncation": 0,
            "metric_schema_version": 2,
        },
    }


def test_zero_citations_are_unmeasured_and_not_perfect():
    metrics = production_eval.citation_summary(0, 0, 10)
    assert metrics["citation_validity"] is None
    assert metrics["citation_coverage"] == 0.0
    assert metrics["citation_answered"] == 0
    assert metrics["answerable_rows"] == 10


def test_citation_summary_reports_validity_and_coverage():
    metrics = production_eval.citation_summary(9, 1, 10)
    assert metrics["citation_validity"] == pytest.approx(0.9)
    assert metrics["citation_coverage"] == pytest.approx(1.0)


def test_features_reports_a_region_the_reader_will_truncate():
    docs = ["one two three four five."]
    why = {}
    choose.features("what happened?", docs, spans(docs), _Reader(2), _Ranker(),
                    why=why)
    assert why["truncated_regions"] == 1


def test_features_does_not_report_truncation_when_region_fits():
    docs = ["two words."]
    why = {}
    choose.features("what happened?", docs, spans(docs), _Reader(64), _Ranker(),
                    why=why)
    assert "truncated_regions" not in why


def test_promotion_gate_passes_only_measured_candidate():
    cand = _result(overall={"right": 103, "wrong": 5})
    base = _result()
    assert promotion.gate_checks(cand, base, _freeze())["pass"] is True


@pytest.mark.parametrize("overrides", [
    {"citation_validity": None},
    {"citation_coverage": None},
    {"citation_coverage": 0.25},
    {"silent_truncation": None},
    {"metric_schema_version": 1},
])
def test_promotion_gate_fails_closed_on_unmeasured_metrics(overrides):
    cand = _result(overall={"right": 103, "wrong": 5}, **overrides)
    base = _result()
    assert promotion.gate_checks(cand, base, _freeze())["pass"] is False


def test_old_freeze_without_schema_fails_closed():
    cand = _result(overall={"right": 103, "wrong": 5})
    base = _result()
    freeze = _freeze()
    freeze["gate"].pop("metric_schema_version")
    assert promotion.gate_checks(cand, base, freeze)["pass"] is False
