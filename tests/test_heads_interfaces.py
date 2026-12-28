import pytest

from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.heads import (Decision, GraphView, HeadError, Percept, check_decision,
                               check_plan, percepts_from_ocr, percepts_to_evidence)
from organ.graph.store import EvidenceStore


def test_decision_is_closed_and_budgeted():
    with pytest.raises(HeadError):
        Decision("improvise")
    with pytest.raises(HeadError):
        Decision("call", loops=9)
    with pytest.raises(HeadError):
        check_decision(Decision("call"), GraphView("t", "q", reads_left=0))
    assert check_decision(Decision("finish"), GraphView("t", "q", reads_left=0))


def test_plan_cannot_name_an_unoffered_tool():
    delta = PlanDelta("t", 0, (TaskNode("a", "rm_rf", {}),))
    with pytest.raises(HeadError) as err:
        check_plan(delta, GraphView("t", "q"), [{"name": "search"}])
    assert err.value.reason == "unoffered_tool"


def test_low_confidence_percepts_are_returned_not_dropped():
    ocr = {"lines": [{"text": "Total 12", "confidence": 91.0, "bbox": [0, 0, 5, 5]},
                     {"text": "smudge", "confidence": 30.0, "bbox": [0, 6, 5, 9]},
                     {"text": "  ", "confidence": 99.0, "bbox": [0, 0, 1, 1]}]}
    store = EvidenceStore()
    ids, rejected = percepts_to_evidence(percepts_from_ocr(ocr), store, "a.png", 0.6)
    assert [store.get(i)["value"] for i in ids] == ["Total 12"]
    assert [p.value for p in rejected] == ["smudge"]
    assert store.get(ids[0])["source"]["box"] == [0, 0, 5, 5]
    with pytest.raises(HeadError):
        Percept("text", "x", 0, (0, 0, 1, 1), 91.0)
