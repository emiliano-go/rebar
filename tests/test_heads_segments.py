import pytest

from organ.graph.segments import (Aggregate, Connective, Field, Frame, FrameSpec,
                                  SegmentError, Span, render)
from organ.graph.store import EvidenceStore

FRAMES = {"higher": FrameSpec("{a} is higher than {b}", "gt"),
          "spend": FrameSpec("Spend was {x}", "label")}


@pytest.fixture
def store():
    s = EvidenceStore()
    s.add("number", {"value": 42000, "unit": "USD"}, "n1")   # ev_1
    s.add("number", {"value": 35000, "unit": "USD"}, "n2")   # ev_2
    s.add("number", 7, "n3")                                  # ev_3
    s.add("text", "Paid by ACME in Q3", "n4")                 # ev_4
    s.add("record", {"who": ["Ana"]}, "n5")                   # ev_5
    return s


def reason(store, segments):
    with pytest.raises(SegmentError) as err:
        render(segments, store, FRAMES)
    return err.value.reason


def test_renders_only_proven_pieces(store):
    a, b = Field("ev_1", ()), Field("ev_2", ())
    out = render([Frame("higher", (("a", a), ("b", b))), Connective("period"),
                  Connective("also"), Span("ev_4", 8, 12), Field("ev_5", ("who", "0")),
                  Aggregate("difference", ("ev_1", "ev_2"))], store, FRAMES)
    assert out == ("42000 USD is higher than 35000 USD. Also, ACME Ana 7000 USD")


def test_false_relation_is_rejected(store):
    a, b = Field("ev_2", ()), Field("ev_1", ())
    assert reason(store, [Frame("higher", (("a", a), ("b", b)))]) == "relation_not_proven"


def test_rejections(store):
    assert reason(store, ["free text"]) == "unknown_segment"
    assert reason(store, [Connective("because")]) == "unknown_connective"
    assert reason(store, [Aggregate("sum", ("ev_1", "ev_3"))]) == "mixed_units"
    assert reason(store, [Aggregate("sum", ())]) == "empty_aggregate"
    assert reason(store, [Aggregate("sum", ("ev_1", "ev_1"))]) == "duplicate_operand"
    assert reason(store, [Span("ev_4", 0, 99)]) == "bad_span"
    assert reason(store, [Field("ev_5", ("nope",))]) == "missing_path"
    assert reason(store, [Frame("made_up", ())]) == "unknown_frame"


def test_contested_evidence_is_not_rendered(store):
    store.add("text", "disputed", "n6", status="contested")
    assert reason(store, [Span("ev_6", 0, 3)]) == "contested_evidence"
