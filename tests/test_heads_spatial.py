import pytest

from organ.graph.segments import Field, Frame, FrameSpec, SegmentError, render
from organ.graph.spatial import holds, relate
from organ.graph.store import EvidenceStore

CAT, DOG = (0, 50, 40, 90), (60, 40, 120, 90)


def test_relations():
    assert holds("left_of", CAT, DOG) and holds("right_of", DOG, CAT)
    assert not holds("left_of", DOG, CAT)
    assert not holds("above", CAT, DOG)          # they share the same band
    assert holds("inside", (65, 45, 75, 55), DOG)
    assert holds("overlaps", CAT, (30, 60, 70, 80))
    with pytest.raises(ValueError):
        holds("left_of", (5, 5, 5, 9), DOG)


def test_relate_never_turns_a_missed_detection_into_no():
    seen = [("cat", CAT), ("dog", DOG)]
    assert relate(seen, "cat", "left_of", "dog") == "yes"
    assert relate(seen, "dog", "left_of", "cat") == "no"
    assert relate(seen, "cat", "left_of", "bird") == "missing"
    assert relate(seen + [("cat", (200, 50, 240, 90))], "cat", "left_of", "dog") == "mixed"


def test_composer_can_only_state_a_relation_the_boxes_show():
    store = EvidenceStore()
    for label, box in (("cat", CAT), ("dog", DOG)):
        store.add("record", {"label": label}, "visual_head",
                  source={"uri": "a.png", "page": 0, "box": list(box)})
    frames = {"left": FrameSpec("The {a} is left of the {b}", "left_of")}
    cat, dog = Field("ev_1", ("label",)), Field("ev_2", ("label",))
    assert render([Frame("left", (("a", cat), ("b", dog)))], store, frames) == \
        "The cat is left of the dog"
    with pytest.raises(SegmentError):
        render([Frame("left", (("a", dog), ("b", cat)))], store, frames)
