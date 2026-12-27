import pytest

from organ.graph.errors import GraphError
from organ.graph.heads import Percept
from organ.internal.scene import Detection, Scene, SceneError, scene_from_image

IMAGE = b"not decoded here: the locator is a fake"
CAT = (0, 50, 40, 90)
DOG = (60, 40, 120, 90)


class FakeLocator:
    """Returns fixed detections and records what it was asked."""

    def __init__(self, detections):
        self.detections = list(detections)
        self.calls = []

    def __call__(self, image, labels):
        self.calls.append((image, tuple(labels)))
        return list(self.detections)


def scene(detections, labels=("cat", "dog", "bird"), min_score=0.5):
    return scene_from_image(IMAGE, labels, FakeLocator(detections), min_score=min_score)


def test_detections_become_text_percepts_with_score_as_confidence():
    s = scene([Detection("cat", CAT, 0.9), Detection("dog", DOG, 0.75)])
    assert [type(p) for p in s.percepts] == [Percept, Percept]
    cat = s.percepts[0]
    assert (cat.kind, cat.value, cat.page, cat.box, cat.confidence) == (
        "text", "cat", 0, CAT, 0.9)
    assert s.missing == ("bird",)


def test_low_score_is_missing_not_absent():
    s = scene([Detection("cat", CAT, 0.9), Detection("dog", DOG, 0.2)])
    assert [p.value for p in s.percepts] == ["cat"]
    assert s.missing == ("dog", "bird")
    assert s.relation("cat", "left_of", "dog") == "missing"
    assert s.relation("dog", "right_of", "cat") == "missing"


def test_threshold_is_inclusive_and_configurable():
    dets = [Detection("cat", CAT, 0.5)]
    assert [p.value for p in scene(dets).percepts] == ["cat"]
    assert scene(dets, min_score=0.6).missing == ("cat", "dog", "bird")


def test_relations_follow_the_boxes():
    s = scene([Detection("cat", CAT, 0.9), Detection("dog", DOG, 0.9)])
    assert s.relation("cat", "left_of", "dog") == "yes"
    assert s.relation("dog", "left_of", "cat") == "no"
    assert s.relation("cat", "right_of", "dog") == "no"
    assert s.relation("cat", "above", "dog") == "no"    # same band, not above
    assert s.relation("cat", "overlaps", "dog") == "no"


def test_vertical_relations():
    top = (10, 0, 30, 20)
    bottom = (10, 100, 30, 120)
    s = scene([Detection("cat", top, 0.9), Detection("dog", bottom, 0.9)])
    assert s.relation("cat", "above", "dog") == "yes"
    assert s.relation("dog", "below", "cat") == "yes"
    assert s.relation("cat", "below", "dog") == "no"


def test_several_instances_of_one_label_give_mixed_when_they_disagree():
    second_cat = (200, 50, 240, 90)
    s = scene([Detection("cat", CAT, 0.9), Detection("cat", second_cat, 0.8),
               Detection("dog", DOG, 0.9)])
    assert len(s.percepts) == 3
    assert s.relation("cat", "left_of", "dog") == "mixed"


def test_relation_on_a_label_never_asked_is_missing_not_no():
    s = scene([Detection("cat", CAT, 0.9), Detection("dog", DOG, 0.9)])
    assert s.relation("cat", "left_of", "bird") == "missing"


def test_unknown_relation_is_rejected():
    s = scene([])
    with pytest.raises(SceneError) as err:
        s.relation("cat", "in_front_of", "dog")
    assert err.value.reason == "unknown_relation"


def test_locator_receives_the_labels_once_and_the_image():
    fake = FakeLocator([])
    scene_from_image(IMAGE, ["cat", "dog"], fake)
    assert fake.calls == [(IMAGE, ("cat", "dog"))]


def test_no_detections_means_everything_is_missing():
    s = scene([])
    assert s.percepts == () and s.missing == ("cat", "dog", "bird")
    assert isinstance(s, Scene)


@pytest.mark.parametrize("labels, reason", [
    ([], "bad_labels"),
    ("cat", "bad_labels"),
    (["cat", ""], "bad_labels"),
    (["cat", 3], "bad_labels"),
    (["cat", "cat"], "bad_labels"),
])
def test_bad_labels_are_rejected_before_the_locator_runs(labels, reason):
    fake = FakeLocator([])
    with pytest.raises(SceneError) as err:
        scene_from_image(IMAGE, labels, fake)
    assert err.value.reason == reason
    assert fake.calls == []


def test_bad_threshold_is_rejected():
    with pytest.raises(SceneError) as err:
        scene_from_image(IMAGE, ["cat"], FakeLocator([]), min_score=1.5)
    assert err.value.reason == "bad_threshold"


@pytest.mark.parametrize("detection, reason", [
    ("cat", "bad_detection"),
    (Detection("bird", CAT, 0.9), "unasked_label"),
    (Detection("cat", (5, 5, 5, 9), 0.9), "bad_box"),
    (Detection("cat", (-1, 0, 4, 4), 0.9), "bad_box"),
    (Detection("cat", (0.5, 0, 4, 4), 0.9), "bad_box"),
    (Detection("cat", CAT, 1.2), "bad_score"),
    (Detection("cat", CAT, True), "bad_score"),
])
def test_bad_locator_output_is_rejected(detection, reason):
    with pytest.raises(SceneError) as err:
        scene([detection], labels=("cat", "dog"))
    assert err.value.reason == reason


def test_scene_errors_are_graph_errors():
    assert issubclass(SceneError, GraphError)
