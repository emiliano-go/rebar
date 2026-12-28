"""Object boxes -> Percepts (heads.py) and spatial answers (spatial.py).

The locator is injected: any callable that maps (image bytes, labels) to detections. No
model is loaded here. A label the locator does not return above `min_score` is missing,
never absent: `Scene.relation` answers "missing" for it, not "no".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from organ.graph.errors import GraphError
from organ.graph.heads import Percept
from organ.graph.spatial import SPATIAL, relate

#: Detections below this score are dropped and their label is reported missing.
MIN_SCORE = 0.5


class SceneError(GraphError):
    """A label, detection or locator output was rejected. `reason` is a snake_case code."""


@dataclass(frozen=True)
class Detection:
    """One located instance of a label. Box is (x0, y0, x1, y1) in image pixels."""

    label: str
    box: tuple[int, int, int, int]
    score: float


class Locator(Protocol):
    def __call__(self, image: bytes, labels: Sequence[str]) -> Sequence[Detection]: ...


@dataclass(frozen=True)
class Scene:
    """Detections that passed `min_score`, plus the asked labels that did not."""

    percepts: tuple[Percept, ...]
    missing: tuple[str, ...]

    def relation(self, a: str, relation: str, b: str) -> str:
        """Whether `a <relation> b` in the picture: yes, no, mixed or missing."""
        if relation not in SPATIAL:
            raise SceneError("unknown_relation", f"relation must be one of {SPATIAL}")
        objects = [(p.value, p.box) for p in self.percepts]
        return relate(objects, a, relation, b)


def _check_labels(labels: Sequence[str]) -> tuple[str, ...]:
    if isinstance(labels, str) or not labels:
        raise SceneError("bad_labels", "labels must be a non-empty sequence of strings")
    if not all(isinstance(x, str) and x.strip() for x in labels):
        raise SceneError("bad_labels", "every label must be a non-empty string")
    if len(set(labels)) != len(labels):
        raise SceneError("bad_labels", "labels must be unique")
    return tuple(labels)


def _check_detection(det: object, asked: tuple[str, ...]) -> Detection:
    if not isinstance(det, Detection):
        raise SceneError("bad_detection", "locator must return Detection values")
    if det.label not in asked:
        raise SceneError("unasked_label", f"locator returned unasked label {det.label!r}")
    if len(det.box) != 4 or not all(isinstance(v, int) for v in det.box):
        raise SceneError("bad_box", "box must be four integers (x0, y0, x1, y1)")
    x0, y0, x1, y1 = det.box
    if x1 <= x0 or y1 <= y0 or x0 < 0 or y0 < 0:
        raise SceneError("bad_box", f"box {list(det.box)} is empty or negative")
    if isinstance(det.score, bool) or not 0.0 <= det.score <= 1.0:
        raise SceneError("bad_score", f"score {det.score!r} is outside [0, 1]")
    return det


def scene_from_image(image: bytes, labels: Sequence[str], locator: Locator,
                     min_score: float = MIN_SCORE, page: int = 0) -> Scene:
    """Run the locator once and keep detections at or above `min_score`.

    Each kept detection becomes a `text` Percept whose value is the label and whose
    confidence is the detection score.
    """
    asked = _check_labels(labels)
    if not 0.0 <= min_score <= 1.0:
        raise SceneError("bad_threshold", "min_score must be in [0, 1]")
    detections = [_check_detection(d, asked) for d in locator(image, asked)]
    kept = [d for d in detections if d.score >= min_score]
    percepts = tuple(
        Percept("text", d.label, page, tuple(d.box), float(d.score)) for d in kept
    )
    found = {d.label for d in kept}
    missing = tuple(label for label in asked if label not in found)
    return Scene(percepts=percepts, missing=missing)
