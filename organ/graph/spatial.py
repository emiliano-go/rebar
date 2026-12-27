"""Exact 2D relations between boxes (x0, y0, x1, y1), origin top left.

Geometry only: it says where boxes are in the picture, not where things are in
the world. Depth ("in front of") and actions ("holding") are not derivable here.
"""
from __future__ import annotations

from typing import Sequence

SPATIAL = ("left_of", "right_of", "above", "below", "inside", "overlaps")
#: Two boxes are side by side only if they share less than this much of the
#: narrower one along that axis.
MAX_SHARED = 0.5
#: Fraction of a box's area that must lie within another to count as inside.
CONTAINED = 0.9


def _shared(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _area(box: Sequence[float]) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def _check(box: Sequence[float]) -> None:
    if len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"bad box {list(box)}")


def _before(a: Sequence[float], b: Sequence[float], axis: int) -> bool:
    lo, hi = axis, axis + 2
    narrower = min(a[hi] - a[lo], b[hi] - b[lo])
    return (a[lo] + a[hi] < b[lo] + b[hi]
            and _shared(a[lo], a[hi], b[lo], b[hi]) < MAX_SHARED * narrower)


def holds(relation: str, a: Sequence[float], b: Sequence[float]) -> bool:
    """Whether `a <relation> b`."""
    _check(a)
    _check(b)
    if relation == "left_of":
        return _before(a, b, 0)
    if relation == "right_of":
        return _before(b, a, 0)
    if relation == "above":
        return _before(a, b, 1)
    if relation == "below":
        return _before(b, a, 1)
    common = _shared(a[0], a[2], b[0], b[2]) * _shared(a[1], a[3], b[1], b[3])
    if relation == "inside":
        return common >= CONTAINED * _area(a) and _area(a) < _area(b)
    if relation == "overlaps":
        return common > 0
    raise ValueError(f"unknown relation {relation!r}")


def relate(objects: Sequence[tuple[str, Sequence[float]]], a: str, relation: str,
           b: str) -> str:
    """Answer "is the a <relation> the b" over detections: yes, no, mixed, missing.

    "missing" means a label was not detected, which is not evidence of absence.
    """
    firsts = [box for label, box in objects if label == a]
    seconds = [box for label, box in objects if label == b]
    answers = {holds(relation, x, y) for x in firsts for y in seconds if x is not y}
    if not answers:
        return "missing"
    if len(answers) > 1:
        return "mixed"
    return "yes" if answers.pop() else "no"
