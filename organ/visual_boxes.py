"""The object box interface between a detector and the spatial reader.

A detector is any callable ``detect(image, names=()) -> boxes``:

- ``image`` is the encoded file (PNG, JPEG, ...) as bytes.
- ``names`` are the things the question asked about, as written. A fixed-class
  detector ignores them; an open-vocabulary one searches for them. Calling
  ``detect(image)`` alone must work.
- Each box is a ``Box``: the label, a score in [0, 1] and the corners
  ``x0, y0, x1, y1`` in pixels of the stored pixel grid (origin top left, EXIF
  orientation NOT applied; the reader applies it).

The detector side registers itself once with ``register_detector``. Nothing is
registered by default, and the reader then says that no detector is available.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Box:
    """One detected instance."""

    label: str
    score: float
    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("box label is empty")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"box score {self.score!r} is outside [0, 1]")
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError(f"box {(self.x0, self.y0, self.x1, self.y1)} is empty")

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


class Detector(Protocol):
    def __call__(self, image: bytes, names: Sequence[str] = ()) -> Sequence[Box]: ...


@dataclass(frozen=True)
class Registered:
    detect: Detector
    #: Boxes scoring below this are ignored. Score scales differ per model.
    min_score: float
    #: Asked word -> detector label, for words the model has no class for
    #: ("mug" -> "cup"). Answers still quote the detected label.
    aliases: Mapping[str, str]


_REGISTERED: Registered | None = None


def register_detector(detect: Detector | None, min_score: float = 0.5,
                      aliases: Mapping[str, str] | None = None) -> None:
    """Install the process-wide detector (None removes it)."""
    global _REGISTERED
    if detect is None:
        _REGISTERED = None
        return
    if not 0.0 <= min_score <= 1.0:
        raise ValueError("min_score must be in [0, 1]")
    _REGISTERED = Registered(detect, min_score, dict(aliases or {}))


def registered_detector() -> Registered | None:
    return _REGISTERED
