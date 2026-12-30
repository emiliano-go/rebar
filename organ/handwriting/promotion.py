"""Promotion rule for personal handwriting models.

This is the executable twin of ``proofs/RebarPersonalModelPromotion.lean``.
Errors are kept as integer (errors, total) pairs so comparison is exact
cross-multiplication, not floating point.
"""
from __future__ import annotations

from typing import Iterable

from .errors import HandwritingError


def _score(value: Iterable[int], name: str) -> tuple[int, int]:
    try:
        errors, total = (int(x) for x in value)
    except (TypeError, ValueError) as exc:
        raise HandwritingError(f"{name} must be a pair of integers") from exc
    if errors < 0 or total <= 0 or errors > total:
        raise HandwritingError(f"{name} must satisfy 0 <= errors <= total and total > 0")
    return errors, total


def should_promote(
    old_heldout: Iterable[int],
    new_heldout: Iterable[int],
    old_printed: Iterable[int],
    new_printed: Iterable[int],
) -> bool:
    """True only if held-out reading is strictly better and printed no worse."""
    ohe, oht = _score(old_heldout, "old held-out")
    nhe, nht = _score(new_heldout, "new held-out")
    ope, opt = _score(old_printed, "old printed")
    npe, npt = _score(new_printed, "new printed")
    return nhe * oht < ohe * nht and npe * opt <= ope * npt
