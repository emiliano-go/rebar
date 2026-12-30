"""Errors raised by the personal-handwriting feature."""
from __future__ import annotations


class HandwritingError(RuntimeError):
    """A clear, actionable handwriting failure.

    The feature never silently substitutes a different reader or an empty
    result when an image, mark store, model, or general HTR head is missing.
    """
