"""Nothing falls back: a part that breaks says so and the turn stops.

`fell_back()` stands in handlers that used to carry on with something else. It puts the error on
record and raises it, so what broke reaches the person's reply as an error and the trace as a crash.
"""
from __future__ import annotations

import os
import sys

from core_py import observe


class FellBack(RuntimeError):
    """A part took another way because the right one was not there."""


def _record(what: str) -> tuple[str, BaseException | None]:
    frame = sys._getframe(2)
    site = f"{os.path.relpath(frame.f_code.co_filename)}:{frame.f_lineno} {frame.f_code.co_name}"
    error = sys.exc_info()[1]
    observe.record("fallbacks", {"site": site, "error": type(error).__name__ if error else what}, part="loop", level="error")
    return site, error


def failed() -> str:
    """For one job among several: the error is put on record, and its words are handed back to stand
    as that job's own failure. The other jobs go on."""
    error = _record("")[1]
    return f"{type(error).__name__}: {error}"


def fell_back(what: str = "") -> None:
    site, error = _record(what)
    if error is not None:
        raise error
    raise FellBack(f"{site}: {what or 'took another way'}")
