"""No silent fallbacks: every handler that carries on after an error says so.

The first time a place falls back it prints the error with its traceback; after that it prints
at 10, 100, 1000 ... occurrences. REBAR_STRICT=1 raises instead of carrying on.
"""
from __future__ import annotations

from core_py import observe
import os
import sys
import traceback
from collections import Counter

counts: Counter = Counter()


def fell_back(what: str = "") -> None:
    frame = sys._getframe(1)
    site = f"{os.path.relpath(frame.f_code.co_filename)}:{frame.f_lineno} {frame.f_code.co_name}"
    error = sys.exc_info()[1]
    if error is not None and os.environ.get("REBAR_STRICT", "0") == "1":
        raise error
    counts[site] += 1
    kind = type(error).__name__ if error else "no error"
    if counts[site] == 1:       # which places really fire: the list to work through
        observe.record("fallbacks", {"site": site, "error": kind}, part="loop", level="error")
    n = counts[site]
    if n != 10 ** (len(str(n)) - 1):
        return
    words = observe.enabled("trace")        # an error's message can quote what a person wrote
    head = f"!! REBAR FALLBACK x{n} at {site}: {what or ''}{kind}" + (f": {error or ''}" if words else "")
    detail = ""
    if error is not None and n == 1:
        detail = "".join(traceback.format_exception(error) if words
                         else traceback.format_tb(error.__traceback__))
    observe.say(head[:600], detail[-1500:])
