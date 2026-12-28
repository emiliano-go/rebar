"""No silent fallbacks: every handler that carries on after an error says so.

The first time a place falls back it prints the error with its traceback; after that it prints
at 10, 100, 1000 ... occurrences. REBAR_STRICT=1 raises instead of carrying on.
"""
from __future__ import annotations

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
    log = os.environ.get("REBAR_FALLBACK_LOG")
    if log and counts[site] == 1:   # which places really fire: the list to work through
        with open(log, "a") as fh:
            fh.write(f"{site}\t{type(error).__name__ if error else '-'}\t{str(error)[:160]}\n")
    n = counts[site]
    if n != 10 ** (len(str(n)) - 1):
        return
    head = f"!! REBAR FALLBACK x{n} at {site}: {what or ''}{type(error).__name__ if error else 'no error'}: {error or ''}"
    detail = "".join(traceback.format_exception(error)) if error is not None and n == 1 else ""
    print(head[:600], detail[-1500:], sep="\n", file=sys.stderr, flush=True)
