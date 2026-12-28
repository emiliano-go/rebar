"""Check a written reply before it is shown: the Python twin of proofs/RebarReplyGrounding.lean.

The writer emits words and numbered slots ("#0", "#1"). Code holds the values. A reply is
accepted only when every word is on the allowed list and every planned value is stated exactly
once; anything else is refused.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

_SLOT = re.compile(r"#([0-9]+)")


def slot_of(token: str) -> int | None:
    found = _SLOT.fullmatch(token)
    return int(found.group(1)) if found else None


def accepts(lexicon: frozenset[str] | set[str], slots: int, out: Sequence[str]) -> bool:
    stated = [0] * slots
    for token in out:
        index = slot_of(token)
        if index is None:
            if token not in lexicon:
                return False
        elif index >= slots:
            return False
        else:
            stated[index] += 1
    return all(n == 1 for n in stated)


def render(values: Sequence[str], lexicon: set[str], out: Sequence[str]) -> str | None:
    """The reply with the values filled in, or None when the writing is not accepted."""
    if not accepts(lexicon, len(values), out):
        return None
    return " ".join(t if slot_of(t) is None else values[slot_of(t)] for t in out)
