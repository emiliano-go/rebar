"""Business on the loop: what the business organ puts on the loop for one message.

Proof: proofs/RebarOrganTurn.lean; tests/test_business_turn.py runs `entries` here and in Lean on
the same random results. Shown there: no answer puts nothing on the loop; an answer puts exactly
that answer, once, with its kind; the only entries are replies and plan texts (no record write).
Not covered: carry_out, which writes through the engine on a yes, and the waiting plan that the
serving file keeps.
"""
from __future__ import annotations

from organ.internal import business

Plan = business.Plan
carry_out = business.carry_out   # the yes runs it through the engine; the serving file calls it


def entries(got) -> list[tuple[str, object]]:
    """What the loop receives for one organ result: nothing, a reply text, or the plan waiting for a yes."""
    if got is None:
        return []
    if isinstance(got, business.Plan):
        return [("plan", got)]
    if isinstance(got, str):
        return [("reply", got)]
    raise TypeError("the business organ returned %r" % type(got).__name__)


def turn(text: str, rows, today) -> list[tuple[str, object]]:
    """The entries for one message. The organ reads the rows and writes nothing."""
    return entries(business.answer(text, rows, today))
