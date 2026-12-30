"""The loop's own decisions, with nothing else in them: who may run, what is kept, when it stops.

The Python twin of proofs/RebarLoop.lean. `big_loop` asks these functions and does what they say;
what an organ or a head reports is the input, and it may report anything.
tests/test_loop_rules_lean.py runs both on the same random turns.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

MAX_MOVES = 12       # moves that returned something, over the whole turn
MAX_ROUNDS = 12      # times the moves are gone through for one part


@dataclass(frozen=True)
class Tally:
    """Where one part of a request stands."""
    moves: int = 0
    rounds: int = 0
    claimed: bool = False           # an organ took the request
    wrote: bool = False             # a save was kept


@dataclass(frozen=True)
class Seen:
    """What came of one move, as facts."""
    passed: bool = False            # not this organ's
    changed: bool = False           # it saved something
    lacks: bool = False             # it left out part of what was said, or says what nothing accounts for
    repeat: bool = False            # the same result as before
    quiet: bool = False             # it read and would not answer
    more: bool = False              # it wants another try
    passed_on: bool = False         # it found nothing, or the words were not its own
    done: bool = False
    asks: bool = False              # it waits for the user, or for the client's tool
    wants: bool = False             # a search is still to be made
    owns: bool = False              # the organ that may write
    said: str = "continue"          # the head's word, used only when code cannot tell


ENDS = ("finish", "clarify", "abstain")


def may_round(t: Tally) -> bool:
    return t.moves < MAX_MOVES and t.rounds < MAX_ROUNDS


def may_run(t: Tally, owns: bool, several: bool) -> bool:
    """One writer for a request: none after another took it, in a later round, or inside a chain."""
    return t.moves < MAX_MOVES and not (owns and (t.claimed or several or t.rounds > 1 or t.wrote))


def ruled(s: Seen) -> str:
    """What code can tell without judging the answer; "" leaves it to the head."""
    if s.asks:
        return "clarify"
    if s.wants and not s.changed:
        return "continue"
    if s.owns:
        return "finish"
    if not s.done:
        return "continue"
    return "finish" if s.changed else ""


def settle(t: Tally, s: Seen) -> tuple[Tally, str, bool]:
    """(where the part stands now, what to do, whether what the move saved is taken back)."""
    if s.passed:
        return t, "pass", s.changed
    if s.lacks or (s.changed and t.wrote):          # not what was said, or a second save
        return replace(t, moves=t.moves + 1), "repair", True
    t = replace(t, claimed=t.claimed or not (s.quiet or s.passed_on or s.more))
    if s.repeat:
        return t, "same", True
    t = replace(t, moves=t.moves + (not s.quiet))
    if s.quiet or s.more:                           # not an ending, so nothing it saved stays
        return t, "continue", s.changed
    action = ruled(s) or s.said
    # a save stays only with the result that ends the part: what is not said is not kept
    undone = (s.changed and action not in ("finish", "clarify")) or (action in ("repair", "abstain") and s.done)
    return replace(t, wrote=t.wrote or (s.changed and not undone)), action, undone
