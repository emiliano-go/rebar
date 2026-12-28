"""The big loop: one state for a request, organs as moves, a judge after every move.

The request is read as parts (organ/graph/plan.parts). Each part is offered to the moves in order.
The judge reads what a move returned together with the state and says whether to answer, to go on,
to ask, or to decline. A miss reopens the part for the next move; a figure found by one organ feeds
the part that points back at it.

Writes are never retried. A move that can change something runs only while no other move has claimed
the part, only for a request of one part, and whatever it returns ends the turn.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from organ.graph import plan

MAX_MOVES = 12
ANSWER, CONTINUE, ASK, DECLINE = "answer", "continue", "ask", "decline"
_NUMBER = re.compile(r"(?<![\w.,])[€$£]?\s?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.,])[€$£]?\s?\d+(?:\.\d+)?")


@dataclass
class Obs:
    """What a move saw. status: done | missing | ambiguous | failed."""
    status: str
    text: str
    value: str = ""                     # the figure a later part may point back at
    data: dict = field(default_factory=dict)


@dataclass
class Move:
    name: str
    run: Callable[[str, "State"], "Obs | None"]     # None: not this organ's
    writes: Callable[[str], bool] = lambda _part: False


@dataclass
class Step:
    part: int
    move: str
    status: str                         # an Obs status, or "pass" / "closed"
    verdict: str = ""


@dataclass
class State:
    request: str
    parts: list[str]
    done: list[tuple[str, Obs]] = field(default_factory=list)       # (move, observation) per part
    misses: list[tuple[str, Obs]] = field(default_factory=list)     # of the part in hand
    steps: list[Step] = field(default_factory=list)
    moves: int = 0

    @property
    def part(self) -> int:
        return len(self.done)


@dataclass
class Result:
    status: str                         # done | missing | ambiguous | failed | pass
    text: str
    move: str
    state: State
    data: dict = field(default_factory=dict)


def rule_judge(part: str, move: str, obs: Obs, state: State) -> str:
    """The judge used until a trained one is loaded: what the organ said about itself."""
    return {"done": ANSWER, "ambiguous": ASK}.get(obs.status, CONTINUE)


def figure(obs: Obs) -> str:
    """The figure of an observation: the one it names, else the only number in its text."""
    if obs.value:
        return obs.value
    found = {m.group().strip() for m in _NUMBER.finditer(obs.text)}
    return found.pop() if len(found) == 1 else ""


def _split(request: str) -> list[str]:
    """Parts only when a later one points back at an earlier result; otherwise the whole request."""
    nodes = plan.build(request)
    return [n.text for n in nodes] if any(n.needs is not None for n in nodes) else [request]


def _try(part: str, moves: Sequence[Move], state: State, judge, several: bool):
    """(move, obs, verdict) that ends this part, or None when no move could."""
    claimed = False
    state.misses = []
    for move in moves:
        if state.moves >= MAX_MOVES:
            break
        writing = move.writes(part)
        if writing and (claimed or several):
            state.steps.append(Step(state.part, move.name, "closed"))
            continue
        state.moves += 1
        obs = move.run(part, state)
        if obs is None:
            state.steps.append(Step(state.part, move.name, "pass"))
            continue
        claimed = True
        verdict = judge(part, move.name, obs, state)
        state.steps.append(Step(state.part, move.name, obs.status, verdict))
        if writing or verdict != CONTINUE:
            return move.name, obs, ANSWER if writing else verdict
        state.misses.append((move.name, obs))
    return None


def run(request: str, moves: Sequence[Move], judge=rule_judge) -> Result:
    state = State(request, _split(request))
    several = len(state.parts) > 1
    for i, part in enumerate(state.parts):
        if i and plan._BACK.search(part):
            value = figure(state.done[-1][1])
            if not value:
                return Result("pass", "", "", state)
            part = plan._BACK.sub(lambda _m: value, part, count=1)
        got = _try(part, moves, state, judge, several)
        if got is None:
            # nothing answered: the first miss says what is wanted, as the organ put it
            if state.misses and not several:
                move, obs = state.misses[0]
                return Result(obs.status, obs.text, move, state, obs.data)
            return Result("pass", "", "", state)
        move, obs, verdict = got
        if verdict == DECLINE:
            return Result("pass", "", move, state)
        if verdict == ASK:
            return Result("ambiguous", obs.text, move, state, obs.data)
        state.done.append((move, obs))
    move, last = state.done[-1]
    text = "\n\n".join(obs.text for _, obs in state.done)
    return Result(last.status, text, move, state, last.data)
