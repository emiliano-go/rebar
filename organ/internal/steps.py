"""Run one named operation on the words chosen for its slots.

The words become values by code only, in this order: a figure from the records, a step of its
own, one stated number, one saved amount. A number in the question that ends up in no slot
means the question was not understood, and nothing is answered.
"""
from __future__ import annotations

import datetime
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from core_py.voice_lines import say
from organ.graph.operations import OPS, Op
from organ.internal import math_operators, math_organ, record_query, think

DEPTH = 2  # a step inside a step inside the question
_CODES = {"€": "EUR", "$": "USD", "£": "GBP"}  # records say the code, people type the sign
_PART = re.compile(r"\b(of|after|plus|minus|less|with|without|on|off|between|and|times)\b|%",
                   re.IGNORECASE)


@dataclass
class Figure:
    value: Decimal
    money: str = ""
    percent: bool = False


@dataclass
class Ran:
    text: str
    status: str  # done or missing
    value: Decimal | None = None
    money: str = ""
    steps: list[str] = field(default_factory=list)


@dataclass
class World:
    """What a step may look at. `read` turns a phrase into (operation name, slot words)."""

    statements: Sequence = ()
    rows: Callable[[str], list[dict]] = lambda archive: []
    today: datetime.date = field(default_factory=datetime.date.today)
    read: Callable[[str], tuple[str, dict[str, str]] | None] = lambda phrase: None


class _Cannot(Exception):
    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self.text = text


def run(name: str, slots: dict[str, str], world: World, question: str = "") -> Ran | None:
    """The answer to one operation, a named missing value, or None when it does not fit."""
    op = OPS[name]
    if set(slots) != set(op.slots):
        return None
    if question:
        # the stated numbers must be used once each by position, so "12 by 12" is two 12s
        if not _all_used(question, slots) or not math_operators.fits(name, question):
            return None
    elif len({words.lower() for words in slots.values()}) < len(slots):
        return None  # without the question, one string cannot be both sides of an operation
    try:
        return _think(op, slots, world, question) if op.kind == "think" else _run(op, slots, world, 0)
    except _Cannot as stop:
        return Ran(stop.text, "missing") if stop.text else None


def _all_used(question: str, slots: dict[str, str]) -> bool:
    used = [n.value for words in slots.values() for n in math_organ._numbers(words.lower())]
    asked = [n.value for n in math_organ._numbers(question.lower())]
    # exactly: one stated number may not fill two slots either
    return sorted(used) == sorted(asked)


def _run(op: Op, slots: dict[str, str], world: World, depth: int) -> Ran:
    if op.kind == "think":
        return _think(op, slots, world)
    figures = {slot: _figure(words, op.slots[slot], slot, world, depth)
               for slot, words in slots.items()}
    for slot, figure in figures.items():
        if figure.percent and op.slots[slot] != "rate":
            raise _Cannot()
    money = {_CODES.get(f.money, f.money) for f in figures.values() if f.money}
    if len(money) > 1:
        raise _Cannot(say(None, "steps.mixed"))
    code = money.pop() if money else ""
    calc = math_organ._Calc(next((s for s, c in _CODES.items() if c == code), code and code + " "))
    values = {slot: f.value for slot, f in figures.items()}
    try:
        if op.kind == "plain":
            result = calc.exact(op.run, **values)
            shown = calc._record(op.run, values, calc.money_text(result))
            text = say(None, "steps.result", value=shown)
        else:
            extra = {"compound": Decimal(1)} if op.run == "Interest" else {}
            text = getattr(math_organ, op.run)(**values, **extra).work(calc)
    except math_organ._Refused:
        raise _Cannot(say(None, "math.cannot")) from None
    # the line of working that holds the answer: adding tax shows the tax first
    return Ran(text, "done", _value(calc, 1 if op.run == "AddTax" else 0), calc.money, calc.steps)


def _value(calc, at: int) -> Decimal | None:
    if len(calc.steps) <= at:
        return None
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", calc.steps[at].rsplit("=", 1)[-1])
    return Decimal(found[-1].replace(",", "")) if found else None


def _figure(words: str, kind: str, slot: str, world: World, depth: int) -> Figure:
    try:
        found = record_query.number(words, world.rows, world.today)
    except record_query.Unreadable:
        raise _Cannot(say(None, "steps.no_figure", what=words)) from None
    if found:
        return Figure(found.value, found.unit)
    numbers = math_organ._numbers(words.lower())
    if depth < DEPTH and (len(numbers) > 1 or (_PART.search(words) and len(words.split()) > 2)):
        inner = world.read(words)
        if inner and OPS[inner[0]].kind != "think" and _all_used(words, inner[1]) \
                and words not in inner[1].values():
            ran = _run(OPS[inner[0]], inner[1], world, depth + 1)
            if ran.value is not None:
                return Figure(ran.value, ran.money)
    if len(numbers) == 1:
        number = numbers[0]
        value = number.value
        if slot == "months" and re.search(r"\b(years?|yrs?|años?)\b", words, re.IGNORECASE):
            value *= 12
        if slot == "years" and re.search(r"\b(months?|meses)\b", words, re.IGNORECASE):
            if value % 12:
                raise _Cannot(say(None, "math.cannot"))
            value /= 12
        return Figure(value, number.money, number.percent)
    if not numbers and kind == "amount":
        thought = think.Thought("", "done")
        try:
            thing = think._Memory(world.statements, thought).find(words, "amount")
        except think._Stop as stop:
            raise _Cannot(stop.text) from None
        return Figure(Decimal(str(thing.value)), thing.unit)
    raise _Cannot(say(None, "steps.no_figure", what=words))


_UNIT = re.compile(r"\b(day|week|month|year)s\b", re.IGNORECASE)
_LENGTHS = ("_until", "_since", "_between")        # answered in the unit asked for


def _think(op: Op, slots: dict[str, str], world: World, question: str = "") -> Ran:
    thought = think.Thought("", "done")
    memory = think._Memory(world.statements, thought)
    try:
        word = {"word": op.word} if op.word else {}
        if op.run in _LENGTHS and (asked := _UNIT.search(question)):
            word["unit"] = asked.group().lower()
        answer = getattr(think, op.run)(memory, world.today, **slots, **word)
    except think._Stop as stop:
        if not thought.sources and stop.status == "missing":
            raise _Cannot() from None
        raise _Cannot(stop.text) from None
    if answer is None:
        raise _Cannot()
    basis = "\"; \"".join(dict.fromkeys(
        getattr(s, "said", "") or s.text for s in world.statements if f"memory:{s.id}" in thought.sources))
    return Ran(answer + say(None, "memory.basis", source=basis), "done")
