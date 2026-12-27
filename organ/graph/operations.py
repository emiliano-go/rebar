"""Every calculation the assistant can do, described as a tool the input head can rank.

The head picks the operation and copies the words for each slot; code reads the words, runs
the sum and refuses what does not check. A slot's words may themselves be a step.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Op:
    name: str
    description: str
    slots: dict[str, str]  # slot -> "rate", "amount", "count", "who" or "event"
    kind: str  # math, think or plain
    run: str  # class in math_organ, function in think, or an arithmetic expression
    word: str = ""  # the side asked about, for older and younger


def _op(name, description, kind, run, word="", **slots) -> tuple[str, Op]:
    return name, Op(name, description, slots, kind, run, word)


OPS = dict((
    _op("percent_of", "a percentage of an amount, such as a commission or a tip", "math",
        "PercentOf", rate="rate", base="amount"),
    _op("add_tax", "add VAT or sales tax on top of a price", "math", "AddTax",
        net="amount", rate="rate"),
    _op("remove_tax", "take the tax out of a price that already includes it", "math",
        "RemoveTax", gross="amount", rate="rate"),
    _op("discount", "the price after a percentage discount", "math", "Discount",
        price="amount", rate="rate"),
    _op("before_discount", "the original price before a discount was taken off", "math",
        "BeforeDiscount", final="amount", rate="rate"),
    _op("margin", "profit margin and markup from what it costs and what it sells for", "math",
        "Margin", cost="amount", price="amount"),
    _op("price_for_margin", "what to charge to reach a target margin on a cost", "math",
        "PriceForMargin", cost="amount", margin="rate"),
    _op("price_for_markup", "what to charge to add a markup on a cost", "math",
        "PriceForMarkup", cost="amount", markup="rate"),
    _op("change", "the percentage increase or decrease from an old figure to a new one", "math",
        "Change", old="amount", new="amount"),
    _op("break_even", "how many units must sell to cover fixed costs", "math", "BreakEven",
        fixed="amount", price="amount", unit_cost="amount"),
    _op("loan", "the monthly repayment on a loan or mortgage", "math", "Loan",
        principal="amount", rate="rate", months="count"),
    _op("compound", "what savings grow to with compound interest", "math", "Interest",
        principal="amount", rate="rate", years="count"),
    _op("add", "add two amounts together", "plain", "a + b", a="amount", b="amount"),
    _op("subtract", "what is left after taking one amount from another", "plain", "a - b",
        a="amount", b="amount"),
    _op("multiply", "the cost of several items at a price each", "plain", "a * b",
        a="amount", b="amount"),
    _op("divide", "split an amount equally between people or months", "plain", "a / b",
        a="amount", b="amount"),
    _op("older", "which of two people is older", "think", "_older", a="who", b="who"),
    _op("younger", "which of two people is younger", "think", "_older", "younger", a="who", b="who"),
    _op("age_gap", "the age difference between two people", "think", "_gap", a="who", b="who"),
    _op("age_at", "how old someone was when something happened", "think", "_age_at",
        who="who", event="event"),
    _op("between", "how much time passed between two events", "think", "_between",
        a="event", b="event"),
    _op("since", "how long ago something happened, or how long it has been", "think",
        "_since", event="event"),
    _op("until", "how long is left until something", "think", "_until", event="event"),
    _op("first", "which of two events came first", "think", "_first", a="event", b="event"),
))
