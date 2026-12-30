"""The math organ: a question becomes a typed problem, the problem becomes calculator calls.

    solve("add 21% VAT to 1200") -> Solved

A problem is a kind (tax, discount, margin, break-even, loan ...) with named quantities. Every
number in the question must be one of those quantities, or the organ does not answer. Each
figure in the reply comes from a calculator call over the named quantities, and the calls are
kept as the working. Money is rounded once, at the end.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction

from core_py.voice_lines import say
from organ.internal import compute, date_math, units

_NUMBER = re.compile(r"(?<![\w.])([£$€])?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(k\b|m\b)?(\s?%| percent)?",
                     re.IGNORECASE)


@dataclass(frozen=True)
class Num:
    value: Decimal
    start: int
    end: int
    percent: bool
    money: str  # currency sign written with it, or ""


@dataclass
class Solved:
    text: str
    status: str  # done | missing
    steps: list[str] = field(default_factory=list)
    problem: "Problem | None" = None


@dataclass(frozen=True)
class Problem:
    """A typed problem. Its fields are the named quantities, all Decimal."""

    money = ""

    def work(self, calc) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class PercentOf(Problem):
    rate: Decimal
    base: Decimal

    def work(self, calc):
        return say(None, "math.percent_of", rate=calc.n(self.rate), base=calc.n(self.base),
                   result=calc("base * rate / 100", base=self.base, rate=self.rate))


@dataclass(frozen=True)
class AddTax(Problem):
    net: Decimal
    rate: Decimal

    def work(self, calc):
        return say(None, "math.add_tax", tax=calc("net * rate / 100", net=self.net, rate=self.rate),
                   total=calc("net + net * rate / 100", net=self.net, rate=self.rate),
                   rate=calc.n(self.rate), net=calc.n(self.net))


@dataclass(frozen=True)
class RemoveTax(Problem):
    gross: Decimal
    rate: Decimal

    def work(self, calc):
        return say(None, "math.remove_tax",
                   net=calc("gross / (1 + rate / 100)", gross=self.gross, rate=self.rate),
                   tax=calc("gross - gross / (1 + rate / 100)", gross=self.gross, rate=self.rate),
                   rate=calc.n(self.rate), gross=calc.n(self.gross))


@dataclass(frozen=True)
class Discount(Problem):
    price: Decimal
    rate: Decimal

    def work(self, calc):
        return say(None, "math.discount",
                   final=calc("price - price * rate / 100", price=self.price, rate=self.rate),
                   saved=calc("price * rate / 100", price=self.price, rate=self.rate),
                   rate=calc.n(self.rate), price=calc.n(self.price))


@dataclass(frozen=True)
class BeforeDiscount(Problem):
    final: Decimal
    rate: Decimal

    def work(self, calc):
        return say(None, "math.before_discount", final=calc.n(self.final), rate=calc.n(self.rate),
                   price=calc("final / (1 - rate / 100)", final=self.final, rate=self.rate))


@dataclass(frozen=True)
class Margin(Problem):
    cost: Decimal
    price: Decimal

    def work(self, calc):
        have = {"cost": self.cost, "price": self.price}
        return say(None, "math.margin", profit=calc("price - cost", **have),
                   margin=calc.pct("(price - cost) / price * 100", **have),
                   markup=calc.pct("(price - cost) / cost * 100", **have))


@dataclass(frozen=True)
class PriceForMargin(Problem):
    cost: Decimal
    margin: Decimal

    def work(self, calc):
        have = {"cost": self.cost, "margin": self.margin}
        return say(None, "math.price_for_margin", margin=calc.n(self.margin), cost=calc.n(self.cost),
                   price=calc("cost / (1 - margin / 100)", **have))


@dataclass(frozen=True)
class PriceForMarkup(Problem):
    cost: Decimal
    markup: Decimal

    def work(self, calc):
        have = {"cost": self.cost, "markup": self.markup}
        return say(None, "math.price_for_markup", markup=calc.n(self.markup),
                   cost=calc.n(self.cost), price=calc("cost + cost * markup / 100", **have))


@dataclass(frozen=True)
class Change(Problem):
    old: Decimal
    new: Decimal

    def work(self, calc):
        have = {"old": self.old, "new": self.new}
        key = "math.increase" if self.new >= self.old else "math.decrease"
        return say(None, key, change=calc.pct("(new - old) / old * 100" if self.new >= self.old
                                              else "(old - new) / old * 100", **have),
                   old=calc.n(self.old), new=calc.n(self.new))


@dataclass(frozen=True)
class BreakEven(Problem):
    fixed: Decimal
    price: Decimal
    unit_cost: Decimal

    def work(self, calc):
        if self.price <= self.unit_cost:
            return say(None, "math.no_break_even")
        have = {"fixed": self.fixed, "price": self.price, "unit_cost": self.unit_cost}
        exact = calc.exact("fixed / (price - unit_cost)", **have)
        units = -(-exact.numerator // exact.denominator)  # whole units, rounded up
        calc.steps.append(f"{self.fixed:,} / ({self.price:,} - {self.unit_cost:,}) = {units:,}")
        return say(None, "math.break_even", units=f"{units:,}",
                   revenue=calc("units * price", units=Decimal(units), price=self.price))


@dataclass(frozen=True)
class Loan(Problem):
    principal: Decimal
    rate: Decimal  # yearly, percent
    months: Decimal

    def work(self, calc):
        payment = calc.annuity(self.principal, self.rate, self.months)
        total = payment * Fraction(self.months)
        return say(None, "math.loan", months=calc.n(self.months), payment=calc.money_text(payment),
                   total=calc.money_text(total),
                   interest=calc.money_text(total - Fraction(self.principal)))


@dataclass(frozen=True)
class Interest(Problem):
    principal: Decimal
    rate: Decimal
    years: Decimal
    compound: Decimal  # 1 compound yearly, 0 simple

    def work(self, calc):
        have = {"principal": self.principal, "rate": self.rate, "years": self.years}
        total = ("principal * (1 + rate / 100) ** years" if self.compound
                 else "principal + principal * rate * years / 100")
        key = "math.compound" if self.compound else "math.simple"
        return say(None, key, years=calc.n(self.years), total=calc(total, **have),
                   interest=calc(f"{total} - principal", **have))


@dataclass(frozen=True)
class Power(Problem):
    """base to a whole-number exponent. Only small exponents: the exact sum must stay short."""

    base: Decimal
    exponent: Decimal

    def work(self, calc):
        if self.exponent != self.exponent.to_integral_value() or not 0 <= self.exponent <= 200:
            raise _Refused("exponent")
        return say(None, "math.power", base=calc.n(self.base), exponent=f"{self.exponent:f}",
                   result=calc("base ** exponent", base=self.base, exponent=self.exponent))


class _Refused(Exception):
    pass


class _Calc:
    """The calculator tool, with each call recorded as a line of working."""

    def __init__(self, money: str) -> None:
        self.money, self.steps = money, []

    def exact(self, expression: str, **values: Decimal) -> Fraction:
        operands = [{"name": k, "kind": "number", "unit": "", "source": "question",
                     "value": int(v) if v == v.to_integral_value() else float(v)}
                    for k, v in values.items()]
        got = compute.evaluate(expression, operands)
        if got.status != "done":
            raise _Refused(got.reason)
        return Fraction(got.value["exact"])

    def _record(self, expression: str, values: dict, shown: str) -> str:
        filled = re.sub(r"[a-z_]+", lambda m: f"{values[m[0]]:,}" if m[0] in values else m[0],
                        expression)
        self.steps.append(f"{filled} = {shown}")
        return shown

    @staticmethod
    def _round(value: Fraction) -> str:
        d = (Decimal(value.numerator) / Decimal(value.denominator)).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP)
        return f"{d:,.0f}" if d == d.to_integral_value() else f"{d:,.2f}"

    def money_text(self, value: Fraction) -> str:
        return self.money + self._round(value)

    def annuity(self, principal: Decimal, rate: Decimal, months: Decimal) -> Fraction:
        """The level monthly payment. A 30-year power is too large for exact fractions, so
        this one sum is done in 40-digit decimals."""
        with localcontext() as ctx:
            ctx.prec = 40
            r = rate / 1200
            paid = principal * r / (1 - (1 + r) ** -months) if r else principal / months
        self.steps.append(f"{principal:,} * {rate}%/12 / (1 - (1 + {rate}%/12) ** -{months:f}) = "
                          f"{self.money_text(Fraction(paid))}")
        return Fraction(paid)

    def n(self, value: Decimal) -> str:
        return self._round(Fraction(value))

    def __call__(self, expression: str, **values: Decimal) -> str:
        return self._record(expression, values,
                            self.money + self._round(self.exact(expression, **values)))

    def pct(self, expression: str, **values: Decimal) -> str:
        return self._record(expression, values,
                            self._round(self.exact(expression, **values)) + "%")


# -- reading the question into a typed problem -----------------------------------
def _numbers(text: str) -> list[Num]:
    out = []
    for m in _NUMBER.finditer(text):
        value = Decimal(m[2].replace(",", "") + (m[3] or ""))
        value *= {"k": 1000, "m": 1_000_000}.get((m[4] or "").lower(), 1)
        out.append(Num(value, m.start(), m.end(), bool(m[5]), m[1] or ""))
    return out


def _after(text: str, numbers: list[Num], words: str) -> Num | None:
    """The plain number that follows one of `words` ("cost 40", "sell at 65")."""
    for found in re.finditer(rf"\b(?:{words})\b(?: (?:is|of|at|are|for|price|cost))*[ :=]*", text):
        for num in numbers:
            if num.start == found.end():
                return num
    return None


_POWER = re.compile(
    r"(?<![\w.])(?P<base>\d[\d,]*(?:\.\d+)?)\s*(?:(?:\^|\*\*)\s*(?P<e1>\d+)"
    r"|to the (?:power of |power )?(?P<e2>\d+)(?:st|nd|rd|th)?(?: power)?|(?P<word>squared|cubed))",
    re.IGNORECASE)


def _parse(text: str) -> tuple[Problem | None, str]:
    """(problem, "") or (None, what is missing) or (None, "") when this is not maths."""
    low = text.lower()
    numbers = _numbers(low)
    rates = [n for n in numbers if n.percent]
    plain = [n for n in numbers if not n.percent]
    has = lambda pattern: re.search(pattern, low) is not None
    used: list[Num] = []

    def take(cls, *nums, **extra):
        used.extend(n for n in nums if n is not None)
        return cls(*(n.value for n in nums), **extra), ""

    result: tuple[Problem | None, str] = (None, "")
    one_each = len(rates) == 1 and len(plain) == 1
    power = _POWER.search(low)
    if power:
        base = Decimal(power["base"].replace(",", ""))
        digits = power["e1"] or power["e2"]
        exponent = Decimal(digits or {"squared": 2, "cubed": 3}[power["word"].lower()])
        inside = [n for n in numbers if power.start() <= n.start < power.end()]
        if len(inside) == len(numbers):
            return Power(base, exponent), ""
    if has(r"\b(break[- ]?even)\b"):
        fixed = _after(low, plain, "fixed costs?|fixed")
        price = _after(low, plain, "selling price|price|sell(?:ing)?")
        unit = _after(low, plain, "unit cost|variable cost|cost per unit|each costs?")
        if not (fixed and price and unit):
            return None, say(None, "math.need_break_even")
        result = take(BreakEven, fixed, price, unit)
    elif has(r"\bloan\b|\bmortgage\b|\bmonthly (?:re)?payment\b"):
        term = re.search(r"(\d+)[- ]?(year|month)s?", low)
        length = term and next((n for n in plain if n.start == term.start(1)), None)
        principal = [n for n in plain if n is not length]
        if not (length and len(principal) == 1 and len(rates) == 1):
            return None, say(None, "math.need_loan")
        months = length.value * (12 if term[2] == "year" else 1)
        used.extend((principal[0], rates[0], length))
        result = Loan(principal[0].value, rates[0].value, months), ""
    elif has(r"\b(?:compound|simple) interest\b"):
        term = re.search(r"(\d+)[- ]?years?", low)
        length = term and next((n for n in plain if n.start == term.start(1)), None)
        principal = [n for n in plain if n is not length]
        if not (length and len(principal) == 1 and len(rates) == 1):
            return None, say(None, "math.need_interest")
        used.extend((principal[0], rates[0], length))
        result = Interest(principal[0].value, rates[0].value, length.value,
                          Decimal(int(has(r"\bcompound\b")))), ""
    elif one_each and has(r"\b(vat|iva|gst|sales tax|tax)\b"):
        inside = has(r"\b(remove|exclude|excluding|before|without|net of|included|including|inclusive|is in|in a)\b")
        result = take(RemoveTax if inside else AddTax, plain[0], rates[0])
    elif one_each and has(r"\b(discount|off)\b"):
        reverse = has(r"\b(original|before (?:the )?discount|full price|was it)\b")
        result = take(BeforeDiscount if reverse else Discount, plain[0], rates[0])
    elif has(r"\b(margin|mark[- ]?up)\b"):
        if one_each:
            cls = PriceForMargin if has(r"\bmargin\b") else PriceForMarkup
            result = take(cls, plain[0], rates[0])
        else:
            cost = _after(low, plain, "cost(?:s)?|buy(?:ing)?|bought|pay")
            price = _after(low, plain, "price|sell(?:ing)?|sold|charge")
            if cost and price:
                result = take(Margin, cost, price)
            elif numbers:
                return None, say(None, "math.need_margin")
    elif len(plain) == 2 and not rates and has(r"\b(?:percent(?:age)?|%) (?:change|increase|decrease|growth)\b|\bgrowth\b.*%"):
        result = take(Change, plain[0], plain[1])
    elif one_each and has(r"(?:%|percent) of\b|\bcommission on\b|\btip on\b"):
        result = take(PercentOf, rates[0], plain[0])
    if result[0] is not None and len(used) != len(numbers):
        return None, ""  # a number we did not understand: not a sum we can vouch for
    return result


# a message that asks for something to be saved is not a sum, whatever numbers it carries
_WRITES = re.compile(r"\s*(?:please )?(?:remind|remember|note|save)\b|\s*(?:please )?(?:create|add|log|record|"
                     r"new|send|set|change|update|schedule)\b.*\b(?:invoices?|expenses?|quotes?|orders?|tasks?|"
                     r"reminders?|contacts?|notes?|meetings?|subscriptions?|payments?|lists?)\b",
                     re.IGNORECASE | re.DOTALL)


def _follow(low: str, last: Problem | None) -> Problem | None:
    """"And what about 20 percent?" after a percent-of: the same base, the new rate."""
    numbers = _numbers(low)
    rates = [n for n in numbers if n.percent]
    if isinstance(last, PercentOf) and len(rates) == 1 and len(rates) == len(numbers) \
            and re.search(r"\b(what about|how about|and|now|same)\b", low):
        return PercentOf(rates[0].value, last.base)
    return None


_ROUND = re.compile(r"\bround(?:ed)?\s+(?:off\s+|up\s+|down\s+)?(-?[\d,]*\.?\d+)(?:\s+(up|down))?\s*(?:to\s+(?:the\s+)?(?:nearest\s+)?"
                    r"(?:(\d+)\s+(?:decimal|place|dp|digit)|(whole|integer|ten|hundred|thousand|\d+)))?")


def _rounded(low: str) -> Solved | None:
    """A number rounded to places or to the nearest ten, hundred, whole; halves go away from zero."""
    m = _ROUND.search(low)
    if m is None:
        return None
    way = "up" if "up" in (m[2] or m[0].split()[1]) else "down" if "down" in (m[2] or m[0].split()[1]) else ""
    value = Decimal(m[1].replace(",", ""))
    unit = Decimal(1).scaleb(-int(m[3])) if m[3] else Decimal(
        {"ten": 10, "hundred": 100, "thousand": 1000, "whole": 1, "integer": 1, None: 1}.get(m[4]) or int(m[4]))
    if not unit:
        return None
    mode = {"up": ROUND_CEILING, "down": ROUND_FLOOR, "": ROUND_HALF_UP}[way]
    out = (value / unit).quantize(Decimal(1), rounding=mode) * unit
    shown = f"{out:,f}"
    return Solved(shown, "done", [f"{m[1]} to the nearest {unit:f} = {shown}"])


def solve(text: str, last: Problem | None = None) -> Solved | None:
    """The worked answer, a named missing quantity, or None when this is not ours."""
    low = text.lower()
    if _WRITES.match(text):
        return None
    dated = date_math.solve(text)
    if dated is not None:
        answer, working = dated
        return Solved(f"{answer}\n\n" + "\n".join(working), "done", working)
    if (rounded := _rounded(low)) is not None:
        return rounded
    converted = units.convert(text)
    if converted is not None:
        status, answer, working = converted
        return Solved(f"{answer}\n\n{working}" if working else answer, status, working)
    if last is not None and isinstance(last, Margin) and not _numbers(low) \
            and re.search(r"\b(margin|mark[- ]?up|profit)\b.*\b(that|it)\b", low):
        problem, missing = last, ""
    elif _follow(low, last) is not None:
        problem, missing = _follow(low, last), ""
    else:
        problem, missing = _parse(text)
    if missing:
        return Solved(missing, "missing")
    if problem is None:
        return None
    money = next((n.money for n in _numbers(text) if n.money), "")
    calc = _Calc(money)
    try:
        answer = problem.work(calc)
    except _Refused:
        return Solved(say(None, "math.cannot"), "missing")
    working = "\n".join(calc.steps)
    return Solved(f"{answer}\n\n{working}" if working else answer, "done", calc.steps, problem)
