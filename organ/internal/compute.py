"""M1 calculator: exact arithmetic and date arithmetic over typed, sourced operands.

The expression is parsed with `ast` and walked by hand. Only numbers, names bound to operands,
+ - * / ** and unary + - are accepted. Nothing is passed to eval.

Operands carry a kind ("number" or "date"), a unit ("" means dimensionless) and a source
reference. The source is copied into the evidence record, so every result says where its
inputs came from. Mixed units refuse. Dates support date - date (days), date +/- day count,
and nothing else.
"""

from __future__ import annotations

import ast
import datetime
import keyword
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from core_py import attest
from organ.graph.errors import SchemaError
from organ.graph.executor import Operation, OrganResult
from organ.graph.schema import validate

PRODUCER = "organ.internal.compute"
OPERATION = "M1_calculate"
MAX_EXPRESSION_CHARS = 400
MAX_NODES = 120
MAX_OPERANDS = 32
MAX_EXPONENT = 64
MAX_BITS = 4096  # numerator + denominator bit length of any intermediate value
_UNIT = re.compile(r"^[A-Za-z]{1,16}$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load,
                  ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub)

PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "expression": {
            "type": "string",
            "description": "Arithmetic over operand names, e.g. '(price - discount) * qty'.",
        },
        "operands": {
            "type": "array",
            "description": "Every name used in the expression, with its typed value and source.",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "kind": {"type": "string", "enum": ["number", "date"]},
                    "value": {},
                    "unit": {"type": "string", "description": "Letters only; '' is none."},
                    "source": {"type": "string", "description": "Evidence id or span reference."},
                },
                "required": ["name", "kind", "value", "unit", "source"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["expression", "operands"],
    "additionalProperties": False,
}


class _Refusal(Exception):
    """Internal: stops evaluation with a status and a closed reason code."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


@dataclass(frozen=True)
class _Q:
    """A typed quantity during evaluation. kind is 'number' (Fraction) or 'date'."""

    kind: str
    value: Any
    unit: str


@dataclass(frozen=True)
class _Operand:
    name: str
    quantity: _Q
    source: str


def _sized(value: Fraction) -> Fraction:
    if value.numerator.bit_length() + value.denominator.bit_length() > MAX_BITS:
        raise _Refusal("failed", "result_too_large")
    return value


def _number(value: object, name: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _Refusal("failed", "wrong_type")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _Refusal("failed", "non_finite_value")
        return _sized(Fraction(repr(value)))
    return _sized(Fraction(value))


def _parse_operands(operands: object) -> dict[str, _Operand]:
    if not isinstance(operands, list):
        raise _Refusal("failed", "wrong_type")
    if len(operands) > MAX_OPERANDS:
        raise _Refusal("failed", "too_many_operands")
    found: dict[str, _Operand] = {}
    for item in operands:
        if not isinstance(item, dict):
            raise _Refusal("failed", "wrong_type")
        name, kind, unit = item.get("name"), item.get("kind"), item.get("unit")
        source, value = item.get("source"), item.get("value")
        if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
            raise _Refusal("failed", "invalid_operand_name")
        if name in found:
            raise _Refusal("failed", "duplicate_operand")
        if not isinstance(unit, str) or (unit != "" and not _UNIT.match(unit)):
            raise _Refusal("failed", "invalid_unit")
        if not isinstance(source, str) or not source.strip():
            raise _Refusal("failed", "empty_source")
        if kind == "number":
            quantity = _Q("number", _number(value, name), unit)
        elif kind == "date":
            if not isinstance(value, str) or not _ISO_DATE.match(value):
                raise _Refusal("failed", "invalid_date")
            try:
                day = datetime.date.fromisoformat(value)
            except ValueError as exc:
                raise _Refusal("failed", "invalid_date") from exc
            if unit != "":
                raise _Refusal("failed", "unsupported_date_unit")
            quantity = _Q("date", day, "")
        else:
            raise _Refusal("failed", "unknown_kind")
        found[name] = _Operand(name, quantity, source)
    return found


def _check_tree(tree: ast.AST) -> None:
    count = 0
    for node in ast.walk(tree):
        count += 1
        if not isinstance(node, _ALLOWED_NODES):
            raise _Refusal("failed", "unsupported_syntax")
        if isinstance(node, ast.Constant) and (
                isinstance(node.value, bool) or not isinstance(node.value, (int, float))):
            raise _Refusal("failed", "unsupported_literal")
    if count > MAX_NODES:
        raise _Refusal("failed", "expression_too_complex")


def _add_days(day: datetime.date, count: Fraction) -> datetime.date:
    if count.denominator != 1:
        raise _Refusal("failed", "fractional_days")
    try:
        return day + datetime.timedelta(days=int(count))
    except OverflowError as exc:
        raise _Refusal("failed", "date_out_of_range") from exc


def _day_count(quantity: _Q) -> Fraction:
    """A date offset must be a number of days. A bare number is ambiguous, not assumed."""
    if quantity.unit == "":
        raise _Refusal("ambiguous", "unit_required")
    if quantity.unit != "day":
        raise _Refusal("failed", "unsupported_date_unit")
    return quantity.value


def _date_binop(op: ast.AST, left: _Q, right: _Q) -> _Q:
    """date - date gives days; date +/- day count gives a date. Everything else refuses."""
    if isinstance(op, ast.Sub) and left.kind == "date" and right.kind == "date":
        return _Q("number", Fraction((left.value - right.value).days), "day")
    if isinstance(op, ast.Add):
        if left.kind == "date" and right.kind == "number":
            return _Q("date", _add_days(left.value, _day_count(right)), "")
        if left.kind == "number" and right.kind == "date":
            return _Q("date", _add_days(right.value, _day_count(left)), "")
    if isinstance(op, ast.Sub) and left.kind == "date" and right.kind == "number":
        return _Q("date", _add_days(left.value, -_day_count(right)), "")
    raise _Refusal("failed", "unsupported_date_operation")


def _binop(op: ast.AST, left: _Q, right: _Q) -> _Q:
    if left.kind == "date" or right.kind == "date":
        return _date_binop(op, left, right)
    lv, rv = left.value, right.value
    if isinstance(op, (ast.Add, ast.Sub)):
        if left.unit != right.unit:
            raise _Refusal("failed", "mixed_units")
        result = lv + rv if isinstance(op, ast.Add) else lv - rv
        return _Q("number", _sized(result), left.unit)
    if isinstance(op, ast.Mult):
        if left.unit and right.unit:
            raise _Refusal("failed", "unit_combination_unsupported")
        return _Q("number", _sized(lv * rv), left.unit or right.unit)
    if isinstance(op, ast.Div):
        if rv == 0:
            raise _Refusal("failed", "division_by_zero")
        if left.unit == right.unit:
            unit = ""
        elif right.unit == "":
            unit = left.unit
        elif left.unit == "":
            raise _Refusal("failed", "unit_combination_unsupported")
        else:
            raise _Refusal("failed", "mixed_units")
        return _Q("number", _sized(lv / rv), unit)
    # ast.Pow: the exponent must be a dimensionless integer and the base must be dimensionless
    if right.unit != "" or rv.denominator != 1 or abs(rv) > MAX_EXPONENT:
        raise _Refusal("failed", "invalid_exponent")
    if left.unit != "":
        raise _Refusal("failed", "unit_combination_unsupported")
    exponent = int(rv)
    if lv == 0 and exponent < 0:
        raise _Refusal("failed", "division_by_zero")
    bits = (lv.numerator.bit_length() + lv.denominator.bit_length()) * abs(exponent)
    if bits > MAX_BITS:
        raise _Refusal("failed", "result_too_large")
    return _Q("number", _sized(lv ** exponent), "")


def _eval(node: ast.AST, env: dict[str, _Operand], used: set[str]) -> _Q:
    if isinstance(node, ast.Constant):
        return _Q("number", _number(node.value, "literal"), "")
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise _Refusal("missing", "unknown_operand")
        used.add(node.id)
        return env[node.id].quantity
    if isinstance(node, ast.UnaryOp):
        operand = _eval(node.operand, env, used)
        if operand.kind != "number":
            raise _Refusal("failed", "unsupported_date_operation")
        value = -operand.value if isinstance(node.op, ast.USub) else operand.value
        return _Q("number", value, operand.unit)
    if isinstance(node, ast.BinOp):
        left = _eval(node.left, env, used)
        right = _eval(node.right, env, used)
        return _binop(node.op, left, right)
    raise _Refusal("failed", "unsupported_syntax")  # pragma: no cover - checked earlier


FORMULA = ("1", "12", "100")        # a whole, the months of a year, a percentage


def _steps(node: ast.AST, env: dict[str, _Operand]) -> tuple[str, ...]:
    """The same expression for the ledger, with each part of it on record: numbers as they were
    read, then the sign. Only the figures of FORMULA are the program's own."""
    if isinstance(node, ast.Constant):
        held = attest.spelled(node.value)
        return (attest.read("table", held),) if held in FORMULA else attest.steps_to(Fraction(str(node.value)))
    if isinstance(node, ast.Name):
        value = env[node.id].quantity.value
        return attest.steps_to(value) if isinstance(value, Fraction) else ()
    if isinstance(node, ast.UnaryOp):
        inner = _steps(node.operand, env)
        out = (attest.read("table", "0"), *inner, "-") if inner and isinstance(node.op, ast.USub) else inner
    else:
        left, right = _steps(node.left, env), _steps(node.right, env)
        if not left or not right:
            return ()
        sign = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}.get(type(node.op))
        if sign:
            out = (*left, *right, sign)
        else:                       # a power, as the multiplications it is
            times = int(_eval(node.right, env, set()).value)
            if times < 1:
                return ()
            out = left + (*left, "*") * (times - 1)
    if out:
        attest.work(out)
    return out


def _json_number(value: Fraction) -> int | float:
    if value.denominator == 1 and abs(value.numerator) < 2 ** 53:
        return int(value.numerator)
    try:
        return float(value)
    except OverflowError as exc:
        raise _Refusal("failed", "result_out_of_float_range") from exc


def _exact(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def evaluate(expression: object, operands: object) -> OrganResult:
    """Evaluate `expression` over `operands`. Never raises for bad input; returns a result."""
    try:
        return _evaluate(expression, operands)
    except _Refusal as refusal:
        return OrganResult(status=refusal.status, reason=refusal.reason)


def _evaluate(expression: object, operands: object) -> OrganResult:
    if not isinstance(expression, str):
        raise _Refusal("failed", "wrong_type")
    text = expression.strip()
    if not text:
        raise _Refusal("failed", "empty_expression")
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise _Refusal("failed", "expression_too_long")
    if "\x00" in expression:
        raise _Refusal("failed", "invalid_expression")
    env = _parse_operands(operands)
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        raise _Refusal("failed", "syntax_error") from None
    except RecursionError:
        raise _Refusal("failed", "expression_too_complex") from None
    _check_tree(tree)
    used: set[str] = set()
    result = _eval(tree.body, env, used)
    if attest.ledger() is not None and result.kind == "number":
        _steps(tree.body, env)
    source = {
        "expression": text,
        "operands": {name: {"source": env[name].source, "kind": env[name].quantity.kind,
                            "unit": env[name].quantity.unit} for name in sorted(used)},
    }
    if result.kind == "date":
        value = {"kind": "date", "value": result.value.isoformat(), "unit": ""}
        return OrganResult(status="done", value=value, evidence=(("text", value, source),))
    value = {"kind": "number", "value": _json_number(result.value),
             "exact": _exact(result.value), "unit": result.unit}
    return OrganResult(status="done", value=value, evidence=(("number", value, source),))


def _invoke(args: dict[str, Any]) -> OrganResult:
    try:
        validate(args, PARAMETERS)
    except SchemaError as exc:
        return OrganResult(status="failed", reason=exc.reason)
    return evaluate(args["expression"], args["operands"])


def calculator_operations() -> tuple[Operation, ...]:
    """Return the M1 operation for the executor catalogue. Read-only, no side effects."""
    return (Operation(name=OPERATION, parameters=PARAMETERS, access="read", invoke=_invoke,
                      producer=PRODUCER),)
