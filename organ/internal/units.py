"""Unit conversion, by table. Deterministic: no model picks the units or the factor.

A question converts when it has one number and exactly two unit words of the same measure
("how many ounces are in 2 cups", "212 F to C", "26 miles in km"). The number's own unit is the
source; the other is the target. Temperatures are affine, so they go through Celsius.
Short symbols ("c", "f", "l", "m") count only right after the number or after in/to/into.
"""
from __future__ import annotations

import re
from decimal import Decimal, localcontext
from fractions import Fraction

from core_py import attest
from core_py.voice_lines import say

# unit -> (measure, factor to the measure's base unit). Temperatures are not here.
_LINEAR = {
    "mm": ("length", Fraction(1, 1000)), "cm": ("length", Fraction(1, 100)),
    "m": ("length", Fraction(1)), "km": ("length", Fraction(1000)),
    "in": ("length", Fraction("0.0254")), "ft": ("length", Fraction("0.3048")),
    "yd": ("length", Fraction("0.9144")), "mi": ("length", Fraction("1609.344")),
    "mg": ("mass", Fraction(1, 1000)), "g": ("mass", Fraction(1)), "kg": ("mass", Fraction(1000)),
    "tonne": ("mass", Fraction(1000000)), "oz": ("mass", Fraction("28.349523125")),
    "lb": ("mass", Fraction("453.59237")),
    "ml": ("volume", Fraction(1)), "l": ("volume", Fraction(1000)),
    "tsp": ("volume", Fraction("4.92892159375")), "tbsp": ("volume", Fraction("14.78676478125")),
    "floz": ("volume", Fraction("29.5735295625")), "cup": ("volume", Fraction("236.5882365")),
    "pint": ("volume", Fraction("473.176473")), "quart": ("volume", Fraction("946.352946")),
    "gal": ("volume", Fraction("3785.411784")),
    "s": ("time", Fraction(1)), "min": ("time", Fraction(60)), "h": ("time", Fraction(3600)),
    "day": ("time", Fraction(86400)), "week": ("time", Fraction(604800)),
    "mps": ("speed", Fraction(1)), "kmh": ("speed", Fraction(1000, 3600)),
    "mph": ("speed", Fraction(1609344, 3600000)), "knot": ("speed", Fraction(1852, 3600)),
}
_ALIASES = {  # word forms -> unit; longest forms are tried first
    "millimeter|millimetre|mm": "mm", "centimeter|centimetre|cm": "cm",
    "kilometer|kilometre|kilometers|km": "km", "meters per second|metres per second|m/s|mps": "mps",
    "meter|metre|m": "m", "inches|inch|in\\.": "in", "feet|foot|ft": "ft", "yards?|yd": "yd",
    "miles? per hour|mph": "mph", "kilometers per hour|kilometres per hour|kilometers an hour|"
    "km/h|kmh|kph": "kmh", "knots?|kn": "knot", "miles?|mi": "mi",
    "milligrams?|milligrammes?|mg": "mg", "kilograms?|kilogrammes?|kilos?|kg": "kg",
    "grams?|grammes?|g": "g", "metric tons?|tonnes?": "tonne", "ounces?|oz": "oz",
    "pounds?|lbs?|lb": "lb",
    "milliliters?|millilitres?|ml": "ml", "liters?|litres?|l": "l",
    "teaspoons?|tsp": "tsp", "tablespoons?|tbsp": "tbsp", "fluid ounces?|fl oz|floz": "floz",
    "cups?": "cup", "pints?": "pint", "quarts?": "quart", "gallons?|gal": "gal",
    "seconds?|secs?|s": "s", "minutes?|mins?": "min",
    "hours?|hrs?|h": "h", "days?": "day", "weeks?": "week",
    "celsius|centigrade|c": "c", "fahrenheit|f": "f", "kelvin|k": "k",
}
SHORT = {"m", "g", "l", "s", "h", "c", "f", "k", "in", "mm", "cm", "km", "kg", "mg", "ml", "ft",
         "yd", "oz", "lb", "mi", "min", "tsp", "tbsp", "gal", "kn"}
_NAME = {"c": "Celsius", "f": "Fahrenheit", "k": "Kelvin", "kmh": "km/h", "mps": "m/s",
         "floz": "fl oz", "knot": "knots", "day": "days", "week": "weeks", "h": "hours",
         "s": "seconds", "min": "minutes", "tonne": "tonnes", "cup": "cups", "pint": "pints",
         "quart": "quarts", "gal": "gallons", "tsp": "tsp", "tbsp": "tbsp"}
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\w%])")
_CONTEXT = re.compile(r"(?:\bin|\bto|\binto|\bis|\bare|\bof)\s*$|\d\s*°?\s*$", re.IGNORECASE)
_WORDS = sorted(((alt, unit) for key, unit in _ALIASES.items() for alt in key.split("|")),
                key=lambda pair: -len(pair[0]))
_MENTION = re.compile(r"(?<![\w/])(?:°\s?)?(" + "|".join(a for a, _ in _WORDS) + r")(?![\w/])",
                      re.IGNORECASE)


def _unit_of(word: str) -> str:
    lower = word.lower().replace("°", "").strip()
    for alt, unit in _WORDS:
        if re.fullmatch(alt, lower, re.IGNORECASE):
            return unit
    return ""


def _mentions(text: str) -> list[tuple[int, int, str]]:
    found = []
    for m in _MENTION.finditer(text):
        unit = _unit_of(m[1])
        if not unit:
            continue
        if m[1].lower() in SHORT or len(m[1]) <= 2:
            before = text[:m.start()]
            if not _CONTEXT.search(before):
                continue
        found.append((m.start(), m.end(), unit))
    return found


def _measure(unit: str) -> str:
    if unit in ("c", "f", "k"):
        return "temperature"
    return _LINEAR[unit][0]


def _decimal(value: Fraction) -> str:
    with localcontext() as ctx:
        ctx.prec = 40
        d = Decimal(value.numerator) / Decimal(value.denominator)
    places = 4 if not d or abs(d) >= 1 else 3 - d.adjusted()       # a small result keeps four figures: 1 mm is not 0 km
    return f"{d:,.{places}f}".rstrip("0").rstrip(".") if places else f"{d:,.0f}"


def _kelvin_to(unit: str, kelvin: Fraction) -> Fraction:
    if unit == "c":
        return kelvin - Fraction("273.15")
    if unit == "f":
        return (kelvin - Fraction("273.15")) * Fraction(9, 5) + 32
    return kelvin


def _to_kelvin(unit: str, value: Fraction) -> Fraction:
    if unit == "c":
        return value + Fraction("273.15")
    if unit == "f":
        return (value - 32) * Fraction(5, 9) + Fraction("273.15")
    return value


def convert(text: str) -> tuple[str, str, list[str]] | None:
    """(status, answer, working) for a conversion question, or None when this is not one."""
    if re.search(r"[$€£%]", text):
        return None
    numbers = list(_NUMBER.finditer(text))
    if len(numbers) != 1:
        return None
    mentions = _mentions(text)
    if len(mentions) != 2:
        return None
    number = numbers[0]
    raw = number.group(1).replace(",", "") + (number.group(2) or "")
    value = Fraction(raw)
    after = [m for m in mentions if m[0] >= number.end()]
    source = after[0] if after else mentions[-1]
    target = mentions[1] if source is mentions[0] else mentions[0]
    src, dst = source[2], target[2]
    if {_measure(src), _measure(dst)} == {"volume", _measure("oz")}:   # ounces of a volume are fluid
        src, dst = ("floz" if u == "oz" else u for u in (src, dst))
    if _measure(src) != _measure(dst):
        return ("missing", say(None, "units.cannot", from_unit=_label(src), to_unit=_label(dst)), [])
    amount = raw.rstrip("0").rstrip(".") if "." in raw else raw
    if _measure(src) == "temperature":
        if src == "k" and dst == "k":
            return None
        result = _kelvin_to(dst, _to_kelvin(src, value))
        working = [f"{amount} {src.upper()} to Kelvin, then to {dst.upper()} = {_decimal(result)}"]
    else:
        factor = _LINEAR[src][1] / _LINEAR[dst][1]
        result = value * factor
        parts = [attest.spelled(value), *(attest.read("table", attest.spelled(_LINEAR[u][1])) for u in (src, dst))]
        attest.work((parts[1], parts[2], "/"))
        attest.work((parts[2], parts[1], "/"))
        attest.work((parts[0], parts[1], "*", parts[2], "/"))
        by = f"* {_decimal(factor)}" if factor >= 1 else f"/ {_decimal(1 / factor)}"      # never "473176473/2000000"
        working = [f"{amount} {by} = {_decimal(result)}"]
    attest.read("table", [_label(src), _label(dst)])
    answer = say(None, "units.result", amount=amount, from_unit=_label(src),
                 value=_decimal(result), to_unit=_label(dst))
    return ("done", answer, working)


def _label(unit: str) -> str:
    return _NAME.get(unit, unit)
