"""General English lexicons: units, field families, fraction words.

The binder stays domain-free: a unit word maps to the quantity it measures,
and a field name maps to the quantity it asks for.  Split out of
``organ/call_binder.py`` so a lexicon can be read without the binder.
"""
import re


# ---------------------------------------------------------------------------
# units
# ---------------------------------------------------------------------------

#: General English unit words grouped by the physical quantity they measure.
#: A field that asks for a time and a span that says "seconds" agree; a span
#: that says "Hz" does not, and that disagreement is worth more than a
#: positional tie-break.
UNIT_FAMILIES = {
    "time": {
        "s", "sec", "secs", "second", "seconds", "ms", "min", "mins",
        "minute", "minutes", "h", "hr", "hrs", "hour", "hours", "day",
        "days", "week", "weeks", "month", "months", "year", "years",
    },
    "frequency": {"hz", "hertz", "khz", "mhz", "ghz", "rpm"},
    "length": {
        "m", "meter", "meters", "metre", "metres", "km", "kilometer",
        "kilometers", "cm", "centimeter", "centimeters", "mm",
        "millimeter", "millimeters", "mi", "mile", "miles", "ft", "foot",
        "feet", "in", "inch", "inches", "yard", "yards", "nm",
    },
    "mass": {"kg", "g", "gram", "grams", "lb", "lbs", "pound", "pounds",
             "ton", "tons", "mg", "ounce", "ounces"},
    "temperature": {"c", "celsius", "f", "fahrenheit", "k", "kelvin",
                    "degree", "degrees"},
    "magnetic": {"tesla", "gauss", "t", "mt"},
    "voltage": {"v", "volt", "volts", "mv", "kv"},
    "current": {"a", "amp", "amps", "ampere", "amperes", "ma"},
    "resistance": {"ohm", "ohms", "kohm", "mohm"},
    "power": {"w", "watt", "watts", "kw", "mw"},
    "energy": {"j", "joule", "joules", "kj", "cal", "calorie",
               "calories", "kwh"},
    "pressure": {"pa", "pascal", "kpa", "bar", "atm", "psi"},
    "speed": {"mph", "kph", "km/h", "m/s"},
    "angle": {"radian", "radians", "rad", "degree", "degrees"},
    "percent": {"%", "percent", "pct"},
    "money": {"$", "dollar", "dollars", "usd", "eur", "euro", "euros",
              "£", "€", "yen", "rupees", "inr"},
    "volume": {"l", "liter", "liters", "ml", "gallon", "gallons"},
    "data": {"b", "kb", "mb", "gb", "tb", "byte", "bytes"},
}

_UNIT_OF_WORD = {}
for _family, _words in UNIT_FAMILIES.items():
    for _w in _words:
        _UNIT_OF_WORD.setdefault(_w.lower(), _family)
del _family, _words, _w

#: Field-name/anchor words that ask for one quantity.  ``rate`` is left out
#: on purpose: an interest rate is a fraction, not a frequency.
_FIELD_FAMILY_WORDS = {
    "time": {"time", "duration", "wait", "timeout", "delay", "interval",
             "age", "period", "elapsed", "seconds", "minutes", "hours",
             "days", "weeks", "months", "years", "year"},
    "frequency": {"frequency", "freq", "hertz", "hz"},
    "length": {"distance", "length", "radius", "height", "width", "depth",
               "size", "altitude", "elevation", "area"},
    "mass": {"weight", "mass"},
    "temperature": {"temperature", "temp"},
    "magnetic": {"magnetic", "field", "flux"},
    "voltage": {"voltage", "potential"},
    "current": {"current", "amperage"},
    "power": {"power", "wattage"},
    "energy": {"energy", "work"},
    "pressure": {"pressure"},
    "speed": {"speed", "velocity"},
    "angle": {"angle", "rotation", "theta"},
    "percent": {"percent", "percentage", "probability", "confidence",
                "ratio", "fraction", "rate", "level"},
    "money": {"price", "cost", "amount", "budget", "fee", "total", "money",
              "payment", "salary", "spent", "revenue", "income", "capital",
              "gain", "loss", "investment"},
    "volume": {"volume", "capacity"},
    "data": {"bytes", "size_kb"},
}

#: Words that mean the argument holds a bare fraction (0.95), not a percent
#: figure (95): a probability or a rate is written as a percentage but stored
#: as a fraction.
_FRACTION_WORDS = {"probability", "confidence", "ratio", "fraction",
                   "percentage", "percent", "p_value", "significance",
                   "alpha"}


def unit_family(word):
    """The quantity a unit word measures, or None."""
    w = str(word or "").strip().lower().rstrip(".")
    if not w:
        return None
    if w in _UNIT_OF_WORD:
        return _UNIT_OF_WORD[w]
    # a plural or a degree sign is the same unit
    if w.endswith("s") and w[:-1] in _UNIT_OF_WORD:
        return _UNIT_OF_WORD[w[:-1]]
    if w in ("°", "º"):
        return "angle"
    return None


def field_family(field, anchor=""):
    """The quantity a field's own name (or anchor) asks for, or None."""
    words = set(re.findall(r"[a-z]+", (str(field) + " " +
                                      str(anchor)).lower().replace("_", " ")))
    for family, cues in _FIELD_FAMILY_WORDS.items():
        if words & cues:
            return family
    return None


def wants_fraction(field, anchor=""):
    words = set(re.findall(r"[a-z]+", (str(field) + " " +
                                      str(anchor)).lower().replace("_", " ")))
    return bool(words & _FRACTION_WORDS)


def measure_system(meta):
    """Whether a ``unit`` argument names a measurement system, not a unit.

    A BMI call's ``unit`` is "metric" or "imperial"; the "cm" beside the
    height is the height's unit, not this argument's value.
    """
    desc = str((meta or {}).get("description") or "").lower()
    return bool(re.search(r"\bsystem\b|metric|imperial", desc))
