"""Numeric values of bound arguments: plain figures and magnitudes."""
import re


# ---------------------------------------------------------------------------
# numbers, money, percents
# ---------------------------------------------------------------------------

_MAGNITUDE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mm": 1e6,
              "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9,
              "trillion": 1e12}

_NUMBER_RE = re.compile(
    r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?")


def number_value(value):
    """A number a value states (int/float passthrough), or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    m = _NUMBER_RE.fullmatch(str(value).strip())
    if not m:
        return None
    raw = m.group(0).replace(",", "")
    num = float(raw)
    return int(num) if num.is_integer() else num


def _scaled_number(raw, suffix):
    num = number_value(raw)
    if num is None:
        return None
    mul = _MAGNITUDE.get(str(suffix or "").strip().lower())
    if not mul:
        return num
    val = num * mul
    return int(val) if float(val).is_integer() else val

