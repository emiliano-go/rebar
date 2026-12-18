"""Currency conversion: a dated rate table, its grammar, and the tool.

Rates are bundled with the engine instead of fetched, so an answer is the
same offline and online, and every answer names the rate and the day it is
from. A currency the table does not hold is refused by name: a guessed rate
is a wrong number wearing a confident face.
"""
import re

from core_py.shared import BUILTIN_SPECS

RATE_SOURCE = "bundled static reference rates"
RATE_DATE = "2026-12-01"

# One unit of each currency in USD. These are indicative reference rates for
# the bundled table's date, not a live quote: the answer says so every time.
USD_VALUE = {
    "USD": 1.0, "EUR": 1.08, "GBP": 1.27, "JPY": 0.0064, "CHF": 1.12,
    "CAD": 0.73, "AUD": 0.66, "NZD": 0.60, "CNY": 0.14, "INR": 0.012,
    "BRL": 0.18, "MXN": 0.050, "ARS": 0.0010, "UYU": 0.025, "CLP": 0.0010,
    "COP": 0.00023, "PEN": 0.27, "NOK": 0.093, "SEK": 0.095, "DKK": 0.145,
    "PLN": 0.25, "CZK": 0.043, "TRY": 0.029, "KRW": 0.00068, "SGD": 0.74,
    "HKD": 0.128, "ZAR": 0.054, "AED": 0.272, "ILS": 0.27, "THB": 0.028,
    "PHP": 0.017, "IDR": 0.000062, "MYR": 0.22, "RUB": 0.011,
    "SAR": 0.267, "QAR": 0.275, "EGP": 0.020, "NGN": 0.00065,
    "KES": 0.0077,
}

# Spoken names and symbols map onto the codes. Every code is also its own
# name in lower case, so "usd" and "USD" need no entry here.
_NAMES = {
    "dollar": "USD", "dollars": "USD", "buck": "USD", "bucks": "USD",
    "greenback": "USD", "greenbacks": "USD",
    "euro": "EUR", "euros": "EUR",
    "pound": "GBP", "pounds": "GBP", "sterling": "GBP",
    "yen": "JPY", "franc": "CHF", "francs": "CHF",
    "canadian dollar": "CAD", "canadian dollars": "CAD",
    "australian dollar": "AUD", "australian dollars": "AUD",
    "new zealand dollar": "NZD", "new zealand dollars": "NZD",
    "yuan": "CNY", "renminbi": "CNY",
    "rupee": "INR", "rupees": "INR",
    "real": "BRL", "reais": "BRL", "reals": "BRL",
    "peso": "MXN", "pesos": "MXN",
    "mexican peso": "MXN", "mexican pesos": "MXN",
    "uruguayan peso": "UYU", "uruguayan pesos": "UYU",
    "argentine peso": "ARS", "argentine pesos": "ARS",
    "chilean peso": "CLP", "chilean pesos": "CLP",
    "won": "KRW", "lira": "TRY", "zloty": "PLN", "zlotys": "PLN",
    "krona": "SEK", "kronor": "SEK", "krone": "NOK", "kroner": "NOK",
    "dirham": "AED", "dirhams": "AED", "rand": "ZAR",
    "singapore dollar": "SGD", "singapore dollars": "SGD",
    "swiss franc": "CHF", "swiss francs": "CHF",
    "hong kong dollar": "HKD", "hong kong dollars": "HKD",
}
_SYMBOLS = {"$": "USD", "\u20ac": "EUR", "\u00a3": "GBP", "\u00a5": "JPY",
            "\u20b9": "INR", "\u20a9": "KRW", "\u20ba": "TRY",
            "\u20bd": "RUB"}
_NAMES.update({code.lower(): code for code in USD_VALUE})

_TOKEN_RE = re.compile(r"[A-Za-z$\u20ac\u00a3\u00a5\u20b9\u20a9\u20ba\u20bd]+")
_TARGET_SPLIT_RE = re.compile(r"\s*(?:,|;|\band\b|&|\+)\s*", re.I)
_SYM = r"$\u20ac\u00a3\u00a5\u20b9\u20a9\u20ba\u20bd"
_CONVERT_RE = re.compile(
    r"(?:\b(?:convert|exchange|change)\b\s+)?"
    r"(?:\bhow\s+much\s+(?:is|are)\b\s+)?"
    r"(?:\bwhat(?:'s|\s+is)\b\s+)?"
    r"(?P<pre>[" + _SYM + r"])?\s*"
    r"(?P<amt>\d[\d.,]*)\s*"
    r"(?P<src>[A-Za-z" + _SYM + r"]{1,12}(?:\s+[A-Za-z]+){0,3})?\s+"
    r"(?:in|to|into|as)\s+(?P<tgts>.+?)\s*[?.!]*$", re.I)
_EXPLICIT_RE = re.compile(r"\b(?:convert|exchange|change)\b", re.I)


def currency_code(token):
    """A currency code for a spoken name, symbol or code, else None."""
    t = str(token or "").strip().lower().strip(".,;:!?'\"")
    if not t:
        return None
    if t in _NAMES:
        return _NAMES[t]
    if t in _SYMBOLS:
        return _SYMBOLS[t]
    up = t.upper()
    return up if up in USD_VALUE else None


def _find_currency(text):
    """The first currency named in a phrase, and the phrase if none."""
    for tok in _TOKEN_RE.findall(text or ""):
        code = currency_code(tok)
        if code:
            return code
    return None


def _amount(raw):
    """'1,250.50' -> 1250.5; '1.250,50' -> 1250.5; '250' -> 250.0."""
    s = str(raw).replace(" ", "")
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        head, _sep, tail = s.rpartition(",")
        s = (head + tail) if len(tail) == 3 and head else s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def parse_conversion(text):
    """-> {amount, source, source_text, targets, unknown} or None.

    The amount is required, so "average sales in USD" is not a conversion.
    When the sentence does not open like a conversion, an unrecognised
    currency word means it was never a conversion at all (None); when it
    does ("convert ...", "how much is ..."), the unknown word is kept so the
    answer can refuse it by name.
    """
    m = _CONVERT_RE.search(text or "")
    if not m:
        return None
    amount = _amount(m.group("amt"))
    if amount is None:
        return None
    pre = m.group("pre") or ""
    source_text = (m.group("src") or "").strip()
    source = _find_currency(source_text)
    if source is None and pre in _SYMBOLS:
        source = _SYMBOLS[pre]      # "$100 to EUR": the symbol names it
        source_text = source_text or pre
    targets, unknown = [], []
    for chunk in _TARGET_SPLIT_RE.split(m.group("tgts")):
        chunk = chunk.strip(" .?!")
        if not chunk:
            continue
        code = _find_currency(chunk)
        if code:
            if code not in targets:
                targets.append(code)
        else:
            unknown.append(chunk)
    explicit = bool(_EXPLICIT_RE.search(text or "")
                    or re.search(r"\bhow\s+much\s+is\b", text or "", re.I)
                    or re.search(r"\bwhat(?:'s|\s+is)\b", text or "", re.I))
    if source is None and not explicit:
        return None
    if not targets and not unknown and not explicit:
        return None
    return {"amount": amount, "source": source,
            "source_text": source_text,
            "targets": targets, "unknown": unknown}


def convert_amount(amount, source, target):
    """-> (converted, rate) or None when either currency has no rate."""
    try:
        amount = float(amount)
    except (TypeError, ValueError):
        return None
    a = USD_VALUE.get((source or "").upper())
    b = USD_VALUE.get((target or "").upper())
    if a is None or b is None:
        return None
    rate = a / b
    return amount * rate, rate


def _rate_value(rate):
    if rate >= 1:
        return "{:,.4f}".format(rate)
    if rate >= 0.01:
        return "{:.4f}".format(rate)
    return "{:.6f}".format(rate)


def rate_text(source, target, rate):
    """'1 EUR = 1.0800 USD' - the rate behind one converted figure."""
    return "1 %s = %s %s" % (source, _rate_value(rate), target)


def _money(amount):
    return "{:,.2f}".format(amount)


def _rate_note():
    return ("Rates: %s, dated %s (indicative, not a live quote)."
            % (RATE_SOURCE, RATE_DATE))


def conversion(text):
    """The natural-language conversion as a tool result, or None."""
    got = parse_conversion(text)
    if got is None:
        return None
    amount, source = got["amount"], got["source"]
    targets, unknown = got["targets"], got["unknown"]
    if source is None:
        if not got["source_text"]:
            detail = ("I can't tell which currency %s is in - name it, "
                      "e.g. 'convert 100 USD to EUR'." % _money(amount))
        else:
            detail = ("I don't have a rate for '%s', so I can't convert "
                      "%s. Known currencies: %s."
                      % (got["source_text"], _money(amount),
                         ", ".join(sorted(USD_VALUE))))
        return {"status": "abstain", "reason": "no_rate", "tool": "currency",
                "action": "query", "detail": detail}
    if unknown:
        known = ", ".join(sorted(USD_VALUE))
        return {"status": "abstain", "reason": "no_rate", "tool": "currency",
                "action": "query",
                "detail": "I don't have a rate for %s, so I can't convert "
                          "%s %s to %s. Known currencies: %s."
                          % (", ".join("'%s'" % u for u in unknown),
                             _money(amount), source,
                             " or ".join(unknown), known)}
    converted = []
    for target in targets:
        pair = convert_amount(amount, source, target)
        if pair is None:      # unreachable while targets are known codes
            continue
        converted.append({"from": source, "to": target,
                          "amount": amount, "value": pair[0],
                          "rate": pair[1]})
    if not converted:
        return None
    if len(converted) == 1:
        one = converted[0]
        value = ("%s %s = %s %s (%s).\n%s"
                 % (_money(amount), source, _money(one["value"]), one["to"],
                    rate_text(source, one["to"], one["rate"]), _rate_note()))
    else:
        lines = ["%s %s is:" % (_money(amount), source)]
        for one in converted:
            lines.append("- %s %s (%s)"
                         % (_money(one["value"]), one["to"],
                            rate_text(source, one["to"], one["rate"])))
        lines.append("")
        lines.append(_rate_note())
        value = "\n".join(lines)
    return {"status": "done", "tool": "currency", "action": "query",
            "value": value, "converted": converted}


class CurrencyMixin:
    def _currency_command(self, text, low):
        """Convert an amount between currencies, before docs/record routing.

        A conversion is arithmetic over the bundled table, so it must not be
        sent to a database, the web or the document archive. None means the
        sentence is not a conversion and the ordinary pipeline owns it.
        """
        got = conversion(text)
        if got is None:
            return None
        ok, note = self.policy.allowed(self.user, {
            "kind": "currency", "tool": "currency", "action": "query",
            "mutation": False, "spec": BUILTIN_SPECS["currency"]})
        if not ok:
            return {"status": "abstain", "reason": "access_denied",
                    "tool": "currency", "action": "query", "note": note}
        return got
