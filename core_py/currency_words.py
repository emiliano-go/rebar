"""The currency vocabulary: codes, spoken names, symbols and the token regex.

It lives in the rules layer because more than one layer names a currency - the
extractor reads a currency out of a sentence, and the currency tool converts
it. Keeping one table here means the two can never disagree about what "US$"
or "pesos uruguayos" means.
"""
import re
import unicodedata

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
    "uruguay peso": "UYU", "uruguay pesos": "UYU",
    "peso uruguayo": "UYU", "pesos uruguayos": "UYU",
    "argentine peso": "ARS", "argentine pesos": "ARS",
    "peso argentino": "ARS", "pesos argentinos": "ARS",
    "chilean peso": "CLP", "chilean pesos": "CLP",
    "won": "KRW", "lira": "TRY", "zloty": "PLN", "zlotys": "PLN",
    "krona": "SEK", "kronor": "SEK", "krone": "NOK", "kroner": "NOK",
    "dirham": "AED", "dirhams": "AED", "rand": "ZAR",
    "singapore dollar": "SGD", "singapore dollars": "SGD",
    "swiss franc": "CHF", "swiss francs": "CHF",
    "hong kong dollar": "HKD", "hong kong dollars": "HKD",
    # Spanish names, folded to unaccented lower case by currency_code
    "dolar": "USD", "dolares": "USD",
    "libra": "GBP", "libras": "GBP",
    "franco": "CHF", "francos": "CHF",
    "reales": "BRL",
}
_SYMBOLS = {"$": "USD", "\u20ac": "EUR", "\u00a3": "GBP", "\u00a5": "JPY",
            "\u20b9": "INR", "\u20a9": "KRW", "\u20ba": "TRY",
            "\u20bd": "RUB"}
_NAMES.update({code.lower(): code for code in USD_VALUE})
_MULTI_NAMES = sorted((n for n in _NAMES if " " in n), key=len, reverse=True)

_LETTER = r"A-Za-z\u00c0-\u024f"
_TOKEN_RE = re.compile(
    r"[" + _LETTER + r"$\u20ac\u00a3\u00a5\u20b9\u20a9\u20ba\u20bd]+")
_EXPLICIT_RE = re.compile(r"\b(?:convert|exchange|change)\b", re.I)


def currency_code(token):
    """A currency code for a spoken name, symbol or code, else None."""
    t = str(token or "").strip().lower().strip(".,;:!?'\"")
    t = "".join(c for c in unicodedata.normalize("NFKD", t)
                if not unicodedata.combining(c))
    if not t:
        return None
    if t in _NAMES:
        return _NAMES[t]
    if t in _SYMBOLS:
        return _SYMBOLS[t]
    up = t.upper()
    return up if up in USD_VALUE else None


def conversion_candidate(text):
    """Whether a sentence is plausibly a currency conversion at all.

    The conversion grammar is loose on purpose (a number, a word, "in" and
    a target), so left alone it reads any sentence carrying a figure and a
    preposition as a conversion: "1500 miles in a year" was refused as a
    missing rate for *miles*, and a stock question with one "$" was answered
    by the currency path before routing ever saw it. A sentence is a
    conversion when it says so ("convert", "exchange", "change"), names two
    currency-like words, or asks "how much" about one. Everything else is
    somebody else's turn.
    """
    low = str(text or "")
    if _EXPLICIT_RE.search(low):
        return True
    codes = [c for c in (currency_code(m.group(0))
                         for m in _TOKEN_RE.finditer(low)) if c]
    if len(codes) >= 2:
        return True
    if codes and re.search(r"\bhow\s+much\b", low, re.I):
        return True
    return False
