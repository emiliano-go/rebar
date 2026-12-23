"""Span readers the binder contributes to the sentence reader set."""
import ast
import json
import re

from organ.call_binder_parts.numbers import _scaled_number, number_value


# ---------------------------------------------------------------------------
# span readers (contributed to the sentence reader set)
# ---------------------------------------------------------------------------

_STREET_WORDS = (
    "street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|way"
    "|court|ct|place|pl|square|sq|terrace|parkway|pkwy|highway|hwy"
)
#: A capitalized word that is a sentence starter, not part of a place.
_CLAUSE_WORDS = {
    "i", "i'm", "we", "you", "can", "could", "would", "will", "please",
    "and", "but", "so", "then", "also", "find", "get", "show", "tell",
    "what", "how", "where", "who", "which", "is", "are", "do", "does",
    "the", "a", "an", "in", "on", "at", "for", "with", "from", "to", "of",
    "if", "that", "this", "it", "they", "there", "here", "using", "use",
    "return", "give", "calculate", "compute",
}


def _trim_clause_tail(value):
    """Drop sentence machinery a capitalized run swallowed at its end."""
    words = str(value or "").split()
    while len(words) > 1 and words[-1].lower().strip(",.") in _CLAUSE_WORDS:
        words.pop()
    return " ".join(words).strip(" ,")


def _trim_clause_head(value):
    words = str(value or "").split()
    while len(words) > 1 and words[0].lower().strip(",.") in _CLAUSE_WORDS:
        words.pop(0)
    return " ".join(words)


def address_spans(text):
    """Street addresses: "2020 Addison Street, Berkeley, CA, USA"."""
    out = []
    pat = re.compile(
        r"\b\d{1,5}[A-Za-z]?\s+[A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,4}\s+"
        r"(?:%s)\b" % _STREET_WORDS, re.I)
    for m in pat.finditer(text):
        end = m.end()
        # the comma tail is the rest of the same address, one short
        # capitalized part at a time; an ordinary clause word ends it.
        while True:
            tail = re.match(r",\s*([A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,2})",
                            text[end:])
            if not tail:
                break
            part = tail.group(1)
            if part.split()[0].lower() in _CLAUSE_WORDS:
                break
            end += tail.end()
        value = text[m.start():end].strip(" ,")
        if len(value.split()) >= 3:
            out.append(("address", value, m.start(), end, 5.0))
    return out


def comma_place_spans(text):
    """Generic ``City, Region`` places: "London, UK", "Paris, France".

    The city/state reader in the extraction module knows US states; a live
    API's location is often a city with a country or a foreign region code
    ("Riga, Latvia", "Divinópolis, MG").  The shape is the same - a
    capitalized name, a comma, a short capitalized region - so the rule is
    the shape, not the country list.
    """
    out = []
    pat = re.compile(
        r"\b([A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,3})\s*,\s*"
        r"((?:[A-Z]{2,3}\.?|[A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,2})"
        r"(?![A-Za-z]))")
    for m in pat.finditer(text):
        city = _trim_clause_tail(_trim_clause_head(m.group(1)))
        region = _trim_clause_tail(_trim_clause_head(m.group(2)))
        if not city or not region:
            continue
        if city.split()[0].lower() in _MONTH_WORDS:
            continue  # "December 13, 2019" is a date
        if city.lower() in _CLAUSE_WORDS or region.lower() in _CLAUSE_WORDS:
            continue
        value = "%s, %s" % (city, region)
        start = text.find(city, m.start(1), m.start(2))
        out.append(("place", value, start, start + len(value), 3.0))
    return out


_MONTH_WORDS = {"january", "february", "march", "april", "may", "june",
                "july", "august", "september", "october", "november",
                "december"}


def month_spans(text):
    """Bare month names as a typed span (a ``month`` field wants "December")."""
    return [("month", m.group(0), m.start(), m.end(), 2.0)
            for m in re.finditer(
                r"\b(?:%s)\b" % "|".join(sorted(_MONTH_WORDS, key=len,
                                               reverse=True)),
                text, re.I)]


def _literal_tokens(text):
    """(value, start, end) for bracketed lists and brace dicts, parsed."""
    out = []
    for m in re.finditer(r"\[[^\[\]\n]{1,200}\]|\{[^{}\n]{1,200}\}", text):
        raw = m.group(0)
        parsed = None
        try:
            parsed = json.loads(raw)
        except ValueError:
            try:
                parsed = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                parsed = None
        if parsed is None:
            # a dict written without quotes around its keys: {a: 1, b: 2}
            body = raw[1:-1]
            pairs = re.findall(
                r"([A-Za-z_][\w ]*?)\s*:\s*([^,{}]+)", body)
            if len(pairs) >= 2 and raw.startswith("{"):
                parsed = {k.strip(): _coerce_scalar(v) for k, v in pairs}
        if isinstance(parsed, (list, dict)) and parsed:
            out.append((parsed, m.start(), m.end()))
    return out


def _coerce_scalar(raw):
    v = str(raw).strip().strip("'\"")
    num = number_value(v)
    return num if num is not None else v


def literal_spans(text):
    """JSON/Python literals in the query as one structured span."""
    return [("literal", v, s, e, 3.0 + min(len(str(v)), 20) / 20.0)
            for v, s, e in _literal_tokens(text)]


def percent_spans(text):
    """Percentages: the figure and, for fraction fields, the fraction."""
    out = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%", text):
        num = float(m.group(1))
        out.append(("percent", num / 100.0, m.start(1), m.end(), 3.0))
    return out


def money_spans(text):
    """Money with a magnitude suffix: "$1.2M" is 1200000, not 1.2."""
    out = []
    pat = re.compile(
        r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmMbB](?![A-Za-z]))?")
    for m in pat.finditer(text):
        val = _scaled_number(m.group(1), m.group(2))
        if val is not None:
            out.append(("money", val, m.start(), m.end(), 3.0))
    # a stated loss is a negative amount: the argument's name ("gain_loss")
    # is about the signed quantity, and the sign is in the sentence.
    for m in re.finditer(
            r"\b(?:loss|deficit|debt|expense)s?\s+of\s+\$?\s*"
            r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmMbB](?![A-Za-z]))?",
            text, re.I):
        val = _scaled_number(m.group(1), m.group(2))
        if val is not None:
            out.append(("money", -abs(val), m.start(), m.end(), 3.5))
    for m in re.finditer(
            r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmMbB](?![A-Za-z]))?"
            r"\s+(?:in\s+)?(?:loss|losses|deficit)",
            text, re.I):
        val = _scaled_number(m.group(1), m.group(2))
        if val is not None:
            out.append(("money", -abs(val), m.start(), m.end(), 3.5))
    return out


def attribute_spans(text):
    """A value stated by its role: "black as their special request".

    The role phrase after "as" is the argument the value belongs to, so the
    span carries it as its key - the same contract a ``key=value`` pair has.
    """
    out = []
    for m in re.finditer(
            r"\b(?:with|has|have|having|who has|that has|is|are)\s+"
            r"([A-Za-z][\w -]{0,30}?)\s+as\s+"
            r"(?:their|the|its|a|an|my|your|our)\s+([\w ]{1,30})", text,
            re.I):
        value = m.group(1).strip()
        role = m.group(2).strip()
        if value and value.lower() not in _CLAUSE_WORDS:
            out.append(("attribute", value, m.start(1), m.end(1), 2.5,
                        {"key": role}))
    return out


def format_spans(text):
    """The output shape a request asks for: "in the form of dictionary"."""
    out = []
    for m in re.finditer(
            r"\b(?:in the form of|as (?:a|an)|return(?:ed)? as|output as"
            r"|format(?:ted)? as|represented as)\s+"
            r"([A-Za-z][\w -]{1,30})", text, re.I):
        value = _trim_clause_tail(m.group(1).strip())
        if value:
            out.append(("format", value.lower(), m.start(1), m.end(1), 3.0))
    return out


def joined_enumeration_spans(text):
    """Comma/and enumerations joined into one string: "A, B".

    Some arguments are a single string that carries several values
    ("repos": "org/one,org/two").  The list reader already yields the items
    as a list; this yields the joined spelling too, so a string field can
    take the whole enumeration instead of one member of it.
    """
    out = []
    stop = {"and", "or", "&", "with", "in", "on", "at", "for", "to", "of",
            "the", "a", "an", "by", "from", "as", "can", "could", "would",
            "will", "i", "we", "you", "please", "find", "get", "show",
            "tell", "what", "how", "where", "who", "which"}
    for m in re.finditer(
            r"([A-Za-z][\w./-]*(?:/[A-Za-z][\w.-]*)?)"
            r"(?:\s*(?:,|and|&)\s*([A-Za-z][\w./-]*(?:/[A-Za-z][\w.-]*)?))+",
            text):
        parts = re.findall(
            r"[A-Za-z][\w./-]*(?:/[A-Za-z][\w.-]*)?", m.group(0))
        parts = [p for p in parts if p.lower() not in ("and", "or", "&")]
        while parts and parts[-1].lower() in stop:
            parts.pop()
        while parts and parts[0].lower() in stop:
            parts.pop(0)
        if len(parts) < 2 or len(set(parts)) < 2:
            continue
        # only an identifier-shaped enumeration: a plain "New York, NY" is a
        # place, not a list argument.
        if not any("/" in p or "_" in p or re.search(r"[a-z][A-Z]", p)
                   for p in parts):
            continue
        start = text.find(parts[0], m.start())
        end = text.find(parts[-1], start) + len(parts[-1])
        out.append(("joined", ",".join(parts), start, end, 2.0 + len(parts)))
    return out


#: Readers this organ adds to the extraction module's reader set.
EXTRA_READERS = (address_spans, comma_place_spans, month_spans,
                 literal_spans, percent_spans, money_spans, format_spans,
                 joined_enumeration_spans, attribute_spans)
