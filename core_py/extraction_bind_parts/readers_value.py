"""Span readers for figures, money, code, ranges and lists."""
import re

from core_py.extraction_values import _unit_factor
EXTRA_READERS = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.call_binder', 'EXTRA_READERS')
_scaled_number = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.call_binder', '_scaled_number')
_unit_family = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.call_binder', 'unit_family')
from core_py.extraction_bind_parts.common import _clean
from core_py.extraction_bind_parts.names import _title_spans
from core_py.extraction_bind_parts.lexicons import (SUPERLATIVES,
                                                    WEATHER_WORDS, _NP_BREAK,
                                                    _TITLE_LEAD)
from core_py.extraction_bind_parts.readers_place import (_artist_spans,
                                                         _party_spans,
                                                         _place_spans,
                                                         _playlist_spans,
                                                         _rating_spans,
                                                         _select_spans,
                                                         _service_spans,
                                                         _spatial_spans,
                                                         _temporal_spans,
                                                         _type_spans,
                                                         _venue_spans)


def _sort_spans(text):
    out = []
    for m in re.finditer(r"\b(%s)\b" % "|".join(SUPERLATIVES), text, re.I):
        out.append(("sort", m.group(1).lower(), m.start(1), m.end(1), 1.0))
    return out


def _year_spans(text):
    return [("year", m.group(1), m.start(1), m.end(1), 1.0)
            for m in re.finditer(r"\b((?:19|20)\d{2})\b", text)]


def _condition_spans(text):
    out = []
    for m in re.finditer(r"\b(%s)\b" % "|".join(WEATHER_WORDS), text, re.I):
        w = m.group(1).lower()
        kind = "temperature" if w in ("cold", "hot", "warm", "cool",
                                      "freezing") else "condition"
        out.append((kind, w, m.start(1), m.end(1), 1.0))
    # A relative clause after "that/which" is the condition a result must
    # meet: "a restaurant that opens on Sundays".
    for m in re.finditer(
            r"\b(?:that|which)\s+((?:is|are|has|have|serves?|offers?|opens?"
            r"|closes?|allows?|requires?|accepts?|includes?|provides?"
            r"|supports?|works?)\b[^.;,]{1,60})", text, re.I):
        v = m.group(1).strip()
        if v:
            out.append(("condition", v, m.start(1), m.end(1),
                        2.0 + len(v.split())))
    return out


def _money_spans(text):
    out = []
    for m in re.finditer(
            r"\$\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:dollars?|euros?"
            r"|bucks?|pounds?|usd|eur)", text, re.I):
        out.append(("money", m.group(0), m.start(), m.end(), 2.0))
    return out


def _series_spans(text):
    return [("series", m.group(1).lower(), m.start(1), m.end(1), 1.0)
            for m in re.finditer(r"\b(series|trilogy|sequel|saga)\b",
                                 text, re.I)]


def _bool_spans(text):
    return [("bool", m.group(1).lower() in ("yes", "true", "on"),
             m.start(1), m.end(1), 1.0)
            for m in re.finditer(r"\b(yes|no|true|false|on|off)\b",
                                 text, re.I)]


_TOPIC_STOP = frozenset("""
group people person data information details related behavior behaviour
""".split())


def _topic_spans(text):
    """Subject and activity phrases: "about psychology", "who like jogging"."""
    out = []
    for m in re.finditer(
            r"\b(?:about|related to|regarding|concerning"
            r"|on the topic of|interested in)\s+", text, re.I):
        tail = text[m.end():]
        words = []
        end = m.end()
        for wm in re.finditer(r"[^\W_][\w'-]*", tail):
            w = wm.group(0)
            lw = w.lower()
            if lw in {"the", "a", "an"} and not words:
                continue
            if words and (lw in _TOPIC_STOP or lw in {
                    "and", "or", "with", "in", "from", "for", "to", "of",
                    "related", "past", "next", "this", "that", "which"}):
                break
            words.append(w)
            end = m.end() + wm.end()
            if len(words) >= 3:
                break
        if words:
            out.append(("topic", " ".join(words), m.end(), end,
                        2.0 + len(words)))
    for m in re.finditer(
            r"\b(?:who|people who|someone who|anyone who)\s+"
            r"(?:like|likes|love|loves|enjoy|enjoys|are into|is into)\s+"
            r"([A-Za-z][\w-]*)", text, re.I):
        out.append(("hobby", m.group(1), m.start(1), m.end(1), 3.0))
    return out


def type_value(field, text):
    """The modifier phrase before a *_type field's head noun.

    "Thai food" for food_type, "single room" for room_type, "theft crimes"
    for crime_type: the head noun names the category and the words before
    it are the category itself. General English heads, not one dataset.
    """
    base = re.sub(r"_(?:type|kind|category|genre)$", "", field.lower())
    if not base or base == field.lower():
        return None
    head = base.split("_")[-1]
    if len(head) < 3:
        return None
    heads = {head, head + "s", head + "es"}
    for hm in re.finditer(r"\b(?:%s)\b" % "|".join(
            re.escape(h) for h in sorted(heads, key=len, reverse=True)),
            text, re.I):
        words = [(m.group(0), m.start()) for m in re.finditer(
            r"[^\W_][\w.'-]*", text[:hm.start()])]
        mods = []
        for w, _pos in reversed(words[-3:]):
            lw = w.lower()
            if lw in _NP_BREAK or lw in {
                    "the", "a", "an", "my", "your", "our", "their", "this",
                    "that", "these", "those", "of", "for", "in", "on", "at",
                    "to", "from", "with", "and", "or", "about",
                    "offering", "serving", "including", "featuring",
                    "using", "based", "made"}:
                break
            mods.insert(0, w)
            if len(mods) >= 2:
                break
        while mods and mods[0].lower() in _TITLE_LEAD:
            mods.pop(0)
        if mods:
            return " ".join(mods)
    return None


def _code_spans(text):
    """Code-like spans: backticked text and bare identifiers.

    BFCL-style requests name their arguments as code (``mapController``,
    ``user_input_field``, ``React.createContext()``).  A backticked span is
    the sentence's own quotation and scores highest; a bare identifier is
    weaker but still a typed span (camelCase, dotted path, snake_case with a
    digit, or a call with parentheses).
    """
    out = []
    for m in re.finditer(r"`([^`\n]{1,120})`", text):
        v = _clean(m.group(1))
        if v:
            out.append(("code", v, m.start(1), m.end(1),
                        4.0 + min(len(v.split()), 3),
                        {"src": "backtick"}))
    # single-quoted spans, read as a scanner rather than a regex: a SQL
    # argument quotes a word inside itself ('... WHERE s = 'active''), and
    # a doubled quote is an escaped one ('O''Brien').  A plain regex stops
    # at the inner quote and loses the tail of the value.
    for m in re.finditer(r"'", text):
        start = m.start()
        if start and not (text[start - 1].isspace()
                          or text[start - 1] in "([{:=,"):
            continue  # an apostrophe in a word, or the close of a span
        end = start + 1
        while end < len(text):
            q = text.find("'", end)
            if q < 0:
                break
            if q + 1 < len(text) and text[q + 1] == "'":
                end = q + 2
                continue
            inner = re.match(r"[A-Za-z0-9_][\w .:/-]{0,40}'", text[q + 1:])
            if inner:
                end = q + 1 + inner.end()
                continue
            end = q + 1
            break
        v = _clean(text[start + 1:end - 1].replace("''", "'")) \
            if end > start + 1 else ""
        if v:
            out.append(("code", v, start + 1, end - 1,
                        4.0 + min(len(v.split()), 3), {"src": "quote"}))
    ident = re.compile(
        r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+"
        r"(?:\(\))?\b"
        r"|\b[a-z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*\b"
        r"|\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b"
        r"|\b[A-Za-z_][A-Za-z0-9_]*\(\)")
    for m in ident.finditer(text):
        v = m.group(0)
        out.append(("code", v, m.start(), m.end(), 2.0))
    # one span per text: an inner quoted fragment is part of the longer span
    # the scanner already read, and an identifier inside quotes is the same
    # value twice.
    uniq, seen = [], set()
    for cand in out:
        sig = (cand[0], cand[1], cand[2], cand[3], cand[4])
        if sig in seen:
            continue
        seen.add(sig)
        uniq.append(cand)
    kept = []
    for cand in sorted(uniq, key=lambda c: (-(c[3] - c[2]), c[2])):
        if any(k[2] <= cand[2] and cand[3] <= k[3] and k != cand
               for k in kept):
            continue
        kept.append(cand)
    return sorted(kept, key=lambda c: (c[2], c[3]))


def _kv_spans(text):
    """``key=value`` / ``key: value`` pairs: the key is the field's own name."""
    out = []
    for m in re.finditer(
            r"\b([A-Za-z_][\w .-]{0,30}?)\s*(?:=|:)\s*"
            r"([^\s,;]+|\"[^\"]*\"|'[^']*')", text):
        key = m.group(1).strip()
        val = m.group(2).strip().strip("'\"")
        if not key or not val:
            continue
        out.append(("kv", val, m.start(2), m.end(2),
                    2.0 + min(len(key.split()), 3), key))
    return out


def _range_spans(text):
    """The two ends of "from X to Y" / "between X and Y" as typed spans."""
    out = []
    for m in re.finditer(
            r"\bfrom\s+([^,;.!?\n]{1,60}?)\s+to\s+([^,;.!?\n]{1,60})",
            text, re.I):
        out.append(("range_from", _clean(m.group(1)), m.start(1),
                    m.end(1), 3.0))
        out.append(("range_to", _clean(m.group(2)), m.start(2),
                    m.end(2), 3.0))
        out.extend(_range_pair(m.group(1), m.group(2), m.start(0), m.end(0)))
    for m in re.finditer(
            r"\bbetween\s+([^,;.!?\n]{1,60}?)\s+and\s+([^,;.!?\n]{1,60})",
            text, re.I):
        out.append(("range_from", _clean(m.group(1)), m.start(1),
                    m.end(1), 3.0))
        out.append(("range_to", _clean(m.group(2)), m.start(2),
                    m.end(2), 3.0))
        out.extend(_range_pair(m.group(1), m.group(2), m.start(0), m.end(0)))
    for m in re.finditer(
            r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmMbB])?\s*"
            r"(?:to|and|-|–)\s*"
            r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmMbB])?", text):
        lo = _scaled_number(m.group(1), m.group(2))
        hi = _scaled_number(m.group(3), m.group(4))
        if lo is not None and hi is not None:
            out.append(("range_list", [lo, hi], m.start(), m.end(), 4.0))
            out.append(("range_obj", {"min": lo, "max": hi}, m.start(),
                        m.end(), 4.0))
    return out


def _range_pair(left, right, start, end):
    """A numeric range as a list and as a min/max object.

    "from x=1 to x=3" states the ends of an interval: an array argument wants
    [1, 3] and an object argument wants {"min": 1, "max": 3}.  The figure is
    the last number on each side, so the parameter name in "x=1" does not
    become the value.
    """
    out = []
    def last_number(side):
        nums = re.findall(r"-?\d+(?:\.\d+)?", side)
        return float(nums[-1]) if nums else None
    lo, hi = last_number(left), last_number(right)
    if lo is None or hi is None:
        return out
    lo = int(lo) if lo.is_integer() else lo
    hi = int(hi) if hi.is_integer() else hi
    out.append(("range_list", [lo, hi], start, end, 3.5))
    out.append(("range_obj", {"min": lo, "max": hi}, start, end, 3.5))
    return out


def _list_spans(text):
    """Enumerations stated in the sentence: "completed or failed", "a, b, c".

    A list is one candidate whose value is the sequence of items, so an
    array field binds the whole enumeration instead of one member of it.
    Only clearly delimited runs are read: quoted items joined by a
    conjunction, or a colon-introduced comma list.
    """
    out = []
    for m in re.finditer(
            r"(?:'([^'\n]{1,60})'|\"([^\"\n]{1,60})\"|\b([\w.-]{1,40})\b)"
            r"(?:\s*(?:,|/|or|and)\s*"
            r"(?:'([^'\n]{1,60})'|\"([^\"\n]{1,60})\"|\b([\w.-]{1,40})\b))+",
            text):
        head = text[:m.start()]
        if head.count("{") > head.count("}") \
                or head.count("[") > head.count("]"):
            continue  # inside a literal: the literal reader owns it
        items = []
        for part in re.finditer(
                r"'([^'\n]{1,60})'|\"([^\"\n]{1,60})\"|([\w.-]{1,40})",
                m.group(0)):
            item = next(g for g in part.groups() if g is not None)
            if item.lower() not in ("and", "or"):
                items.append(item)
        if len(items) >= 2:
            while items and items[-1].lower() in _LIST_STOP:
                items.pop()
            if len(items) >= 2:
                start = text.find(items[0], m.start())
                end = text.find(items[-1], start) + len(items[-1])
                out.append(("list", items, start, end, 2.0 + len(items)))
    for m in re.finditer(r":\s*([^.;!?\n]{3,120})", text):
        # a colon inside a dict literal belongs to the literal reader, not
        # to an enumeration: {'math': 90, 'science': 75}
        head = text[:m.start()]
        if head.count("{") > head.count("}") or head.count("[") > head.count("]"):
            continue
        chunk = m.group(1)
        items = [p.strip(" '\"") for p in re.split(r",\s*|\s+and\s+|\s+or\s+",
                                                    chunk) if p.strip(" '\"")]
        while items and items[-1].lower() in _LIST_STOP:
            items.pop()
        if len(items) >= 2 and all(len(p.split()) <= 4 for p in items):
            out.append(("list", items, m.start(1), m.end(1), 2.0 + len(items)))
    return out


_LIST_STOP = {"can", "could", "would", "will", "i", "we", "you", "the",
              "a", "an", "with", "and", "or", "in", "on", "at", "for", "to",
              "of", "by", "from", "is", "are", "do", "does", "please"}

#: Words that follow a figure as grammar, not as its unit ("3 at most").
_UNIT_STOP = _LIST_STOP | {
    "as", "that", "which", "who", "this", "those", "these", "it", "its",
    "was", "were", "has", "have", "had", "if", "so", "than", "per", "each",
    "am", "pm", "more", "less", "times", "x",
}


def _number_spans(text):
    """Every figure with its unit, plus clock times as 24-hour numbers.

    "11 PM" is the number 23 for an hours field, and "5 ft" is the number 5
    with the unit candidate "ft" beside it; the binder's base-type filter
    decides which field may take which.
    """
    out = []
    for m in re.finditer(r"(?<![\w.^])-?(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*"
                         r"([A-Za-z%\u00b0\u00b5]{0,12})\b", text):
        raw = m.group(1)
        num = float(raw) if "." in raw else int(raw)
        sign = -1 if m.group(0).lstrip().startswith("-") else 1
        num = num * sign
        unit = (m.group(2) or "").strip()
        # Every number is a number span, but only a word the unit lexicon
        # knows is its unit: "3 meters apart" has one, "2020 Addison" does
        # not and must not turn the street name into a unit argument.
        known = bool(unit) and (_unit_family(unit) is not None
                               or _unit_factor(unit) is not None)
        out.append(("number", num, m.start(1), m.end(1), 1.0,
                    {"unit": unit} if known else None))
        # A word the lexicon does not know can still be the sentence's unit
        # ("10 units"): a lowercase word after a figure is a weak unit span,
        # while a capitalized one ("2020 Addison") is a name, and a function
        # word ("3 at most") is grammar.
        plausible = (bool(unit) and unit.isalpha() and unit.islower()
                     and unit.lower() not in _UNIT_STOP
                     and unit.lower() not in ("st", "nd", "rd", "th"))
        if known or plausible:
            # the unit is tied to the figure it follows: a unit argument
            # takes "cm" from "5cm" before an unrelated word that also
            # happens to be a unit ("the second circle").
            out.append(("unit", unit, m.end(1), m.end(2),
                        1.5 if known else 0.6,
                        {"for_number": num, "number_start": m.start(1),
                         "number_end": m.end(1)}))
    for m in re.finditer(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap]\.?m\.?)\b",
                         text, re.I):
        hour = int(m.group(1)) % 12
        if m.group(3).lower().startswith("p"):
            hour += 12
        out.append(("number", hour, m.start(), m.end(), 2.0,
                    {"clock": m.group(3).lower()}))
    return out

_READERS = (_title_spans, _type_spans, _select_spans, _artist_spans,
            _service_spans, _playlist_spans, _party_spans, _rating_spans,
            _temporal_spans, _place_spans, _spatial_spans, _venue_spans,
            _sort_spans, _year_spans, _condition_spans, _money_spans,
            _series_spans, _bool_spans, _topic_spans, _code_spans,
            _kv_spans, _range_spans, _list_spans, _number_spans,
            *EXTRA_READERS)
