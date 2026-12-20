"""Value-level readers for extraction: numbers, measurements, names.

Split out of extraction.py (which the repository keeps under a line cap):
one numeric lexer, the measurement table that turns a written unit into the
unit a field's description declares, and the named-entity fallback that
copies a company/place/person the sentence says into a missing string slot.
Nothing here touches records or gates; extraction.py decides when to call.
"""
import re

from collections import Counter

from core_py.shared import NUM_WORDS, RE_FIGURE_SCI, number_value


# What a person types between the entries of one list: punctuation (comma,
# semicolon, bullet, newline) or the words that mean "and also". A hyphen only
# separates when it stands alone between spaces, so "follow-up" and
# "2026-12-18" stay whole.
LIST_BREAK = re.compile(
    r"\s*(?:[,;]|&|\+|\u2022|\n|\r|\band\b|\bplus\b|"
    r"(?:^|(?<=\s))[-*]\s+)\s*", re.I)

# Words that can never be a field's value on their own: a determiner or a
# possessive in front of the head noun modifies the request, it does not name
# the thing asked for ("my location, Manhattan" is Manhattan, not my).
NON_VALUE_WORDS = frozenset({
    "the", "a", "an", "my", "your", "our", "his", "her", "its", "their",
    "this", "that", "these", "those", "any", "some", "each", "every",
    "all", "both", "either", "neither", "no", "not", "me", "you", "we",
    "they", "them", "us", "it", "here", "there",
})

# Prepositions that join a name ("Bank of America", "University of
# California") rather than start a separate phrase after it. A value that
# already has content stops at any other preposition: "CA123456 in San Diego
# County" is a case number, not a sentence.
NAME_CONNECTORS = frozenset({
    "of", "the", "de", "del", "della", "van", "von", "der", "den", "la",
    "le", "du", "da", "di", "and", "&",
})


def list_chunks(text):
    """The pieces of a list-shaped request, separators dropped.

    "milk, eggs; bread" is three pieces and "2 kg of rice and 3 bottles of
    milk" is two. A colon or a slash is never a separator here: they belong
    to values ("10:30", "20/12") and to labels ("shopping list: milk").
    Splitting is cheap and only the caller decides whether the pieces are
    really separate entries, so a phrase like "peanut butter and jelly"
    splits here and is put back when neither piece names a thing.
    """
    return [c.strip() for c in LIST_BREAK.split(text or "") if c.strip()]


def in_brackets(text, span):
    """Whether a span sits inside a ``[ ... ]`` literal."""
    head = text[:span[0]]
    open_at = head.rfind("[")
    if open_at < 0 or head[open_at:].rfind("]") >= 0:
        return False
    return "]" in text[span[1]:]


# One numeric lexer for every slot: scientific notation, "x 10^n",
# magnitude words and grouped thousands. The lookbehind keeps a unit
# exponent ("m/s^2") or a fraction ("1/2") from being read as a value of
# its own - the number a slot wants starts a word, not a unit's tail.
# RE_FIGURE_SCI already refuses a comma that separates list items
# ("5,10 and 15" is three numbers, "12,50 meters" is one).
_NUMBER_RX = re.compile(r"(?<![A-Za-z0-9^/._])" + RE_FIGURE_SCI, re.I)


def _number_of(m):
    """The numeric value of a _NUMBER_RX match (int when integral)."""
    v = number_value(m.group(0)) if m is not None else None
    if v is None:
        return None
    return int(v) if float(v).is_integer() else v


# Measurements a call argument can carry: unit -> (dimension, factor to the
# dimension's canonical unit). Canonical units are metre, kilogram, second,
# farad and henry, so a description that names its unit converts from one
# table and a description that names none is left alone rather than guessed.
_MEASURE_UNITS = {
    "m": ("len", 1.0), "km": ("len", 1000.0), "cm": ("len", 0.01),
    "mm": ("len", 0.001), "ft": ("len", 0.3048), "foot": ("len", 0.3048),
    "feet": ("len", 0.3048), "in": ("len", 0.0254),
    "inch": ("len", 0.0254), "inches": ("len", 0.0254),
    "mi": ("len", 1609.344), "mile": ("len", 1609.344),
    "miles": ("len", 1609.344),
    "kg": ("mass", 1.0), "g": ("mass", 0.001),
    "lb": ("mass", 0.45359237), "lbs": ("mass", 0.45359237),
    "pound": ("mass", 0.45359237), "pounds": ("mass", 0.45359237),
    "s": ("time", 1.0), "sec": ("time", 1.0), "second": ("time", 1.0),
    "seconds": ("time", 1.0), "ms": ("time", 0.001),
    "min": ("time", 60.0), "minute": ("time", 60.0),
    "minutes": ("time", 60.0), "h": ("time", 3600.0),
    "hour": ("time", 3600.0), "hours": ("time", 3600.0),
    "F": ("cap", 1.0), "f": ("cap", 1.0), "farad": ("cap", 1.0),
    "farads": ("cap", 1.0),
    "H": ("ind", 1.0), "henry": ("ind", 1.0), "henries": ("ind", 1.0),
}
_SI_PREFIX = {"p": 1e-12, "n": 1e-9, "\u00b5": 1e-6, "\u03bc": 1e-6,
              "u": 1e-6, "m": 1e-3, "c": 1e-2, "k": 1e3, "M": 1e6}
# A description that names its unit is the contract for the stored value:
# "Height of the person in inches" means the argument is inches.
_TARGET_WORDS = {
    "metre": ("len", 1.0), "meter": ("len", 1.0), "meters": ("len", 1.0),
    "metres": ("len", 1.0), "kilometer": ("len", 1000.0),
    "kilometers": ("len", 1000.0), "kilometre": ("len", 1000.0),
    "kilometres": ("len", 1000.0), "centimeter": ("len", 0.01),
    "centimeters": ("len", 0.01), "millimeter": ("len", 0.001),
    "millimeters": ("len", 0.001), "mile": ("len", 1609.344),
    "miles": ("len", 1609.344), "inch": ("len", 0.0254),
    "inches": ("len", 0.0254), "foot": ("len", 0.3048),
    "feet": ("len", 0.3048),
    "kg": ("mass", 1.0), "kilogram": ("mass", 1.0),
    "kilograms": ("mass", 1.0), "lb": ("mass", 0.45359237),
    "lbs": ("mass", 0.45359237), "pound": ("mass", 0.45359237),
    "pounds": ("mass", 0.45359237), "gram": ("mass", 0.001),
    "grams": ("mass", 0.001),
    "second": ("time", 1.0), "seconds": ("time", 1.0),
    "day": ("time", 86400.0), "days": ("time", 86400.0),
    "week": ("time", 604800.0), "weeks": ("time", 604800.0),
    "minute": ("time", 60.0), "minutes": ("time", 60.0),
    "hour": ("time", 3600.0), "hours": ("time", 3600.0),
    "farad": ("cap", 1.0), "farads": ("cap", 1.0),
    "henry": ("ind", 1.0), "henries": ("ind", 1.0),
}


# Written measure words, for telling a unit ("0.01 Coulombs") from a name
# ("Homer"). Singular forms only: the reader strips a trailing "s".
_UNIT_WORDS = frozenset({
    "meter", "metre", "second", "minute", "hour",
    "gram", "kilogram", "pound", "ounce", "mile", "inch", "foot", "yard",
    "liter", "litre", "gallon", "joule", "coulomb", "watt", "volt", "ohm",
    "pascal", "newton", "hertz", "kelvin", "ampere", "mole", "candela",
    "tesla", "weber", "siemens", "becquerel", "gray", "sievert", "lumen",
    "lux", "katal", "radian", "steradian", "farad", "henry", "bar", "atm",
    "psi", "mph", "kph", "rpm", "decibel", "byte", "bit",
    "km", "cm", "mm", "kg", "lb", "lbs", "ms", "hz", "khz", "mhz", "ghz",
    "kb", "mb", "gb", "tb", "ml", "kw", "kwh", "mah",
})

# Field words that make a unit word a legitimate value rather than a stray
# measure ("duration in seconds" wants seconds; "medium" does not want
# Coulombs).
_DIM_WORDS = frozenset({
    "unit", "measure", "currency", "scale", "rate", "duration", "time",
    "distance", "speed", "temperature", "mass", "weight", "length",
    "height", "volume", "pressure", "energy", "power", "frequency",
    "angle", "force",
})


def _unit_factor(unit):
    """(dimension, factor) for a written unit, prefix included, or None."""
    u = str(unit or "")
    if u in _MEASURE_UNITS:
        return _MEASURE_UNITS[u]
    for pre, mul in _SI_PREFIX.items():
        if u.startswith(pre) and u[len(pre):] in _MEASURE_UNITS:
            dim, f = _MEASURE_UNITS[u[len(pre):]]
            return dim, f * mul
    return None


def _target_unit(meta):
    """(dimension, factor) the field's description says its value is in."""
    desc = str((meta or {}).get("description") or "").lower()
    for word in re.findall(r"[a-z\u00b5\u03bc]+", desc):
        if word in _TARGET_WORDS:
            return _TARGET_WORDS[word]
    return None


def _measure_at(s):
    """(value, dimension, factor, consumed) for a number+unit at the start."""
    m = re.match(r"\s*(" + RE_FIGURE_SCI + r")\s*([A-Za-z\u00b5\u03bc]{1,5})\b",
                 s, re.I)
    if not m:
        return None
    val = number_value(m.group(1))
    uf = _unit_factor(m.group(2))
    if val is None or uf is None:
        return None
    return (val, uf[0], uf[1], m.end())


# A capitalized phrase is how a sentence names an entity: a company, a
# place, a person, a work. The lead words below are sentence machinery
# ("Find", "Calculate"), never the name itself.
_CAP_LEAD = {
    "I", "Find", "Get", "Calculate", "What", "How",
    "When", "Where", "Who", "Which", "Give", "Tell", "Please", "Can",
    "Could", "Would", "Is", "Are", "Do", "Does", "Show", "Retrieve",
    "Search", "Analyze", "Predict", "Convert", "Compute", "Determine",
    "Estimate", "Measure", "Return", "Fetch", "List", "Book", "Generate",
    "Provide", "Identify", "Mix", "Solve", "Check", "Create", "Write",
    "Explain", "Describe", "Compare", "Evaluate", "Use", "Using",
}
_CAP_WORD = re.compile(r"[A-Za-z\u00c0-\u024f][\w.'&:/-]*")
_CAP_CONNECT = {"of", "in", "the", "and", "de", "van", "der", "da", "du",
                "la", "le"}


def _cap_spans(text, source_spelling=False):
    """Capitalized entity phrases, longest-first deduplicated, in order.

    source_spelling keeps the text between the first and last token, so a
    name's own comma survives ("Denver, Colorado") instead of being
    flattened to spaces by the token join.
    """
    toks = [(m.group(0), m.start(), m.end())
            for m in _CAP_WORD.finditer(text or "")]
    raw = []
    i = 0
    while i < len(toks):
        w, s, e = toks[i]
        if not w[0].isupper():
            i += 1
            continue
        words, end, j = [w], e, i + 1
        while j < len(toks):
            w2, _s2, e2 = toks[j]
            if words[-1].endswith((".", "!", "?")):
                break  # a sentence boundary is not a name connector
            if w2[0].isupper():
                words.append(w2)
                end = e2
                j += 1
                continue
            if (w2.lower() in _CAP_CONNECT and j + 1 < len(toks)
                    and toks[j + 1][0][0].isupper()):
                words.append(w2)
                words.append(toks[j + 1][0])
                end = toks[j + 1][2]
                j += 2
                continue
            break
        v = text[toks[i][1]:end] if source_spelling else " ".join(words)
        if words[0] in _CAP_LEAD:
            # the lead word is sentence machinery, not part of the run:
            # re-scan from the next token instead of swallowing the name
            # that followed it ("Calculate the Population Density")
            i += 1
            continue
        if not (len(words) == 1 and (
                words[0].lower() in ("the", "a", "an") or s == 0)):
            raw.append((v, s, end))
        i = j
    out = []
    split = []
    for v, s, e in raw:
        if " and " in v:
            # "New York and Los Angeles" is two names in one breath
            off = s
            for part in v.split(" and "):
                pos = text.find(part, off)
                if pos < 0:
                    pos = off
                split.append((part, pos, pos + len(part)))
                off = pos + len(part)
        else:
            split.append((v, s, e))
    for v, s, e in split:
        # Quotes and possessives are punctuation around a name, not part of
        # it ("player 'LeBron James'" named the player "LeBron James'" and
        # never matched). A final period after a one-letter abbreviation is
        # the abbreviation itself ("Washington D.C.") and is kept.
        trimmed = v.rstrip("'\u2019\u2018\"")
        last = trimmed.split()[-1] if trimmed.split() else ""
        if not (trimmed.endswith(".") and (
                len(last.rstrip(".")) <= 4 or "." in trimmed[:-1])):
            trimmed = trimmed.rstrip(",;:")
        if trimmed != v:
            e -= len(v) - len(trimmed)
            v = trimmed
        if not v:
            continue
        if any(v != w and s >= s2 and e <= e2 for w, s2, e2 in split):
            continue  # contained in a longer span
        if (v, s, e) not in out:
            out.append((v, s, e))
    return out


def named_fill(t, out, text, alias_stop):
    """Copy a named entity the sentence states into a missing string slot.

    A call tool's arguments are mostly names the sentence already says -
    a company, a place, a person, a work. The anchor grammar only finds
    one when the sentence repeats the parameter's own word ("country
    Brazil"), which prose rarely does. This reads the capitalized phrases
    the sentence offers and binds them by role cue (a field's own name or
    description word next to the phrase), stated pairs ("between A and
    B", "from A to B"), and - when a single slot is missing - the one
    candidate that stands out. Only for call tools, and only into slots
    nothing else filled: CRUD records keep the strict named-field rule.
    """
    if not t.get("verbs"):
        return
    fields = [f for f, ft in t["fields"].items()
              if f not in out and "@" in ft
              and ft.split("@", 1)[0] == "value"
              and not _NON_NAME_FIELD.search(f.lower())]
    if not fields:
        return
    meta = t.get("field_meta") or {}
    # an id-shaped slot takes the sentence's code-shaped token
    for f in list(fields):
        if not re.search(r"(?:^|_)id$", f, re.I):
            continue
        # one id shape, not a list of known prefixes: "rs12345", "DNA123",
        # "ab-7" and "X9" are all a short letter run followed by digits
        m = re.search(r"\b(?:[A-Za-z]{1,6}[_-]?\d[\w.-]*)\b",
                      text)
        if m:
            out[f] = m.group(0).strip(".")
            fields.remove(f)
    # a year/date slot takes the four-digit year the sentence says
    for f in list(fields):
        if not re.search(r"year|date|season|month|day", f, re.I):
            continue
        m = re.search(r"\b(?:19|20)\d{2}\b", text)
        if m:
            out[f] = m.group(0)
            fields.remove(f)
    if not fields:
        return
    # A field whose schema or description lists its accepted values is
    # closed: an arbitrary capitalized phrase is not one of them, and the
    # declared default is the honest value when the sentence states none.
    def _choices(f):
        m = meta.get(f) or {}
        got = [str(v).strip().lower() for v in (m.get("enum") or [])]
        for q in re.findall(r"['\"]([a-z0-9 _/-]+)['\"]",
                           str(m.get("description") or "").lower()):
            if q not in got:
                got.append(q)
        return got

    closed = {f for f in fields if _choices(f)}
    # A unit slot holds a unit, never a place or a product name.
    unit_only = {f for f in fields
                 if "unit" in {w for w in re.split(r"[_ ]+", f.lower())}
                 or re.search(r"\bunit\b",
                              str((meta.get(f) or {}).get("description")
                                  or ""), re.I)}
    fields = [f for f in fields if f not in closed and f not in unit_only]
    if not fields:
        return
    # "<modifier> <head>": the adjective or noun in front of the field's own
    # head noun is its value ("green bird" -> color, "human cell" ->
    # cell_type, "sushi restaurant" -> cuisine). Heads are the field's own
    # name words and the object of "of the <noun>" in its description - a
    # wider net reads prose as a value ("evolutionary rate" for species).
    for f in list(fields):
        desc = str((meta.get(f) or {}).get("description") or "")
        heads = [w for w in re.findall(r"[a-z]+", f.replace("_", " "))
                 if len(w) >= 3 and w not in alias_stop]
        heads += [w for w in re.findall(r"\bof\s+the\s+([a-z]+)", desc.lower())
                  if len(w) >= 3 and w not in alias_stop]
        found = []
        for head in dict.fromkeys(heads):
            for m in re.finditer(r"\b%s\b" % re.escape(head), text):
                post = text[m.end():]
                if re.match(r"\s+[A-Z]", post):
                    # the head is a label and the value follows it
                    # ("the company Amazon"), not a modifier before it
                    continue
                pre = text[:m.start()]
                toks = list(re.finditer(r"[A-Za-z][\w'.-]*", pre))[-3:]
                mod = None
                caprun = None
                own_words = set(re.findall(
                    r"[a-z]+", f.replace("_", " ") + " " + desc.lower()))
                for tok in reversed(toks):
                    w = tok.group(0)
                    if w[:1].isupper():
                        # slice the original text so the name keeps its
                        # punctuation ("Washington, D.C.", "Bros.")
                        caprun = ((text[tok.start():caprun[2]],
                                   tok.start(), caprun[2])
                                  if caprun else (w, tok.start(), tok.end()))
                    elif mod is None and w.lower() not in alias_stop \
                            and w.lower() not in own_words \
                            and w.lower() not in NON_VALUE_WORDS \
                            and w.lower() not in (
                                "in", "at", "of", "for", "with", "from", "to",
                                "by", "on", "and", "or"):
                        # a word of the field's own description is a label,
                        # not a value: "red dominant color" is red
                        mod = (w, tok.start(), tok.end())
                pick = caprun or mod
                if not pick or pick[0].lower() in alias_stop \
                        or pick[0].lower() == head:
                    continue
                found.append(pick)
        if len({v for v, _s, _e in found}) == 1:
            v, s, e = found[0]
            out[f] = v
            fields.remove(f)
    if not fields:
        return
    # keep the source spelling: a place is "New York, USA" and a company
    # "Apple Inc.", and the token join dropped both the comma and the
    # abbreviation's period
    spans = _cap_spans(text, source_spelling=True)
    if not spans:
        return
    # A description word shared by two missing fields does not tell
    # them apart ("sequence" describes both a format and an upstream
    # count), so only the field's own name words and unshared
    # description words are cues.
    name_words, desc_words = {}, {}
    for f in fields:
        name_words[f] = {w for w in
                         re.findall(r"[a-z]+", f.replace("_", " "))
                         if len(w) >= 3 and w not in alias_stop}
        desc_words[f] = {w for w in re.findall(
            r"[a-z]+",
            str((meta.get(f) or {}).get("description") or "").lower())
            if len(w) >= 3 and w not in alias_stop}
    _owners = Counter(w for ws in desc_words.values() for w in ws)
    cue = {f: name_words[f]
           | {w for w in desc_words[f] if _owners[w] == 1}
           for f in fields}

    def score(f, span):
        v, s, e = span
        before = text[max(0, s - 45):s].lower()
        after = text[e:e + 30].lower()
        sc = 0
        # A unit word is a measure, not a name: "energy (in Joules)" is not
        # the phase transition and "0.01 Coulombs" is not the medium. It
        # counts only where the field itself is about units.
        one = v.strip(".,;:!?()").lower().rstrip("s")
        if one in _UNIT_WORDS and not any(
                w in _DIM_WORDS or w in _TARGET_WORDS or w in _MEASURE_UNITS
                for w in cue[f]):
            return -1
        for w in cue[f]:
            # a candidate that itself contains the field's head noun is the
            # field's own name: "Plaza Hotel" for hotel_name.
            if re.search(r"\b%s\b" % re.escape(w), v.lower()):
                sc = max(sc, 3)
            if re.search(r"\b%s\b" % re.escape(w), before):
                sc = max(sc, 3)
            elif re.search(r"\b%s\b" % re.escape(w), after):
                sc = max(sc, 2)
        if v.isupper() and len(v) > 1:
            # An acronym is as often a qualifier as the name ("DNA
            # molecule"): it counts only where the field's own name is
            # the cue, never on a shared description word.
            if not any(re.search(r"\b%s\b" % re.escape(w),
                                 before + " " + after)
                       for w in name_words[f]):
                return -1
            sc -= 1
        sc += min(2, len(v.split()) - 1)
        return sc

    # a stated pair is a role, not a guess: between A and B / from A to B
    for cue1, cue2 in (("between", "and"), ("from", "to")):
        m1 = re.search(r"\b%s\b" % cue1, text, re.I)
        if not m1:
            continue
        m2 = re.search(r"\b%s\b" % cue2, text[m1.end():], re.I)
        if not m2:
            continue
        cut = m1.end() + m2.end()
        a = next((sp for sp in spans if sp[1] >= m1.end()), None)
        b = next((sp for sp in spans
                  if sp[1] >= cut and (a is None or sp[1] > a[1])), None)
        if not a or not b or len(fields) < 2:
            continue
        starts = [f for f in fields
                  if re.search(r"start|origin|from|source", f)]
        ends = [f for f in fields
                if re.search(r"end|destination|target", f)]
        if starts and ends:
            out[starts[0]], out[ends[0]] = a[0], b[0]
            fields = [f for f in fields if f not in (starts[0], ends[0])]
        else:
            fs = sorted(fields)[:2]
            out[fs[0]], out[fs[1]] = a[0], b[0]
            fields = [f for f in fields if f not in fs]
        break
    if not fields:
        return
    ranked = sorted(
        ((score(f, sp), f, sp) for f in fields for sp in spans),
        key=lambda x: (-x[0], x[2][1]))
    used = {v for v in out.values() if isinstance(v, str)}
    for sc, f, sp in ranked:
        if f not in fields or sp[0] in used:
            continue
        if len(fields) == 1:
            # one slot: the best candidate, but not an acronym with no
            # role cue (a bare "FASTA" is a format word, not its value)
            best = [x for x in ranked if x[1] == f and x[2][0] not in used]
            if not best or best[0][2] != sp or sc < 0:
                break
        elif sc < 3:
            break
        out[f] = sp[0]
        used.add(sp[0])
        fields.remove(f)


_WORD_MULT = {"thousand": 10 ** 3, "million": 10 ** 6, "billion": 10 ** 9,
              "trillion": 10 ** 12}
_WORD_NUM_START = re.compile(
    r"\b(?:%s)\b" % "|".join(sorted(list(NUM_WORDS) + list(_WORD_MULT),
                                   key=len, reverse=True)), re.I)


def word_number(s):
    """(value, consumed) for a written number, or None.

    "twenty five" is 25, "two hundred and ten" is 210 and "three million"
    is 3e6. Reading stops at the first word that is not a number word, so
    "two bodies" is (2, 3) and never swallows the noun that follows it.
    """
    total = current = 0
    seen = False
    end = 0
    for m in re.finditer(r"[A-Za-z]+", str(s or "")):
        w = m.group(0).lower()
        if w == "and" and seen:
            end = m.end()
            continue
        if w in NUM_WORDS:
            v = NUM_WORDS[w]
            current = (current or 1) * 100 if v == 100 else current + v
            seen = True
            end = m.end()
            continue
        if w in _WORD_MULT:
            current = (current or 1) * _WORD_MULT[w]
            total += current
            current = 0
            seen = True
            end = m.end()
            continue
        break
    if not seen:
        return None
    return total + current, end


def percent_adjust(v, rest, meta):
    """(value, consumed) when a percent sign follows a number.

    A field whose description says it is a decimal/fraction takes 25% as
    0.25; every other field keeps the percentage number 25. The description
    is the contract, so the same sentence means different stored values for
    different schemas.
    """
    m = re.match(r"\s*(?:%|percent\b|per\s+cent\b)", rest or "", re.I)
    if not m or not isinstance(v, (int, float)):
        return v, 0
    desc = str((meta or {}).get("description") or "").lower()
    # A rate, ratio, yield or probability is a fraction of one in every
    # ordinary API: "5%" is 0.05 there. A description that says decimal or
    # fraction makes that explicit; one that says percent(age) keeps the
    # percentage number the sentence wrote.
    if re.search(r"\b(?:decimal|fraction)\b", desc) or (
            re.search(r"\b(?:rate|ratio|yield|growth|interest|discount"
                      r"|probability|odds|percent(?:age)?)\b", desc)
            and not re.search(r"\bpercent", desc)):
        v = float(v) / 100.0
    return v, m.end()


_DATE_STYLES = (
    ("my", r"\b(?:mm|month)[-/. ]?(?:yyyy|year)"),
    ("mdy", r"\b(?:mm|month)[-/. ]?(?:dd|day)[-/. ]?(?:yyyy|yy|year)"),
    ("dmy", r"\b(?:dd|day)[-/. ]?(?:mm|month)[-/. ]?(?:yyyy|yy|year)"),
    ("iso", r"\b(?:yyyy|year)[-/. ]?(?:mm|month)[-/. ]?(?:dd|day)"),
)


def date_style(meta):
    """The stored date format a description declares, if it declares one."""
    desc = str((meta or {}).get("description") or "").lower()
    for style, rx in _DATE_STYLES:
        if re.search(rx, desc):
            return style
    return None


def format_date(iso, style):
    """An ISO date written in the declared style."""
    y, m, d = iso.split("-")
    if style == "mdy":
        return "%s-%s-%s" % (m, d, y)
    if style == "dmy":
        return "%s-%s-%s" % (d, m, y)
    if style == "my":
        return "%s-%s" % (m, y)
    return iso


def date_value_fill(engine, t, out, text):
    """Fill missing date-valued string slots from the sentence's dates.

    A schema that says "Format: yyyy-mm-dd" is a contract for the stored
    value, so the date is normalized to it. Two date slots are a range:
    "from D1 to D2" assigns in order, and D2 inherits D1's year when it
    names none ("April 4th to April 8th").
    """
    meta = t.get("field_meta") or {}
    fields = []
    for f, ft in t["fields"].items():
        if f in out or "@" not in ft or ft.split("@", 1)[0] != "value":
            continue
        m = meta.get(f) if isinstance(meta, dict) else None
        hint = (f + " " + str((m or {}).get("description") or "")).lower()
        if date_style(m) or re.search(r"\b(?:date|day|when)\b", hint):
            fields.append((f, m))
    if not fields:
        return text
    dates = engine.ex_dates_all(text)
    for (f, m), d in zip(fields, dates):
        out[f] = format_date(d, date_style(m)) if date_style(m) else d
    # one date plus a stated duration is still a range: "3 nights starting
    # from 1st June 2022" ends on 4 June. Only the end slot takes it.
    rest = [(f, m) for f, m in fields if f not in out]
    if len(dates) == 1 and rest:
        dm = re.search(r"\b(\d+|%s)\s*(night|day|week|month|year)s?\b"
                       % "|".join(NUM_WORDS), text, re.I)
        endish = re.search(r"end|until|return|checkout|check_out|to_date",
                           rest[0][0] + " " + str(
                               (rest[0][1] or {}).get("description") or ""),
                           re.I)
        if dm and endish:
            n = NUM_WORDS.get(dm.group(1).lower())
            n = int(dm.group(1)) if n is None and dm.group(1).isdigit() else n
            if n:
                import datetime as _dt
                unit = dm.group(2).lower()
                days = {"night": 1, "day": 1, "week": 7}.get(unit)
                base = _dt.date.fromisoformat(dates[0])
                if days:
                    end = base + _dt.timedelta(days=n * days)
                elif unit in ("month", "year"):
                    months = n * (12 if unit == "year" else 1)
                    y, mo = divmod(base.month - 1 + months, 12)
                    end = base.replace(year=base.year + y, month=mo + 1)
                else:
                    end = base
                f, m = rest[0]
                e = end.isoformat()
                out[f] = format_date(e, date_style(m)) if date_style(m) else e
    if dates:
        # the dates are consumed: the named-entity fill must not read
        # "March.11, 2022" as a company name
        _month = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?"
                  r"|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?"
                  r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
        # year-first ("2023 April 4th") and day-first ("10th December
        # 2022") spellings: leaving their figures behind lets the number
        # pass read a year or a day as an unrelated argument.
        text = re.sub(
            r"\b(?:19|20)\d{2}\s+%s\b\.?\s*\d{1,2}(?:st|nd|rd|th)?" % _month,
            " ", text, flags=re.I)
        text = re.sub(
            r"\b\d{1,2}(?:st|nd|rd|th)?\s+%s\b\.?,?\s*(?:19|20)\d{2}"
            % _month, " ", text, flags=re.I)
        text = re.sub(
            r"\b%s\b\.?\s*" % _month +
            r"\d{1,2}(?:st|nd|rd|th)?(?:,?\s*(?:19|20)\d{2})?",
            " ", text, flags=re.I)
        text = re.sub(r"\b(?:19|20)\d{2}[/-]\d{1,2}[/-]\d{1,2}\b", " ", text)
        text = re.sub(r"\b\d{1,2}/\d{1,2}/(?:\d{2}|\d{4})\b", " ", text)
    return text


# A capitalized phrase is a NAME: it can be a city, a title, an artist, an
# organization. It is not a time, a distance, a count, a rating or a relation,
# and copying it into those slots only hides the value they need. The typed
# readers in extraction_bind own those fields.
_NON_NAME_FIELD = re.compile(
    r"(?:^|_)(?:time|date|day|year|hour|minute|month|duration|timerange"
    r"|relation|distance|unit|condition|temperature|sort|order|owner"
    r"|select|rating|score|count|number|size|party|percent|ratio|price"
    r"|amount|currency|boolean|flag)(?:_|$)")
