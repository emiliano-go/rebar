"""Value-level readers for extraction: numbers, measurements, names.

Split out of extraction.py (which the repository keeps under a line cap):
one numeric lexer, the measurement table that turns a written unit into the
unit a field's description declares, and the named-entity fallback that
copies a company/place/person the sentence says into a missing string slot.
Nothing here touches records or gates; extraction.py decides when to call.
"""
import re

from collections import Counter

from core_py.shared import RE_FIGURE_SCI, number_value


# One numeric lexer for every slot: scientific notation, "x 10^n",
# magnitude words and grouped thousands. The lookbehind keeps a unit
# exponent ("m/s^2") or a fraction ("1/2") from being read as a value of
# its own - the number a slot wants starts a word, not a unit's tail.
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
    "minute": ("time", 60.0), "minutes": ("time", 60.0),
    "hour": ("time", 3600.0), "hours": ("time", 3600.0),
    "farad": ("cap", 1.0), "farads": ("cap", 1.0),
    "henry": ("ind", 1.0), "henries": ("ind", 1.0),
}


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


def _cap_spans(text):
    """Capitalized entity phrases, longest-first deduplicated, in order."""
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
        v = " ".join(words)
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
              and ft.split("@", 1)[0] == "value"]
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
    spans = _cap_spans(text)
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
        for w in cue[f]:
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
