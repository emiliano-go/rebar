"""Spelling, stating and locating argument values in the request."""
from __future__ import annotations

import re

from core_py.call_plan_parts.common import (UNSTATED_POSITION, VALUE_EPS,
                                               source_atoms)


# -- argument-set enumeration ------------------------------------------------
# A request that states several argument sets ("factorial of 5, 10 and 15",
# "6 ft/80 kg, also 5.6 ft/60 kg") is several calls of one function.  The
# scalar extractor binds one set; the rest are recovered by extracting again
# from the sentence with the values already taken blanked out.  Everything
# below is the pure half of that: how a value is spelled, whether it is
# stated, and which argument a stated value belongs to.

_ANCHOR_STOP = frozenset("""
the a an of for with and to in is are was were that this from on or be by as
at it its using use used can you me my your please value values number numbers
string strings list lists integer float boolean object array item items
parameter parameters input inputs argument arguments field fields given based
should would must also which into per each when where what who whom returns
return function functions specifies specify specified default optional
""".split())

_NUMBER_MENTION = re.compile(r"(?<![\w.])[$€£]?\s*(-?\d[\d,]*(?:\.\d+)?)\s*%?")


def number_spellings(value):
    """The literal forms a bound number can have in prose, longest first."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return []
    if float(value).is_integer():
        whole = int(value)
        forms = {str(whole)}
        if abs(whole) >= 1000:
            forms.add("{:,}".format(whole))
        return sorted(forms, key=len, reverse=True)
    text = repr(float(value))
    return [text, text.rstrip("0").rstrip(".")]


def numeric_readings(text):
    """``[(position, value)]`` for every numeric literal in ``text``.

    Grouped thousands read as one number.  A comma before one or two digits
    is ambiguous in prose ("1,5" is a decimal in some locales and a list in
    others), so every reading is returned at that position and the caller
    matches any of them.
    """
    out = []
    for m in _NUMBER_MENTION.finditer(text or ""):
        raw = m.group(1)
        try:
            if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw):
                out.append((m.start(1), float(raw.replace(",", ""))))
            elif "," in raw:
                out.append((m.start(1), float(raw.replace(",", "."))))
                for part in raw.split(","):
                    if part not in ("", "-"):
                        out.append((m.start(1), float(part)))
            else:
                out.append((m.start(1), float(raw)))
        except ValueError:
            continue
    return out


def value_stated(value, text):
    """Whether a bound value is written in ``text`` (numbers by value)."""
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return any(abs(n - float(value)) < VALUE_EPS
                   for _p, n in numeric_readings(text))
    if isinstance(value, str):
        s = value.strip()
        return not s or re.search(r"(?<!\w)%s(?!\w)" % re.escape(s),
                                  text or "", re.I) is not None
    if isinstance(value, (list, tuple)):
        return all(value_stated(v, text) for v in value)
    if isinstance(value, dict):
        return all(value_stated(v, text) for v in value.values())
    return False


def value_position(text, value):
    """Where a value first appears in the text, or None when it does not."""
    text = text or ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        hits = [p for p, n in numeric_readings(text)
                if abs(n - float(value)) < VALUE_EPS]
        return min(hits) if hits else None
    if isinstance(value, str) and value.strip():
        m = re.search(r"(?<!\w)%s(?!\w)" % re.escape(value.strip()), text, re.I)
        return m.start() if m else None
    return None


def mask_values(text, values):
    """``text`` with the given values blanked, so a re-read finds the next set.

    Numbers are blanked in every spelling they may have written (grouped
    thousands included), which keeps a re-read from latching onto the tail of
    a value it already took.
    """
    out = text or ""
    for v in values or ():
        if isinstance(v, dict):
            out = mask_values(out, v.values())
            continue
        if isinstance(v, (list, tuple)):
            out = mask_values(out, v)
            continue
        if v is None or isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            for form in number_spellings(v):
                # the currency mark belongs to the amount it precedes: left
                # behind, "$" fuses with the next figure ("$ 1,5" -> 1.5)
                out = re.sub(r"(?:[$€£]\s*)?(?<![\d.])%s(?!\d|\.\d)"
                             % re.escape(form), " ", out)
        else:
            s = str(v).strip()
            if len(s) >= 2:
                out = re.sub(r"(?<!\w)%s(?!\w)" % re.escape(s), " ", out,
                             flags=re.I)
    return out


def anchor_words(name, description=""):
    """Words that name an argument in prose: its own name and description."""
    toks = re.findall(r"[a-z0-9]+",
                      ("%s %s" % (name or "", description or "")).lower())
    words = {t for t in toks if len(t) >= 3 and t not in _ANCHOR_STOP}
    out = set()
    for w in words:
        out.add(w)
        if w.endswith("s") and len(w) > 4:
            out.add(w[:-1])
        elif not w.endswith("s"):
            out.add(w + "s")
    return out


def attribute_value(position, text, anchors):
    """The field a stated value belongs to, by nearest anchor mention.

    An anchor is a word of the field's own name or description.  The value
    goes to the field whose anchor is closest in the sentence; an equal
    distance is ambiguous and attributes to nobody.
    """
    low = (text or "").lower()
    ranked = []
    for field, words in (anchors or {}).items():
        if not words:
            continue
        pat = re.compile(r"\b(?:%s)\b" % "|".join(
            re.escape(w) for w in sorted(words, key=len, reverse=True)))
        spots = [m.start() for m in pat.finditer(low)]
        if spots:
            ranked.append((min(abs(s - position) for s in spots), field))
    if not ranked:
        return None
    ranked.sort()
    if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
        return None
    return ranked[0][1]


def _repeatable(field, value, text, meta=None):
    """Whether another value of this field is a second call, not a re-read.

    A typed slot repeats when the sentence states it again: a number, a
    boolean, or a value the schema closes with an enum.  A free string is
    only repeated when it sits in a list position ("copper and aluminum"):
    the next prose word the extractor happens to return ("much", "would")
    is not a second argument set, and fanning it out invents calls.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return True
    enum = [str(x).strip().lower()
            for x in (((meta or {}).get(field) or {}).get("enum") or [])]
    if str(value).strip().lower() in enum:
        return True
    m = re.search(r"(?<!\w)%s(?!\w)" % re.escape(str(value).strip()),
                  text or "", re.I)
    if not m:
        return False
    return re.search(
        r"(?:,|;|&|\band\b|\bor\b|\bplus\b|\balso\b|\bthen\b)\s*$",
        (text or "")[:m.start()], re.I) is not None


def argument_lists(extract, text, tool, base, fields, meta=None, cap=8):
    """Per-field ordered value lists stated by one request.

    ``extract(text, tool)`` is the engine's scalar reader.  The first set is
    ``base``; each further round re-reads the sentence with every value
    already taken masked, keeps only values the text states and that the
    field's own anchors own, and masks them in turn.  Fields with a single
    value are shared context and stay singletons, so ``pair_lists`` can
    broadcast them over the calls that do vary.
    """
    base = {k: v for k, v in (base or {}).items()
            if not str(k).startswith("_") and v not in (None, "", [], {})}
    taken = {k: [v] for k, v in base.items()}
    anchors = {f: anchor_words(f, ((meta or {}).get(f) or {}).get(
        "description", "")) for f in fields if not str(f).startswith("_")}
    for _ in range(max(0, int(cap) - 1)):
        progressed = False
        for field in fields:
            if str(field).startswith("_"):
                continue
            # Read one field at a time with every other value blanked: a
            # shared sentence ("400,000 at 4% for 15, 20 and 30 years")
            # otherwise lets one field's anchor consume another's figure.
            rest = mask_values(text, taken.get(field, []))
            rest = mask_values(
                rest, [v for k, vs in taken.items() if k != field for v in vs])
            cand = (extract(rest, tool) or {}).get(field)
            if cand in (None, "", [], {}) or cand in taken.get(field, ()):
                continue
            if not value_stated(cand, rest):
                continue
            at = value_position(rest, cand)
            if at is None:
                continue
            if len(anchors) > 1:
                owner = attribute_value(at, rest, anchors)
                if owner is not None and owner != field:
                    continue
            if not _repeatable(field, cand, rest, meta):
                continue
            taken.setdefault(field, []).append(cand)
            progressed = True
        if not progressed:
            break
    lists = taken
    # A string the extractor kept whole may still span a list ("Taylor
    # Swift and Maroon" is the first half of "Taylor Swift and Maroon 5").
    # The source span knows the boundary the stored value dropped, so the
    # atoms it contains are the stated alternatives.  Only a short, clean
    # list qualifies: a long span with a stray conjunction is prose that
    # happens to contain "and", not an argument list.
    for k, vals in list(lists.items()):
        if len(vals) == 1 and isinstance(vals[0], str):
            atoms = source_atoms(text, vals[0])
            if (2 <= len(atoms) <= 8
                    and all(0 < len(a.split()) <= 5 and len(a) <= 40
                            for a in atoms)
                    and len(" and ".join(atoms)) <= 80):
                lists[k] = atoms
    ordered = {}
    for k, vals in lists.items():
        if len(vals) < 2:
            continue
        ordered[k] = sorted(
            vals, key=lambda v: (value_position(text, v)
                                 if value_position(text, v) is not None
                                 else UNSTATED_POSITION))
    return ordered
