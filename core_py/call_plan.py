"""Multi-call planning: required-call completeness, step fusion, loop guard.

A multi-call turn fails in three distinct ways, and each has its own rule here:

* **completeness** - the turn states N argument sets (a list, a repeated
  segment, paired lists under "respectively") but emits fewer calls.  The
  required set is derived from the text and diffed against what was emitted.
* **observation dependency** - two operations may share a step only when the
  second does not need the first's result to choose its arguments.  A call
  whose argument references an earlier call's output is *dependent* and is
  deferred; independent calls are fused into one step.
* **looping** - the same call signature repeated, or a read of an unchanged
  entity, with no new observation.  The guard stops after a bounded number of
  repeats and reports the last useful observation instead.

Everything here is pure: no tool execution, no model, no registry.  Callers
supply already-bound argument dicts and get decisions back.
"""
from __future__ import annotations

import json
import os
import re


#: The typed binder is opt-in: the legacy extraction pass stays the default
#: until the flag has been measured on the reported slices.
TYPED_BINDER_ENV = "REBAR_TYPED_BINDER"


def typed_binder_on():
    """Whether the typed candidate-span binder replaces the legacy pass."""
    return (os.environ.get(TYPED_BINDER_ENV, "0") or "").strip().lower() \
        in ("1", "true", "yes", "on")


def _value_fits_base(value, base, meta=None):
    """Whether a candidate value is representable in a field's base type."""
    enum = [str(x).strip().lower()
            for x in ((meta or {}).get("enum") or [])]
    if enum:
        # a closed set holds only its declared values.
        return str(value).strip().lower() in enum
    if base == "number":
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, float)):
            return True
        return bool(re.fullmatch(r"-?\d+(?:[.,]\d+)?", str(value).strip()))
    if base == "boolean":
        return isinstance(value, bool) or str(value).strip().lower() in (
            "true", "false", "yes", "no", "on", "off")
    if base == "date":
        return bool(re.search(r"\d", str(value)))
    return not isinstance(value, (list, dict))


def signature(call):
    """A stable identity for one call: tool name plus its arguments."""
    if not isinstance(call, dict):
        return json.dumps(call, sort_keys=True, default=str)
    name = call.get("tool") or call.get("name") or (
        (call.get("function") or {}).get("name")) or ""
    args = call.get("args") or call.get("arguments") or call.get("record") \
        or (call.get("function") or {}).get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            pass
    return "%s(%s)" % (name, json.dumps(args, sort_keys=True, default=str))


def source_atoms(text, value):
    """The list items a bound string value was read from, split at its span.

    The extractor may stop before a trailing numeric token ("Maroon" from
    "Maroon 5"), so splitting the stored value loses it.  Splitting the
    source span keeps everything the sentence wrote between two separators.
    A value with no span is returned whole.
    """
    text = text or ""
    value = str(value or "").strip()
    if not value:
        return []
    low, target = text.lower(), value.lower()
    start = low.find(target)
    if start < 0:
        return [value]
    end = start + len(target)
    # extend over a trailing token the extractor left behind ("5" after
    # "Maroon") until the next list separator
    tail = end
    while tail < len(text) and not text[tail] in ",;":
        tail += 1
    span = text[start:tail]
    atoms = [a.strip() for a in
             re.split(r"\s*(?:,|;|&|\band\b)\s*", span, flags=re.I)]
    return [a for a in atoms if a]


def pair_lists(values_by_field):
    """Zip stated value lists into argument sets, broadcasting singletons.

    ``{"artist": ["Taylor Swift", "Maroon 5"], "duration": [20, 15]}`` is two
    calls; a field with one value is shared context and lands on every row.
    Returns [] when no field has more than one value (nothing to pair).
    """
    lists = {k: list(v) for k, v in (values_by_field or {}).items() if v}
    if not lists or max(len(v) for v in lists.values()) < 2:
        return []
    n = max(len(v) for v in lists.values())
    rows = []
    for i in range(n):
        row = {}
        for key, values in lists.items():
            row[key] = values[min(i, len(values) - 1)]
        rows.append(row)
    # de-duplicate exact repeats (a broadcast field can make two identical sets)
    seen, out = set(), []
    for row in rows:
        sig = json.dumps(row, sort_keys=True, default=str)
        if sig not in seen:
            seen.add(sig)
            out.append(row)
    return out


def missing_calls(required, emitted):
    """Signatures required by the request but absent from the emitted calls.

    Multisets, not sets: two identical calls are required twice only when the
    request asks for the same operation twice, which the caller encodes as
    two entries.
    """
    left = [signature(c) for c in emitted or []]
    missing = []
    for call in required or []:
        sig = signature(call)
        if sig in left:
            left.remove(sig)
        else:
            missing.append(call)
    return missing


def _is_ref(value):
    """Whether an argument value names an earlier operation's output."""
    if isinstance(value, str):
        return value.startswith("$") and len(value) > 1
    if isinstance(value, dict):
        return any(k in value for k in ("from_call", "from_step", "ref")) \
            or any(_is_ref(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_is_ref(v) for v in value)
    return False


def _refs(value):
    if isinstance(value, str):
        return {value[1:]} if value.startswith("$") and len(value) > 1 else set()
    if isinstance(value, dict):
        out = set()
        for key in ("from_call", "from_step", "ref"):
            if key in value:
                out.add(str(value[key]))
        for v in value.values():
            out |= _refs(v)
        return out
    if isinstance(value, (list, tuple)):
        out = set()
        for v in value:
            out |= _refs(v)
        return out
    return set()


def dependency_levels(operations):
    """Assign each operation to the earliest step it may run in.

    An operation is dependent when any argument references an earlier
    operation (``"$0"``, ``{"from_step": 0}``) - the reference is to that
    operation's *output*, which does not exist until it has run.  Independent
    operations share a level and may be fused into one parallel step.  A
    forward or self reference is treated as dependent on everything before
    it, never fused: defaulting to dependent is the safe direction.
    """
    levels = []
    for index, op in enumerate(operations or []):
        args = op.get("args") or op.get("arguments") or op.get("record") or {}
        refs = _refs(args)
        need = 0
        for ref in refs:
            try:
                target = int(ref)
            except (TypeError, ValueError):
                target = index - 1
            if target >= index:
                target = index - 1
            need = max(need, (levels[target] if target >= 0 else -1) + 1)
        levels.append(need)
    return levels


def fusion_groups(operations):
    """Operations grouped into steps that can run together, in order."""
    levels = dependency_levels(operations)
    groups = []
    for op, level in zip(operations or [], levels):
        while len(groups) <= level:
            groups.append([])
        groups[level].append(op)
    return groups


class LoopGuard:
    """Bounded repetition: stop a call loop and keep its last observation.

    ``max_repeats`` is the number of *additional* identical calls tolerated
    after the first (default 2, so the third identical call stops the loop).
    ``max_calls`` is an absolute budget for the turn.
    """

    def __init__(self, max_repeats=2, max_calls=32):
        self.max_repeats = max(0, int(max_repeats))
        self.max_calls = max(1, int(max_calls))
        self.seen = {}
        self.calls = 0
        self.last_observation = None

    def check(self, call):
        """None to proceed, or a reason the call must stop the loop."""
        if self.calls >= self.max_calls:
            return "budget_exhausted"
        sig = signature(call)
        seen = self.seen.get(sig, 0)
        self.seen[sig] = seen + 1
        self.calls += 1
        if seen > self.max_repeats:
            return "loop_detected"
        return None

    def observe(self, result):
        """Keep the last non-empty observation for the loop report."""
        if result not in (None, "", [], {}):
            self.last_observation = result
        return self.last_observation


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
        return any(abs(n - float(value)) < 1e-9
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
                if abs(n - float(value)) < 1e-9]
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
                                 else 10 ** 9))
    return ordered


# -- positional pairing of stated values -------------------------------------
# A multi-call request states the same argument several times ("15, 20 and
# 30 years", "80 kg ... 60 kg", "1, 5 and 10 years").  The engine's scalar
# reader binds one of them, and the other argument sets exist only if the
# values are put back in position: "80 kg ... 60 kg" is weight 80 then 60,
# not weight 80 twice.  The grouping is read from the text itself: adjacent
# figures form a run ("10, 20 and 30"), and runs that share a trailing unit
# ("80 kg" / "60 kg", "10 years" / "20 years") are one field's list.  A group
# is attributed to a field only when the calls already hold one of its
# values, so a figure that belongs to another field is never stolen.

_NUMBER_SPAN = re.compile(
    r"(?<![\w.])[$€£]?\s*(-?\d[\d,]*(?:\.\d+)?)\s*(%?)")
_RUN_SEP = re.compile(
    r"[\s,;]*(?:and|or|&|plus|also|as well as)?[\s,;]*$", re.I)
#: Words after a figure that do not name its unit ("5 in Chicago").
_UNIT_STOP = frozenset("""
the a an of for in on at with to from and also is are was were that this
then another repeat instead respectively please per each
""".split())


def _number_value(raw):
    """The value of a numeric literal; grouped thousands read as one."""
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw):
        return float(raw.replace(",", ""))
    return float(raw.replace(",", "."))


_NUMERIC_LIB = None
_NUMERIC_LIB_TRIED = False


def _numeric_lib():
    """The fastpath Rust library's numeric scan, or None when not built."""
    global _NUMERIC_LIB, _NUMERIC_LIB_TRIED
    if _NUMERIC_LIB_TRIED:
        return _NUMERIC_LIB
    _NUMERIC_LIB_TRIED = True
    import ctypes
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.path.join(os.path.dirname(here), "core-rs", "target",
                              "release", "librebar_core.so"),
                 os.environ.get("REBAR_FASTPATH_LIB", "").strip()):
        if not cand or not os.path.exists(cand):
            continue
        try:
            lib = ctypes.CDLL(cand)
            lib.rb_numeric_spans.restype = ctypes.c_int
            lib.rb_numeric_spans.argtypes = [
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.POINTER(ctypes.c_size_t)]
            lib.rb_numeric_spans_utf8.restype = ctypes.c_int
            lib.rb_numeric_spans_utf8.argtypes = [
                ctypes.c_char_p, ctypes.c_size_t,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.POINTER(ctypes.c_size_t)]
            lib.rb_free_u64.restype = None
            lib.rb_free_u64.argtypes = [ctypes.POINTER(ctypes.c_uint64),
                                        ctypes.c_size_t]
        except (OSError, AttributeError):
            continue
        _NUMERIC_LIB = lib
        return lib
    return None


def _fast_numeric_occurrences(text):
    """The Rust scan of :func:`numeric_occurrences`, or None without a build."""
    lib = _numeric_lib()
    if lib is None:
        return None
    import ctypes
    import struct
    data = (text or "").encode("utf-8")
    out = ctypes.POINTER(ctypes.c_uint64)()
    size = ctypes.c_size_t()
    if lib.rb_numeric_spans_utf8(data, len(data), ctypes.byref(out),
                                 ctypes.byref(size)) != 0:
        return None
    try:
        flat = [out[i] for i in range(size.value)]
    finally:
        lib.rb_free_u64(out, size.value)
    got = []
    for i in range(0, len(flat), 4):
        value = struct.unpack("<d", struct.pack("<Q", flat[i + 2]))[0]
        got.append((flat[i], flat[i + 1], value,
                    "%" if flat[i + 3] else ""))
    return got


def numeric_occurrences(text):
    """``[(start, end, value, percent)]`` for every figure, in text order.

    A comma before one or two digits is ambiguous ("5,10" is a list in
    English prose and a decimal in some locales).  Both readings are kept,
    as two occurrences, because a caller pairing a list wants the items and
    a caller matching one value accepts either reading.
    """
    text = text or ""
    fast = _fast_numeric_occurrences(text)
    if fast is not None:
        return fast
    out = []
    for m in _NUMBER_SPAN.finditer(text):
        raw = m.group(1)
        try:
            value = _number_value(raw)
        except ValueError:
            continue
        if re.fullmatch(r"-?\d{1,3},\d{1,2}", raw) and re.match(
                r"\s*(?:,|;|and\b|or\b|&)", text[m.end(1):], re.I):
            # a list, not a decimal: "5,10 and 15" states three items
            whole, frac = raw.split(",")
            base = m.start(1)
            out.append((base, base + len(whole), float(whole), ""))
            out.append((base + len(whole) + 1, m.end(1), float(frac), ""))
            continue
        out.append((m.start(1), m.end(1), value, m.group(2)))
    return out


def numeric_runs(text):
    """Adjacent figures as one run: ``10, 20 and 30`` is a single list."""
    nums = numeric_occurrences(text)
    if not nums:
        return []
    text = text or ""
    out, current = [], [nums[0]]
    for nxt in nums[1:]:
        if _RUN_SEP.fullmatch(text[current[-1][1]:nxt[0]]):
            current.append(nxt)
        else:
            out.append(current)
            current = [nxt]
    out.append(current)
    return out


#: Words that are a figure's unit rather than the next field's label.  A
#: bare word after a figure is often an argument name ("$15000, long term
#: gains"), and merging two figures by it would fuse different fields.
_UNIT_WORDS = frozenset("""
m km cm mm mi kg g lb lbs ft feet foot inch inches yard yards mile miles
meter meters metre metres second seconds sec minute minutes min hour hours
day days week weeks month months year years dollar dollars usd eur percent
degree degrees celsius fahrenheit kelvin mph kmh sq square cubic liter
liters litre litres ml oz ounce ounces ton tons pound pounds stone gram
grams kilogram kilograms watt watts kw hz mb gb kb tb cal calorie calories
kcal
""".split())


def _trailing_unit(text, end):
    """The unit word a figure is followed by, when it names one."""
    m = re.match(r"\s*([A-Za-z%]+)", (text or "")[end:])
    if not m:
        return ""
    word = m.group(1).lower()
    if word in _UNIT_STOP:
        return ""
    return word if word in _UNIT_WORDS or len(word) <= 2 else ""


def occurrence_groups(text):
    """Stated value groups: ``[{"values", "unit"}]`` in text order.

    A run of figures is one group.  Single figures join across the sentence
    only when they share a trailing unit: "80 kg ... 60 kg" is one weight
    list, while "5 m ... 0.01 m" is two fields that merely share a letter.
    """
    text = text or ""
    by_unit, out = {}, []
    for run in numeric_runs(text):
        values = [v for _s, _e, v, _p in run]
        spans = [(s, e) for s, e, _v, _p in run]
        unit = _trailing_unit(text, run[-1][1])
        if unit and len(unit) >= 2 and len(run) == 1:
            if unit in by_unit:
                # figures of one unit far apart in the sentence: they may be
                # one field's list, or two fields that share a unit.  The
                # flag lets a reader stay conservative about the merge.
                by_unit[unit]["values"].extend(values)
                by_unit[unit]["spans"].extend(spans)
                by_unit[unit]["merged"] = True
            else:
                entry = {"values": values, "unit": unit, "spans": spans,
                         "merged": False}
                by_unit[unit] = entry
                out.append(entry)
        else:
            out.append({"values": values,
                        "unit": "%" if run[0][3] else unit,
                        "spans": spans, "merged": False})
    return out


def _scaled(value, unit, current):
    """A stated figure in the field's own scale ("95%" -> 0.95)."""
    if unit == "%":
        nums = [c for c in current if isinstance(c, (int, float))]
        if nums and all(abs(float(c)) <= 1 for c in nums) and abs(value) > 1:
            return value / 100.0
    return value


def _clean(value):
    return int(value) if float(value).is_integer() else value


def call_identity(call):
    """Identity of one decoded call, whatever shape the caller keeps it in.

    A call may be ``{"tool": name, "args": {...}}`` or the evaluator's
    ``{name: {...}}``; :func:`signature` normalises the first, this one
    covers both by serialising the whole call.
    """
    return json.dumps(call, sort_keys=True, default=str)


def _dedupe_calls(calls):
    """Drop exact repeats, keeping the first (earliest) occurrence."""
    seen, out = set(), []
    for call in calls or []:
        sig = call_identity(call)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(call)
    return out


def _first_position(call, text):
    """Where a call's first numeric argument is written, for stable order."""
    best = None
    for _name, args in (call or {}).items():
        for value in (args or {}).values():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            for start, _end, stated, _pct in numeric_occurrences(text):
                if abs(stated - float(value)) < 1e-9:
                    best = start if best is None else min(best, start)
                    break
    return 10 ** 9 if best is None else best


def pair_call_sets(calls, text):
    """Re-pair the values of repeated arguments across the stated calls.

    The calls are already decoded; what may be wrong is which stated figure
    landed on which call.  For each value group (see
    :func:`occurrence_groups`):

    * a group with one value per call assigns positionally;
    * a longer group expands the calls when they differ in nothing else;
    * a single stated value is shared by every call only when the calls'
      other values are themselves stated by another group (so it is the
      shared context, not a value that belongs elsewhere).

    A group nobody in the calls holds is left alone.
    """
    calls = [json.loads(json.dumps(c, default=str)) for c in calls or []]
    if not calls:
        return calls
    groups = occurrence_groups(text)
    # multi-value lists first: they are the confident assignment, and the
    # single values are shared context only relative to what they claimed
    for group in sorted(groups, key=lambda g: -len(g["values"])):
        values, unit = group["values"], group["unit"]
        owners = {}
        for index, call in enumerate(calls):
            for name, args in call.items():
                for field, held in args.items():
                    for value in values:
                        cur = list(args.values())
                        if isinstance(held, (int, float)) \
                                and isinstance(value, (int, float)) \
                                and abs(float(held) - float(
                                    _scaled(value, unit, cur))) < 1e-9:
                            owners.setdefault((name, field), []).append(index)
        if not owners:
            continue
        owner_fields = {key[1] for key in owners}
        owner_calls = {key[0] for key in owners}
        if len(owner_fields) > 1 and len(owner_calls) == 1 \
                and len(owner_fields) >= len(values):
            # one call holds the whole run in different fields ("96 and 128"
            # is num1 and num2 of the same call): it is that call's argument
            # list, not one field stated several times
            continue
        if len(owners) > 1:
            # the run's last figure sits next to the unit word: the field
            # holding it owns the list; otherwise the widest overlap wins,
            # and an overlap tie is an abstention
            last = _scaled(values[-1], unit, [])
            tail = [key for key, idx in owners.items() if any(
                isinstance(calls[i][key[0]].get(key[1]), (int, float))
                and abs(float(calls[i][key[0]][key[1]]) - float(last)) < 1e-9
                for i in idx)]
            if len(tail) == 1:
                owners = {tail[0]: owners[tail[0]]}
            else:
                ranked = sorted(owners.items(), key=lambda kv: -len(kv[1]))
                if len(ranked) > 1 and len(ranked[0][1]) == len(ranked[1][1]):
                    continue
                owners = {ranked[0][0]: ranked[0][1]}
        (name, field), _hits = next(iter(owners.items()))
        entries = [(i, call[name]) for i, call in enumerate(calls) if name in call]
        n = len(entries)
        scaled = [_scaled(v, unit, [args.get(field)
                                   for _i, args in entries]) for v in values]
        if len(scaled) == n and len(set(scaled)) == n:
            for (_i, args), value in zip(entries, scaled):
                if args.get(field) is not None:
                    args[field] = _clean(value)
        elif len(scaled) == 1 and n > 1:
            value = scaled[0]
            others = [args.get(field) for _i, args in entries
                      if args.get(field) != value]

            def _claimed_by_other(other):
                for call in calls:
                    for _name2, args2 in call.items():
                        for field2, held2 in args2.items():
                            if field2 == field:
                                continue
                            if isinstance(other, (int, float)) \
                                    and isinstance(held2, (int, float)) \
                                    and abs(float(other) - float(held2)) < 1e-9:
                                return True
                            if str(other) == str(held2) and other is not None:
                                return True
                return False

            if others and all(_claimed_by_other(o) for o in others) \
                    and any(args.get(field) == value for _i, args in entries):
                for _i, args in entries:
                    args[field] = _clean(value)
        elif len(scaled) > n and n >= 1:
            rest = [{k: v for k, v in args.items() if k != field}
                    for _i, args in entries]
            stolen = any(
                field2 != field
                and isinstance(held2, (int, float))
                and any(abs(float(held2) - float(v)) < 1e-9 for v in scaled)
                for call in calls for _n2, args2 in call.items()
                for field2, held2 in args2.items())
            if not stolen and all(r == rest[0] for r in rest):
                made = []
                for value in scaled:
                    args = dict(entries[0][1])
                    args[field] = _clean(value)
                    made.append({name: args})
                if len({call_identity(c) for c in made}) == len(made):
                    calls = made
    calls.sort(key=lambda c: _first_position(c, text))
    return _dedupe_calls(calls)


#: A list separator: a comma (with its conjunction), a semicolon, "and",
#: "or", "plus", "&".  The items between two separators are one list's items.
_LIST_SEP = re.compile(
    r"\s*(?:,\s*(?:and\s+|also\s+|then\s+)?|;\s*|\band\s+|\bor\s+|&\s*)",
    re.I)


# -- rebuilding a repeated request's argument sets ---------------------------
# The engine binds one record and fans it out, but a fan-out can cross-assign
# values ("80 kg" on the "6 feet" call) or leave a set out.  What the sentence
# states is per-ARGUMENT lists; reading each list from its own stretch of text
# and zipping them rebuilds the N tuples.  A list is only taken when the text
# gives it more values than the calls already hold, so a correct call set is
# returned unchanged.

_KIND_HINTS = (
    (("city",), ("place_city",)),
    (("state", "province"), ("place_state",)),
    (("country", "nation"), ("place",)),
    (("location", "place", "address", "origin", "destination", "area"),
     ("place", "place_city", "place_state")),
    (("amount", "price", "cost", "salary", "budget", "fee", "payment",
      "investment", "gain", "loss", "money", "balance", "wage"),
     ("money", "number")),
    (("date", "day", "deadline"), ("date", "temporal")),
    (("time", "hour", "duration"), ("time", "temporal", "number")),
    (("artist", "author", "singer", "band", "performer"), ("artist",)),
    (("movie", "show", "song", "track", "album", "book"), ("title",
                                                          "playlist")),
    (("service", "platform", "provider"), ("service", "artist")),
    (("cuisine", "dish", "food"), ("cuisine", "venue", "type")),
    (("type", "kind", "category", "genre", "criterion"), ("type", "select")),
    (("rating", "score"), ("rating_num",)),
)

#: Kinds so specific that a single span may correct a bound value.
_STRONG_SINGLE = frozenset({
    "place", "place_city", "place_state", "money", "date", "time",
    "temporal", "rating_num", "cuisine", "venue", "service", "artist",
    "playlist", "condition", "temperature", "spatial",
})

#: Typed kinds that may replace a value in a rebuild.  Shape-only spans
#: ("number", "unit", "title", "code") are left out: the figure groups and
#: the anchor lists already read them with their neighbours, and a bare title
#: span is as likely another argument's value as this one's.
_REBUILD_KINDS = frozenset({
    "place", "place_city", "place_state", "money", "date", "time",
    "temporal", "rating_num", "rating_den", "cuisine", "venue", "service",
    "artist", "playlist", "condition", "temperature", "spatial", "type",
    "select", "enum", "bool", "series", "topic", "hobby",
})


def _explicit_kinds(field):
    """The kinds the argument's own name calls for (not the type fallback)."""
    words = set(re.findall(r"[a-z]+", str(field).lower().replace("_", " ")))
    out = []
    for keys, kinds in _KIND_HINTS:
        if words & set(keys):
            out.extend(kinds)
    return set(out)


def value_kinds(field, declared="", description=""):
    """The typed-span kinds an argument may take, most specific first.

    Read from the argument's name first, then its declared JSON type: a
    ``city`` argument takes a place-city span, a ``state`` argument a
    place-state, a ``purchase_amount`` a money span.  The rebuild uses this
    to keep one argument's values out of another's list.
    """
    words = set(re.findall(r"[a-z]+", str(field).lower().replace("_", " ")))
    out = []
    for keys, kinds in _KIND_HINTS:
        if words & set(keys):
            out.extend(k for k in kinds if k not in out)
    base = str(declared or "").lower()
    if base in ("integer", "number", "float"):
        tail = ("number", "year", "unit")
    elif base == "boolean":
        tail = ("bool", "enum")
    elif base in ("array", "list", "tuple"):
        tail = ("list",)
    elif base in ("object", "dict"):
        tail = ("kv", "list")
    else:
        tail = ("type", "enum", "code")
    for k in tail:
        if k not in out:
            out.append(k)
    return tuple(out)


def _same_value(a, b):
    """Whether two bound values are the same value (numbers by magnitude)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or str(a).lower() == str(b).lower()
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-9
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    return str(a).strip().lower() == str(b).strip().lower()


def _contains_value(whole, part):
    """Whether one value's text contains another's ("Maroon 5" / "Maroon")."""
    w, p = str(whole).strip().lower(), str(part).strip().lower()
    return bool(p) and p != w and p in w


def _ordered_values(values, text):
    """Distinct non-empty values, in the order the text states them."""
    out = []
    for value in values or ():
        if value in (None, "", [], {}):
            continue
        if any(_same_value(value, kept) for kept in out):
            continue
        out.append(value)
    out.sort(key=lambda v: (value_position(text, v) is None,
                            value_position(text, v) or 0))
    return out


def _group_values(group, held):
    """A figure group's values, percent-scaled when the field holds ratios."""
    values = [_clean(v) for v in group.get("values") or ()]
    if (group.get("unit") or "") == "%":
        nums = [h for h in held or () if isinstance(h, (int, float))
                and not isinstance(h, bool)]
        if nums and all(abs(float(h)) <= 1 for h in nums):
            return [v / 100.0 for v in values]
    return values


def _numish(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _anchored_items(text, anchors, cap=8):
    """Items of the list a field's anchor introduces, or [].

    "the protein sequence of human HbA1c, normal hemoglobin, and rat
    hemoglobin and their 3D models" is three items after the ``protein``
    anchor: the coordination run is read up to the first segment that opens
    with a context word ("their", "with", "on", ...), which introduces the
    next thing rather than another item.  Every anchor mention is tried and
    the richest list wins - an anchor word may sit in prose ("songs from the
    artists Taylor Swift") before the list itself.
    """
    low = (text or "").lower()
    spots = []
    for word in sorted(anchors or (), key=len, reverse=True):
        if len(word) < 3:
            continue
        spots += [m.end() for m in re.finditer(r"\b%s\b" % re.escape(word),
                                              low)]
    if not spots:
        return []
    labels = set(anchors or ()) | _ANCHOR_STOP | {
        "from", "of", "for", "with", "in", "on", "at", "to", "by", "into",
        "the", "a", "an"}
    best = None
    for start in spots:
        rest = text[start:]
        cut = re.search(r"[.;!?]", rest)
        rest = rest[:cut.start()] if cut else rest
        lead = re.match(r"[\s\w'\u2019-]{0,40}?\b(?:of|for|is|are|:)\s+",
                        rest, re.I)
        if lead:
            rest = rest[lead.end():]
        items = [a.strip(" '\"") for a in _LIST_SEP.split(rest)
                 if a.strip(" '\"")]
        kept = []
        context = {"with", "on", "at", "in", "for", "by", "using", "from",
                   "to", "their", "its", "his", "her", "this", "these",
                   "those", "respectively"}
        for item in items:
            raw_first = (item.split() or [""])[0].lower().strip(",'")
            if kept and raw_first in context:
                break
            words = item.split()
            while words and words[0].lower().strip(",'") in labels:
                words.pop(0)
            item = " ".join(words)
            if not item:
                continue
            if len(item.split()) > 6 or len(item) > 60:
                break
            kept.append(item)
            if len(kept) >= cap:
                break
        key = (len(kept), -sum(len(k) for k in kept))
        if best is None or key > best[0]:
            best = (key, kept)
    return best[1] if best else []


def _typed_list(got, held, text, repeat=False):
    """The typed spans one argument takes, one reading per held value.

    With values already bound, a span is only kept when it reads one of
    them (exactly, or as a longer/shorter spelling of the same name): a
    typed span nobody bound is a different argument's value.  ``repeat``
    relaxes that for a request that states one call several times: when
    every bound value is among the spans, the longer span list is the
    argument's stated list ("in 'New York' and from 'San Francisco'").  A
    field the sentence names several times is repeated, not corrected.
    Without bound values the tight spans win - a long span containing
    another candidate is a union of them, not one value.
    """
    if held:
        picks = []
        for value in held:
            best = None
            for cand in got:
                if _same_value(cand, value):
                    rank = 3
                elif _contains_value(cand, value) or _contains_value(value, cand):
                    rank = 2
                else:
                    rank = 0
                if not rank:
                    continue
                key = (rank, len(str(cand)))
                if best is None or key > best[0]:
                    best = (key, cand)
            if best:
                picks.append(best[1])
        if repeat and len(got) > len(held) and all(
                any(_same_value(h, g) for g in got) for h in held):
            # a request stated several times may name one argument several
            # times: every bound value is exactly in the span list, so the
            # longer list is the argument's stated list
            return got
        got = _ordered_values(picks, text)
        return got if len(got) >= 2 else []
    kept = []
    for cand in sorted(got, key=lambda g: (len(str(g)),
                                          value_position(text, g) or 0)):
        if any(_contains_value(cand, k) or _contains_value(k, cand)
               for k in kept):
            continue
        kept.append(cand)
    kept.sort(key=lambda g: value_position(text, g) or 0)
    return kept


def _plausible(values, held):
    """Whether a stated value list can be this field's values.

    A list is plausible when it holds a value already bound to the field, or
    when its figures are the same scale as the bound ones (a 1000 figure is
    not an interest rate bound as 0.05).  An empty bound list is plausible:
    the field is simply not filled yet.
    """
    if not held:
        return True
    if any(any(_same_value(v, h) for h in held) for v in values):
        return True
    nums = [float(v) for v in values if _numish(v)]
    bound = [float(h) for h in held if _numish(h)]
    if nums and bound and len(nums) == len(values):
        lo = min(abs(x) for x in nums + bound if x) or 1.0
        hi = max(abs(x) for x in nums + bound)
        return hi / lo <= 1000.0
    return any(_contains_value(v, h) or _contains_value(h, v)
               for v in values for h in held)


_DESCRIBED = re.compile(
    r"(?:can be|possible values?|allowed values?|one of|either|e\.g\.|"
    r"such as|options?)\s*:?\s*([^.;)]{2,120})", re.I)


def _described_values(description, text):
    """Values an argument's own description enumerates and the text states.

    BFCL schemas often close a field in prose ("It can be length, width or
    diagonal", "E.g. Painting, Sculpture"): the stated members of that set
    are the field's values when the sentence names them.
    """
    if not description or not text:
        return []
    out = []
    for m in _DESCRIBED.finditer(str(description)):
        chunk = re.split(r"\b(?:default|if|when|and returns)\b", m.group(1),
                         maxsplit=1, flags=re.I)[0]
        for atom in re.split(r",\s*|\s+or\s+|\s*/\s*|\s+and\s+", chunk):
            atom = atom.strip(" '\"().")
            if not atom or len(atom.split()) > 4:
                continue
            if re.search(r"(?<!\w)%s(?!\w)" % re.escape(atom), text, re.I):
                out.append(atom)
    return _ordered_values(out, text)


def _claim_groups(groups, fields, held):
    """Assign each figure group to the one field that can hold all of it.

    A group is only claimed when exactly one field's bound values are all in
    it (a group shared by two fields is a merged run, not one field's list),
    and a claim is only kept when the group is plausible for that field.
    """
    claims = {}
    for group in groups:
        owners = []
        for field in fields:
            vals = held[field]
            if not vals or not all(_numish(v) for v in vals):
                continue
            scaled = _group_values(group, vals)
            if not all(any(_same_value(v, x) for x in scaled) for v in vals):
                continue
            if group.get("merged") and len(vals) < len(scaled) - 1:
                # a unit-merged run is several fields' figures until the
                # bound values prove almost all of it is one field's
                continue
            if _plausible(scaled, vals):
                owners.append((field, scaled))
        if len({o[0] for o in owners}) == 1 and owners:
            field, scaled = owners[0]
            if len(scaled) > len(claims.get(field, [])):
                claims[field] = scaled
    return claims


def rebuild_call_sets(calls, text, fields, typed=None, meta=None, types=None,
                      enums=None, repeat=False):
    """Re-pair a repeated request's calls from the values the text states.

    ``calls`` are the engine's records of one function, ``fields`` the
    arguments they carry, ``typed`` the sentence's typed candidate spans
    (``{"kind", "value", "start", "end"}``), ``meta`` a description per
    argument, ``types`` its declared JSON type and ``enums`` its closed set.
    Each argument's stated values are read from its own evidence - a figure
    group that holds the values already bound to it, the figures next to its
    anchor word, typed spans it accepts - and the longest coherent lists are
    zipped positionally with singletons broadcast.  Nothing is invented: a
    value no reader found is never added.
    """
    calls = [json.loads(json.dumps(c, default=str)) for c in calls or ()]
    if not calls:
        return calls
    fields = [f for f in fields or () if not str(f).startswith("_")]
    if not fields:
        return calls
    types = types or {}
    meta = meta or {}
    held = {f: _ordered_values(
        [args.get(f) for call in calls for args in call.values() if f in args],
        text) for f in fields}
    lists = {}

    # 1. figure groups: a run holding every value already bound to one field
    #    is that field's list; a value another field's list holds is pruned
    #    from this one (the "60" of "60 kg" is not a height).
    groups = occurrence_groups(text)
    for _round in range(3):
        claims = _claim_groups(groups, fields, held)
        changed = False
        for field, vals in claims.items():
            if len(vals) > len(held[field]):
                held[field] = vals
                changed = True
        for field, vals in claims.items():
            for other in fields:
                if other == field:
                    continue
                pruned = [v for v in held[other]
                          if not any(_same_value(v, x) for x in vals)]
                if pruned != held[other]:
                    held[other] = pruned or held[other][:1]
                    changed = True
        if not changed:
            break

    # 2. anchor-adjacent figures: each figure group goes to the field whose
    #    own word is nearest ("sample size of 50 ... 150"), and only when
    #    that field is unambiguous - "year" names payment_per_year and years
    #    both, so the mention alone cannot decide.
    anchors = {f: anchor_words(f, meta.get(f, "")) for f in fields}
    # a word in several arguments' own names ("sample" of sample_size and
    # sample_mean) names none of them: only words unique to one name stay
    name_words = {f: anchor_words(f) for f in fields}
    seen = {}
    for words in name_words.values():
        for word in words:
            seen[word] = seen.get(word, 0) + 1
    shared = {word for word, n in seen.items() if n > 1}
    anchors = {f: words - shared for f, words in anchors.items()}
    spots = {}
    for field in fields:
        hits = []
        for word in anchors[field]:
            hits += [m.start() for m in
                     re.finditer(r"\b%s\b" % re.escape(word), text or "",
                                 re.I)]
        spots[field] = hits
    collected = {}
    for group in groups:
        start_pos, end_pos = group["spans"][0][0], group["spans"][-1][1]
        before = (text or "")[:start_pos].rstrip()
        if before and before[-1] in "^/*":
            # an exponent or a denominator ("m/s^2", "x^2") is part of an
            # expression, not an argument set of its own
            continue
        ranked = sorted(
            (min(abs(pos - start_pos), abs(pos - end_pos)), field, pos)
            for field, hits in spots.items() for pos in hits)
        if not ranked:
            continue
        if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
            continue
        holders = {f for f in fields
                   if any(any(_same_value(v, h) for h in held[f])
                          for v in _group_values(group, held[f]))}
        if len(holders) > 1:
            # the run holds values of two arguments: it is several lists
            # merged by a shared unit, not this argument's list
            continue
        if holders:
            # a figure already bound to one argument belongs to it, whatever
            # anchor happens to be nearer
            field = next(iter(holders))
            pos = start_pos
        else:
            field = ranked[0][1]
            pos = ranked[0][2]
        vals = _group_values(group, held[field])
        if group.get("merged") or start_pos < pos < end_pos:
            # a unit-merged run, or an anchor inside one ("length 7 and
            # breadth 3"): only the figure nearest the anchor is this field's
            near = min(group["spans"],
                       key=lambda sp: min(abs(sp[0] - pos), abs(sp[1] - pos)))
            index = group["spans"].index(near)
            vals = vals[index:index + 1]
        collected.setdefault(field, []).extend(vals)
    for field, vals in collected.items():
        vals = _ordered_values(vals, text)
        if len(vals) >= 2 and len(vals) > len(held[field]):
            lists[field] = vals
        elif len(vals) == 1 and held[field] \
                and all(_numish(v) for v in held[field]) \
                and _plausible(vals, held[field]) \
                and not _same_value(vals[0], held[field][0]):
            lists[field] = vals

    # 3. a closed set (schema enum) stated in the sentence
    for field in fields:
        allowed = [str(x) for x in (enums or {}).get(field) or ()]
        stated = [x for x in allowed
                  if re.search(r"(?<!\w)%s(?!\w)" % re.escape(x), text or "",
                               re.I)]
        if len(stated) >= 2:
            lists.setdefault(field, stated)

    # 4. typed spans: place-city for a city, money for an amount, ...
    # 3b. values enumerated by the argument's own description ("can be
    #     length, width or diagonal") that the sentence states
    for field in fields:
        if field in lists or held[field]:
            continue
        got = _described_values(meta.get(field, ""), text)
        if len(got) >= 2:
            lists[field] = got

    for field in fields:
        if field in lists or not typed:
            continue
        declared = str(types.get(field) or "").lower()
        if held[field] and all(_numish(v) for v in held[field]) \
                and declared not in ("array", "list", "tuple"):
            continue
        explicit = _explicit_kinds(field)
        kinds = value_kinds(field, types.get(field, ""), meta.get(field, ""))
        cands = [c for c in typed if c.get("kind") in kinds
                 and (c.get("kind") in _REBUILD_KINDS
                      or c.get("kind") in explicit)]
        # one reading per stretch of text: a better-ranked span wins an
        # overlap, and a shorter reading wins a tie ("5 pm" over "at 5 pm").
        kept = []
        for cand in sorted(cands, key=lambda c: (
                kinds.index(c["kind"]) if c["kind"] in kinds else len(kinds),
                ((c.get("end") or 0) - (c.get("start") or 0)),
                -float(c.get("score") or 0.0),
                c.get("start") or 0)):
            start, end = cand.get("start") or 0, cand.get("end") or 0
            if any(start < k.get("end", 0) and k.get("start", 0) < end
                   for k in kept):
                continue
            kept.append(cand)
        kept.sort(key=lambda c: c.get("start") or 0)
        got = _ordered_values([c["value"] for c in kept], text)
        if declared in ("array", "list", "tuple") and len(got) >= 2:
            # an array argument takes a list per call; each stated item is a
            # one-item list unless the reader already grouped them
            if all(not isinstance(g, list) for g in got):
                got = [[g] for g in got]
        else:
            got = _typed_list(got, held[field], text, repeat=repeat)
        if len(got) >= 2 and (
                len(got) > len(held[field])
                or any(not any(_same_value(v, g) for g in got)
                       for v in held[field])):
            lists[field] = got
        elif len(got) == 1 and kept \
                and kept[0].get("kind") in _STRONG_SINGLE \
                and held[field] and not _plausible(got, held[field]):
            # the bound value is not even the same kind of thing as the one
            # typed span the sentence states ("To Die" for a place).  Only a
            # semantic kind may correct: a bare "type"/"code" reading is as
            # likely another argument's value.
            lists[field] = got

    # 5. free-form names after the anchor: the extractor often binds the
    #    request's verb ("Get") where the sentence states a list of names.
    for field in fields:
        if field in lists or not held[field]:
            continue
        if not all(isinstance(v, str) for v in held[field]):
            continue
        got = _anchored_items(text, anchors[field])
        if len(got) >= 2:
            lists[field] = got

    # a value claimed by another argument's list is not this argument's:
    # "10, 20 and 30 years" holds 10 even though it was first bound as payment.
    for field in list(lists):
        others = [v for other, vals in lists.items() if other != field
                  for v in vals]
        kept = [v for v in held[field]
                if not any(_same_value(v, o) for o in others)]
        held[field] = kept or held[field][:1]

    count = max([len(lists.get(f) or held[f]) for f in fields] or [1])
    if count < 2:
        return calls
    for field, vals in lists.items():
        if len(vals) not in (1, count):
            lists[field] = vals[:1] if len(vals) < count else vals[:count]
    rows = []
    for index in range(count):
        args = {}
        for field in fields:
            vals = lists.get(field) or held[field]
            if not vals:
                continue
            args[field] = vals[index] if len(vals) == count else vals[0]
        rows.append(args)
    name = next(iter(calls[0]))
    out = [{name: args} for args in rows if args]
    out.sort(key=lambda c: _first_position(c, text))
    return _dedupe_calls(out)


def _list_atoms(span):
    """The items of a stated list, keeping a digit-bearing name whole.

    "Taylor Swift and Maroon 5" is two artists, and the "5" belongs to the
    second name: splitting on the separator never splits a name from the
    figure that follows it, because the figure is not a separator.
    """
    atoms = [a.strip(" '\"") for a in
             re.split(r"\s*(?:,|;|&|\band\b)\s*", span or "", flags=re.I)]
    return [a for a in atoms if a]


def respectively_calls(query, spec, arg_map, name):
    """Calls from a "respectively" request: lists paired by position.

    "Taylor Swift and Maroon 5, with 20 and 15 minutes respectively" states
    two calls whose items correspond by position: the first artist with the
    first duration.  Each field's list is read from its own stretch of the
    sentence (the words after its anchor), numbers are grouped by the unit
    they share, and the lists are zipped with singletons broadcast.  Only
    spans before "respectively" take part: the word itself introduces the
    correspondence.
    """
    low = (query or "").lower()
    if "respectively" not in low:
        return []
    head = query[:low.rindex("respectively")]
    meta = (spec or {}).get("field_meta") or {}
    anchors, num_anchors, kinds = {}, {}, {}
    for arg, field in (arg_map or {}).items():
        decl = str(((spec or {}).get("fields") or {}).get(field, ""))
        kind, _, anch = decl.partition("@")
        # the argument's own name locates its list; description words are
        # prose ("songs", "play") that appear before the list and would
        # swallow it.  Numbers are different: their unit ("20 minutes") is
        # often only in the description, so numeric attribution keeps it.
        anchors[arg] = anchor_words(anch or arg) | anchor_words(arg)
        num_anchors[arg] = anchors[arg] | anchor_words(
            arg, (meta.get(field) or {}).get("description", ""))
        kinds[arg] = kind
    spots = {}
    for arg, words in anchors.items():
        pat = re.compile(r"\b(?:%s)\b" % "|".join(
            re.escape(w) for w in sorted(words, key=len, reverse=True)))
        found = [m.start() for m in pat.finditer(head.lower())]
        if found:
            spots[arg] = found[0]
    lists = {}
    for arg in spots:
        if kinds.get(arg) not in ("value", "keyword"):
            continue
        start = spots[arg]
        ends = [p for _a, p in spots.items() if p > start]
        ends += [m.start() for m in re.finditer(r"[,;]", head) if m.start() > start]
        end = min(ends or [len(head)])
        span = head[start:end]
        atoms = _list_atoms(span)
        if atoms:
            # the anchor word opens the list ("artists Taylor Swift ..."):
            # it is the field's label, not its first item
            words = atoms[0].split()
            while words and words[0].lower() in anchors.get(arg, ()):
                words.pop(0)
            atoms[0] = " ".join(words)
            atoms = [a for a in atoms if a]
        if len(atoms) >= 2:
            lists[arg] = atoms
    unowned = []
    for group in occurrence_groups(head):
        if len(group["values"]) < 2:
            continue
        owner = attribute_value(group["spans"][0][0], head, num_anchors)
        if owner and kinds.get(owner) == "number" and owner not in lists:
            lists[owner] = [_clean(v) for v in group["values"]]
        else:
            unowned.append(group)
    # a lone numeric list and a lone numeric argument that no word named:
    # the correspondence itself says they belong together
    free = [a for a in anchors if kinds.get(a) == "number" and a not in lists]
    if len(unowned) == 1 and len(free) == 1:
        lists[free[0]] = [_clean(v) for v in unowned[0]["values"]]
    if not lists or max(len(v) for v in lists.values()) < 2:
        return []
    rows = pair_lists(lists)
    return [{name: row} for row in rows]


def numeric_order_fill(query, spec, arg_map, name, cap=8):
    """Calls enumerated by assigning stated figures to numeric fields.

    The last-resort planner for a request the extractor could not bind at
    all: when the sentence states a sequence of figures and the function
    declares a sequence of numeric arguments, the figures are the argument
    sets in order - the reader states them the way the schema lists them
    ("two side lengths: 3 and 4, 5 and 12" is (a=3, b=4), (a=5, b=12)).
    A field a figure did not fill is inherited from the previous set (a
    shared unit or context).  Only required, numeric arguments take part;
    a set that stays incomplete ends the enumeration, so nothing is
    invented past what the sentence states.

    This is a fallback, not a replacement: it runs only when the ordinary
    extraction produced no call at all.
    """
    params = (spec or {}).get("parameters") or {}
    props = params.get("properties") or {}
    required = params.get("required") or []
    order = [arg for arg in props if arg in required
             and arg_map.get(arg) in (spec.get("fields") or {})
             and str((spec.get("fields") or {}).get(arg_map[arg], ""))
             .split("@", 1)[0] == "number"]
    numbers = [v for _p, _e, v, _pc in numeric_occurrences(query)]
    if not order or not numbers:
        return []
    calls, previous = [], {}
    for start in range(0, min(len(numbers), int(cap) * len(order)),
                       len(order)):
        args = {}
        for arg, value in zip(order, numbers[start:start + len(order)]):
            args[arg] = int(value) if float(value).is_integer() else value
        for arg in order:
            if arg not in args and previous.get(arg) is not None:
                args[arg] = previous[arg]
        if any(arg not in args for arg in order):
            break
        calls.append({name: args})
        previous = args
    out, seen = [], set()
    for call in calls:
        sig = call_identity(call)
        if sig not in seen:
            seen.add(sig)
            out.append(call)
    return out


def repeat_call(previous, tail, spec):
    """The call a continuation states: the previous arguments restated.

    "..., then repeat with a change in time of 10 seconds" changes one
    argument and inherits the rest.  A value in the tail is attributed to
    the field whose anchor is nearest, and only fields the previous call
    already declares are overridden.  Returns None when the tail states
    nothing attributable - the caller then keeps the previous call alone.
    """
    if not previous or not tail:
        return None
    (name, args), = previous.items()
    meta = (spec or {}).get("field_meta") or {}
    anchors = {field: anchor_words(field, (meta.get(field) or {}).get(
        "description", "")) for field in args}
    changed = {}
    for pos, value in numeric_readings(tail):
        owner = attribute_value(pos, tail, anchors)
        if owner in args:
            changed[owner] = int(value) if float(value).is_integer() else value
    for m in re.finditer(r"['\"]([^'\"]{2,})['\"]", tail):
        owner = attribute_value(m.start(1), tail, anchors)
        if owner in args:
            changed[owner] = m.group(1)
    if not changed:
        return None
    new_args = dict(args)
    new_args.update(changed)
    return {name: new_args}


# -- typed candidate binding -------------------------------------------------
# A candidate is a span the sentence states with a type:
# ``{"kind", "value", "start", "end", "score"}``.  Binding assigns one
# candidate per declared field by type compatibility.  The rule that keeps it
# from inventing arguments: a field is filled only when its evidence clears a
# threshold, and an ambiguous tie is an abstention, not a coin flip.  Optional
# fields have the higher bar, because a call that omits an optional argument
# is still the call the author specified.

def bind_candidates(candidates, fields, accept, required=(), min_score=1.0,
                    optional_min=2.0, anchor_ok=None, compatible=None,
                    strong=None, optional_requires_evidence=False):
    """Bind typed spans to declared fields, abstaining on weak evidence.

    ``accept`` maps a field to the candidate kinds it may take, in priority
    order.  ``required`` names the fields whose absence breaks the call, so
    they use ``min_score``; every other field uses ``optional_min`` unless
    ``anchor_ok(field, candidate)`` says the sentence names that field next
    to the span.  ``compatible(field, candidate)`` is an extra type check.

    Returns ``{"bindings": {field: candidate}, "abstained": [...]}``; each
    abstention names the field, why it was refused and the candidate it
    refused, so a trace can show the decision instead of a silent omission.
    """
    required = {str(f) for f in required or ()}
    cands = [dict(c) for c in candidates or ()]
    used = set()
    bindings = {}
    abstained = []

    def key(c):
        return (str(c.get("value", "")).lower(), c.get("start"),
                c.get("end"))

    for field in fields or ():
        kinds = list(accept.get(field) or ())
        if not kinds:
            continue
        # a span already bound to another field is spoken for: it is not a
        # rival reading of this field, it is the previous field's answer.
        pool = [c for c in cands if c.get("kind") in kinds
                and key(c) not in used
                and (compatible is None or compatible(field, c))]
        if not pool:
            abstained.append({"field": field, "reason": "no_typed_candidate",
                              "required": field in required})
            continue
        def rank(c):
            """Order by kind, then evidence: score plus anchor proximity.

            Two spans of the same kind and score are not a tie when only one
            of them sits next to the field's own anchor word - the sentence
            said which field that span is for, so the anchored one is first.
            """
            bonus = (float(anchor_ok(field, c) or 0.0)
                     if anchor_ok is not None else 0.0)
            return (kinds.index(c["kind"]),
                    -(float(c.get("score") or 0.0) + bonus),
                    c.get("start") or 0, c.get("end") or 0)

        pool.sort(key=rank)
        best = pool[0]
        rival = next((c for c in pool[1:]
                      if c.get("kind") == best["kind"]
                      and key(c) != key(best)
                      and rank(c)[:2] == rank(best)[:2]), None)
        threshold = min_score
        if field not in required \
                and not (anchor_ok is not None and anchor_ok(field, best)) \
                and not (strong is not None and strong(best)):
            # an optional argument is only bound when the sentence names it
            # (its anchor is beside the span) or the span is self-evidently
            # that argument (a declared enum member, an explicit quotation):
            # otherwise an omission is the honest answer.
            threshold = (float("inf") if optional_requires_evidence
                         else optional_min)
        if float(best.get("score") or 0.0) < threshold:
            abstained.append({"field": field, "reason": "low_confidence",
                              "required": field in required,
                              "kind": best["kind"],
                              "score": best.get("score"),
                              "rejected": best.get("value")})
            continue
        if rival is not None:
            abstained.append({"field": field, "reason": "ambiguous_span",
                              "required": field in required,
                              "kind": best["kind"],
                              "score": best.get("score"),
                              "rejected": best.get("value")})
            continue
        if key(best) in used:
            abstained.append({"field": field, "reason": "span_already_bound",
                              "required": field in required,
                              "kind": best["kind"],
                              "score": best.get("score"),
                              "rejected": best.get("value")})
            continue
        bindings[field] = best
        used.add(key(best))
    return {"bindings": bindings, "abstained": abstained}
