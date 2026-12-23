"""Numeric occurrences, figure runs and positional call pairing."""
from __future__ import annotations

import json
import os
import re

from core_py.call_plan_parts.common import (UNSTATED_POSITION,
                                             VALUE_EPS)
from core_py.paths import REPO_ROOT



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


#: Environment override for the built Rust fastpath library.
_FASTPATH_ENV = "REBAR_FASTPATH_LIB"
#: Conventional build output, relative to the repository root.
_FASTPATH_BUILD_REL = os.path.join("core-rs", "target", "release",
                                  "librebar_core.so")

_NUMERIC_LIB = None
_NUMERIC_LIB_TRIED = False


def _numeric_lib():
    """The fastpath Rust library's numeric scan, or None when not built."""
    global _NUMERIC_LIB, _NUMERIC_LIB_TRIED
    if _NUMERIC_LIB_TRIED:
        return _NUMERIC_LIB
    _NUMERIC_LIB_TRIED = True
    import ctypes
    for cand in (os.path.join(REPO_ROOT, _FASTPATH_BUILD_REL),
                 os.environ.get(_FASTPATH_ENV, "").strip()):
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
                if abs(stated - float(value)) < VALUE_EPS:
                    best = start if best is None else min(best, start)
                    break
    return UNSTATED_POSITION if best is None else best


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
                                    _scaled(value, unit, cur))) < VALUE_EPS:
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
                and abs(float(calls[i][key[0]][key[1]]) - float(last)) < VALUE_EPS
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
                                    and abs(float(other) - float(held2)) < VALUE_EPS:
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
                and any(abs(float(held2) - float(v)) < VALUE_EPS for v in scaled)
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
