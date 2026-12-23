"""Planning primitives: completeness, dependencies, loop guard."""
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


#: Tolerance for comparing two stated numbers.
VALUE_EPS = 1e-9
#: Sort position of a value the text does not state (sorts last).
UNSTATED_POSITION = 10 ** 9
