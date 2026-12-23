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
