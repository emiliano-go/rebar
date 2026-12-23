"""Rebuilding a repeated request's argument sets from stated lists."""
from __future__ import annotations

import json
import re

from core_py.call_plan_parts.common import VALUE_EPS, pair_lists
from core_py.call_plan_parts.numerics import (_clean, _dedupe_calls,
                                              _first_position, call_identity,
                                              numeric_occurrences,
                                              occurrence_groups)
from core_py.call_plan_parts.text_values import (_ANCHOR_STOP, anchor_words,
                                                 attribute_value,
                                                 numeric_readings,
                                                 value_position)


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
        return abs(float(a) - float(b)) < VALUE_EPS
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
        return hi / lo <= _MAX_SCALE_RATIO
    return any(_contains_value(v, h) or _contains_value(h, v)
               for v in values for h in held)


#: A figure scale ratio above this is two different fields, not one list.
_MAX_SCALE_RATIO = 1000.0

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
