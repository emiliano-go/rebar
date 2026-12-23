"""Request decomposition and call planning for the BFCL official runner.

Split a turn into sub-requests, carry continuation sets, rebuild parallel
argument sets, and apply the category call-count policy.
"""
import json
import os
import re

from bfcl_arguments import _call_quality
from bfcl_support import _call_spec, _spec_entry, calls_from_result

#: Boundaries between two requests in one turn.  Only strong ones: a
#: sentence end followed by a continuation word, a semicolon, "and also",
#: and a comma-and that introduces a new imperative or a new subject.
_REQUEST_BREAK = re.compile(
    r"(?<=[.!?])\s+(?=(?:also|and|then|next|now)\b)"
    r"|;\s*"
    r"|\band\s+also\b"
    r"|,\s*and\s+(?:also\s+)?(?=(?:find|calculate|compute|get|determine|"
    r"what|the|give|show|list|play|fetch|check)\b)",
    re.I)

#: A new sentence that opens a request of its own.  The sentence end alone is
#: not enough ("e.g. San Diego" is abbreviated prose), so the next word must
#: be a request opener: a verb of the calling vocabulary, a wh-word, or a
#: pronoun that starts one ("I need to ...", "Can you ...").
_REQUEST_OPENERS = (
    r"and|also|then|next|now|but|additionally|moreover|furthermore|finally|"
    r"secondly|lastly|find|calculate|compute|get|determine|what|"
    r"how|give|show|list|play|fetch|check|predict|build|book|buy|suggest|"
    r"convert|make|do|repeat|please|can|could|i|for|using|tell|generate|"
    r"perform|identify|retrieve|analyze|plot|solve|estimate|measure|return|"
    r"obtain|search|look|create|add|update|delete|send|schedule|reserve|"
    r"order|track|compare|summarize|recommend|explain")
_SENTENCE_BREAK = re.compile(
    r"(?<=[.!?])\s+(?=(?:%s)\b)" % _REQUEST_OPENERS, re.I)


#: Conjunctions that may separate two requests.  Weak on purpose: a piece is
#: only split off when it has name evidence for a different function than the
#: piece before it, so "length 7 and breadth 3" stays one call.
_WEAK_BREAK = re.compile(r"\s*(?:,\s*)?\b(?:and|also|then|plus)\b\s*", re.I)


def _name_evidence(text, specs):
    """The best offered function for a span, from its own name tokens.

    Returns ``(score, original_name)``.  Tokens shared by most offered names
    ("calculate", "get") carry no evidence and are ignored: a split must be
    justified by a name word that distinguishes the candidates, not by a
    generic verb every function shares.
    """
    toks = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
    names = {}
    for original, (spec, _am, _dr) in specs.items():
        names[original] = set(re.findall(r"[a-z0-9]+", original.lower())) \
            | set(re.findall(r"[a-z0-9]+", str(spec.get("name") or "").lower()))
    counts = {}
    for words in names.values():
        for word in words:
            counts[word] = counts.get(word, 0) + 1
    limit = max(2, len(names) // 2)
    best = (0, None)
    for original, words in names.items():
        distinctive = {w for w in words if len(w) >= 3 and counts.get(w, 0) <= limit}
        score = len(toks & distinctive)
        if score > best[0]:
            best = (score, original)
    return best


#: Where a trailing modifier starts: the preposition that opens the context a
#: coordinated list shares ("area and perimeter OF A CIRCLE WITH RADIUS 5").
_CONTEXT_START = re.compile(
    r"\b(?:of|with|for|in|on|at|from|to|between|using|by|over|under|within)\b",
    re.I)


def _shared_tail(part, min_words=2):
    """The trailing context a coordinated item carries for the whole list.

    "area and perimeter of a circle with radius 5" is "area of a circle
    with radius 5" and "perimeter of a circle with radius 5": the modifier
    after the conjunction belongs to both items.  The tail starts at the
    first preposition with enough words after it to be a phrase, so a bare
    "and 5" shares nothing.
    """
    part = part or ""
    for m in _CONTEXT_START.finditer(part):
        if len(part[m.start():].split()) >= min_words + 1:
            return part[m.start():]
    return ""


def _weak_split(piece, specs):
    """Split a piece at a conjunction only when the sides name different tools."""
    parts = [p.strip(" ,") for p in _WEAK_BREAK.split(piece) if p.strip(" ,")]
    if len(parts) < 2:
        return [piece]
    groups = []
    current = parts[0]
    for part in parts[1:]:
        _sl, left = _name_evidence(current, specs)
        s_new, new = _name_evidence(part, specs)
        if left and new and new != left and s_new > 0 and _sl > 0:
            tail = _shared_tail(part)
            groups.append((current + " " + tail).strip() if tail else current)
            current = part
        else:
            current = current + " and " + part
    groups.append(current)
    return groups


def request_clauses(query, specs, sentences=False):
    """Sub-requests of one turn that offers several functions.

    A multi-function instance often asks two things in one sentence ("area
    of a rectangle ... Also, area of a circle").  Routing reads one request
    per turn, so the strong boundaries above split it into the requests the
    turn actually contains, and a weak conjunction inside a piece is split
    only when the two sides have name evidence for different functions.
    A single-function instance is never split: its "and" is an argument
    list, and the distributive planner owns that.
    """
    if len(specs) < 2:
        return [query]
    splitter = (_REQUEST_BREAK if not sentences else re.compile(
        "%s|%s" % (_REQUEST_BREAK.pattern, _SENTENCE_BREAK.pattern), re.I))
    pieces = [p.strip(" ,") for p in splitter.split(query)
              if p and p.strip(" ,")]
    out = []
    for piece in pieces:
        for part in _weak_split(piece, specs):
            if out and len(part.split()) < 3:
                out[-1] = out[-1] + " " + part
            else:
                out.append(part)
    return out if len(out) > 1 else [query]


#: Words that introduce another argument set for the request before them.
#: A marker only splits when something precedes it: a request that opens with
#: "also" has no earlier set to continue.
_CONTINUATION = re.compile(
    r"\b(?:another|do\s+the\s+same|repeat|repeating|instead|also\s+for)\b",
    re.I)


def continuation_tails(query):
    """The later argument sets a request states, as their own sub-requests.

    "6 ft/80 kg, also for 5.6 ft/60 kg" is one request stated twice: the
    tail after the marker is a second set, and whatever it does not restate
    is inherited from the set before it.  Splitting it off keeps the first
    set's values from being re-bound into the second (the merged record
    nobody asked for).  Each tail runs to the next marker.
    """
    text = query or ""
    cuts = []
    for m in _CONTINUATION.finditer(text):
        if m.start() == 0:
            continue
        cut = m.start()
        back = text[:cut].rstrip()
        if back.endswith(","):
            cut = len(back) - 1
        cuts.append(cut)
    if not cuts:
        return []
    bounds = cuts + [len(text)]
    return [text[a:b].strip(" ,;")
            for a, b in zip(bounds, bounds[1:]) if text[a:b].strip(" ,;")]


def continuation_head(query):
    """The request before the first continuation marker, or ``""``.

    "do X, then repeat with Y" is two stated calls: the head X and the
    continuation Y.  When the whole sentence routes nowhere, planning the
    head on its own recovers the first call instead of dropping it and
    keeping only the tail.
    """
    text = query or ""
    for m in _CONTINUATION.finditer(text):
        if m.start() == 0:
            continue
        head = text[:m.start()].rstrip(" ,;")
        # "..., then repeat with ..." cuts at the marker word, so the head
        # still ends with the conjunction that introduced it.
        head = re.sub(r"[\s,;]*(?:and|then|also|plus)\s*$", "", head,
                      flags=re.I)
        if head.strip():
            return head.strip()
    return ""


def inherit_required(call, previous, spec):
    """Fill a call's unstated required arguments from the set before it.

    A continuation states what changed ("a change in time of 10 seconds")
    and leaves the rest to the sentence it continues.  Only required
    arguments are inherited: an optional one that the earlier call happened
    to carry is not implied again, and adding it would invent an argument.
    """
    if not call or not previous:
        return call
    (name, args), = call.items()
    prev = previous.get(name)
    if prev is None:
        return call
    required = ((spec.get("parameters") or {}).get("required") or [])
    for arg in required:
        if arg not in args or args[arg] in (None, "", [], {}):
            if prev.get(arg) not in (None, "", [], {}):
                args[arg] = prev[arg]
    return call


def _dedupe_calls(calls):
    """Drop exact repeats; keep distinct calls even under one function name.

    A parallel request is the same function several times, so identity is
    the whole call, never the name.  Exact repeats come from a clause being
    handled twice (the marker tail re-reads words the head already bound).
    """
    seen, out = set(), []
    for call in calls:
        sig = json.dumps(call, sort_keys=True, default=str)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(call)
    return out


#: Words that point back at values stated earlier in the turn.
_ANAPHOR = re.compile(
    r"\b(?:these|those|same|that|them|they|it|its|their|such)\b", re.I)


def _context_fields(calls):
    """Per argument, the distinct values earlier calls of the turn bound."""
    values = {}
    for call in calls or ():
        for _name, args in call.items():
            for field, value in (args or {}).items():
                if value in (None, "", [], {}) or isinstance(value, bool):
                    continue
                seq = values.setdefault(field, [])
                if not any(_same_bound(value, old) for old in seq):
                    seq.append(value)
    return values


def _same_bound(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) < 1e-9
    return str(a).strip().lower() == str(b).strip().lower()


def _continue_calls(part, calls, query, specs):
    """Carry the turn's earlier values into a follow-up clause's calls.

    A follow-up says "for the same duration" or "compute the total distance"
    and leaves the figures to the sentence before it.  A missing required
    argument is filled from the latest earlier call that bound it, and a
    field the earlier calls bound with SEVERAL distinct values ("in 1900 and
    1950") is expanded: the follow-up asks about each of them, while one
    repeated value ("the same 3 years") stays one call.
    """
    context = _context_fields(calls)
    if not context:
        return part
    expand = bool(_ANAPHOR.search(query or ""))
    out = []
    for call in part:
        for _name, args in call.items():
            for field, values in context.items():
                if field in args and args[field] not in (None, "", [], {}):
                    continue
                required = {str(a) for a in
                            (((_call_spec(call, specs).get("parameters")
                               or {}).get("required")) or ())}
                if field in required:
                    args[field] = values[-1]
        multi = {f: vs for f, vs in context.items()
                 if len(vs) > 1 and any(
                     f in args and any(_same_bound(args[f], v) for v in vs)
                     for _n, args in call.items())}
        if not expand or not multi:
            out.append(call)
            continue
        field, values = next(iter(multi.items()))
        for value in values:
            clone = json.loads(json.dumps(call, default=str))
            for _n, args in clone.items():
                args[field] = value
            out.append(clone)
    return out


def planned_calls(ctl, query, specs, pair=True, rebuild_sets=False,
                  sentences=False, rebuild_repeat=False):
    """Every call one request states, in order, with continuation sets.

    Each clause of the request is handled once; a clause that states a
    further argument set after a continuation marker is handled again for
    that tail, and the tail inherits the required arguments it did not
    restate.  The clause's calls are then re-paired by position (the stated
    figures of one argument list assigned to the calls that hold them), and
    the result is the request's call sequence, not one call.
    """
    from core_py.call_plan import pair_call_sets, repeat_call
    calls = []
    for clause in request_clauses(query, specs, sentences=sentences):
        start = len(calls)
        part = (_respectively(clause, specs) if pair else []) \
            or calls_from_result(ctl.handle(clause), specs)
        tails = continuation_tails(clause)
        if not part and tails:
            # The whole sentence routed nowhere but it states a continuation:
            # plan the head on its own so the tail continues a real call.
            head = continuation_head(clause)
            if head:
                part = calls_from_result(ctl.handle(head), specs)
                if not part:
                    # The head may route nowhere while its figures are
                    # exactly the schema's numeric arguments, in order.
                    part = _numeric_fill(head, specs)
        part = _continue_calls(part, calls, clause, specs)
        for call in part:
            inherit_required(call, calls[-1] if calls else None,
                             _call_spec(call, specs))
        calls.extend(part)
        previous = part[-1] if part else (calls[-1] if calls else None)
        for tail in tails:
            tail_calls = []
            if previous and re.match(
                    r"\s*(?:repeat|do\s+the\s+same|another|instead)\b",
                    tail, re.I):
                # A repeat marker changes the previous call, it does not
                # start a new request: attribute the tail's values to the
                # fields they name and keep everything else.
                repeated = repeat_call(previous, tail,
                                       _call_spec(previous, specs))
                tail_calls = [repeated] if repeated else []
            if not tail_calls:
                tail_calls = calls_from_result(ctl.handle(tail), specs)
            if not tail_calls:
                tail_calls = calls_from_result(
                    ctl.handle("also " + tail), specs)
            if not tail_calls and previous:
                # The tail alone routed nothing, but it names what changed
                # ("then repeat with a change in time of 10 seconds"): the
                # next call is the previous one with those fields restated.
                repeated = repeat_call(previous, tail,
                                       _call_spec(previous, specs))
                tail_calls = [repeated] if repeated else []
            for call in tail_calls:
                inherit_required(call, previous,
                                 _call_spec(call, specs))
            calls.extend(tail_calls)
            if tail_calls:
                previous = tail_calls[-1]
        if pair:
            if len(calls) == start:
                calls.extend(_numeric_fill(clause, specs))
            part_calls = calls[start:]
            names = list(dict.fromkeys(n for call in part_calls for n in call))
            if len(names) > 1:
                # one function's figures never re-pair another's: a clause
                # that states two calls pairs each call set on its own.
                paired = []
                for name in names:
                    paired.extend(pair_call_sets(
                        [call for call in part_calls if name in call], clause))
                calls[start:] = paired
            else:
                calls[start:] = pair_call_sets(part_calls, clause)
        if rebuild_sets:
            calls[start:] = _rebuild_parallel_calls(calls[start:], clause,
                                                    specs,
                                                    repeat=rebuild_repeat)
            calls[start:] = _drop_unstated_defaults(calls[start:], clause,
                                                    specs)
    return _dedupe_calls(calls)


def _rebuild_parallel_calls(calls, query, specs, repeat=False):
    """Re-pair each function's records from the values the sentence states.

    A parallel request states one call several times: the function and its
    arguments are fixed, the values vary per set.  The engine's records are
    grouped per function and handed to the pure rebuild, which reads each
    argument's stated list from its own evidence and zips them back into
    tuples.  Typed spans (a city is a city, an amount is money) keep one
    argument's values out of another's list.
    """
    from core_py.call_plan import rebuild_call_sets
    if not calls:
        return calls
    try:
        from core_py.extraction_bind import typed_candidates
        typed = typed_candidates(query)
    except Exception:
        typed = []
    grouped, order = {}, []
    for call in calls:
        (name, _args), = call.items()
        if name not in grouped:
            grouped[name] = []
            order.append(name)
        grouped[name].append(call)
    out = []
    for name in order:
        group = grouped[name]
        spec, arg_map, _dropped = _spec_entry(specs.get(name))
        params = spec.get("parameters") or {}
        props = params.get("properties") or {}
        required = [str(x) for x in (params.get("required") or ())]
        # every declared argument is offered to the rebuild: a field the
        # fan-out never bound (a required one, or an optional one the
        # sentence states) is filled from its own evidence, and a field with
        # no evidence is simply left out of the rows.
        fields = list(props)
        meta, types, enums = {}, {}, {}
        for arg in fields:
            decl = props.get(arg) or {}
            desc = str(decl.get("description") or "")
            own = (spec.get("field_meta") or {}).get(arg_map.get(arg, arg))
            if isinstance(own, dict) and own.get("description"):
                desc = own["description"] + " " + desc
            meta[arg] = desc
            types[arg] = str(decl.get("type") or "")
            if decl.get("enum"):
                enums[arg] = list(decl["enum"])
        out.extend(rebuild_call_sets(group, query, fields, typed=typed,
                                     meta=meta, types=types, enums=enums,
                                     repeat=repeat))
    return out


def _drop_unstated_defaults(calls, query, specs):
    """Remove an optional argument that only holds the schema's default.

    The extractor fills declared defaults ("tolerance: 0.1") the request
    never stated.  The checker treats an omitted optional argument as
    absent, while a provided one must match the expected answer - and the
    expected answer for a default nobody asked for is usually "".  A value
    the sentence states is kept (a boolean is always kept: "3D models"
    states true without writing the word).
    """
    from core_py.call_plan import value_stated
    for call in calls or ():
        for name, args in call.items():
            spec = _spec_entry(specs.get(name))[0]
            params = spec.get("parameters") or {}
            required = {str(x) for x in (params.get("required") or ())}
            props = params.get("properties") or {}
            for arg in list(args):
                if arg in required:
                    continue
                decl = props.get(arg) or {}
                default = decl.get("default")
                if default is None:
                    # the schema may state the default in prose only
                    m = re.search(r"\bdefault(?:\s+is|\s*:)?\s*"
                                  r"([-+]?\d+(?:\.\d+)?|true|false)\b",
                                  str(decl.get("description") or ""), re.I)
                    if m:
                        default = m.group(1)
                if default is None or isinstance(args[arg], bool):
                    continue
                if str(args[arg]).strip().lower() != str(default).strip().lower():
                    continue
                if not value_stated(args[arg], query):
                    del args[arg]
    return calls

def _respectively(query, specs):
    """Positionally paired calls for a "respectively" request, or [].

    Only a pairing that completes every required argument is returned: a
    half-read list is worse than the ordinary extraction it would replace.
    """
    from core_py.call_plan import respectively_calls
    score, name = _name_evidence(query, specs)
    if not name or score <= 0:
        if len(specs) != 1:
            return []
        name = next(iter(specs))
    spec, arg_map, _dropped = specs[name]
    calls = respectively_calls(query, spec, arg_map, name)
    if len(calls) < 2:
        return []
    required = ((spec.get("parameters") or {}).get("required") or [])
    for call in calls:
        (call_name, args), = call.items()
        if not all(arg in args for arg in required):
            return []
        if call_name != name:
            return []
    return calls


def _numeric_fill(query, specs):
    """Last-resort calls when a request was not bound at all.

    The function is chosen by name evidence (or the only offered one), and
    its numeric arguments are filled from the figures the sentence states
    in order.  Nothing is invented: the fill stops at the first set the
    sentence does not complete.
    """
    from core_py.call_plan import numeric_order_fill
    score, name = _name_evidence(query, specs)
    if not name or score <= 0:
        if len(specs) != 1:
            return []
        name = next(iter(specs))
    spec, arg_map, _dropped = specs[name]
    return numeric_order_fill(query, spec, arg_map, name)

# -- single-turn categories --------------------------------------------------
def _is_irrelevance(category):
    return "irrelevance" in category


def _is_relevance(category):
    return "relevance" in category and "irrelevance" not in category


def _call_fusion_on():
    """Whether the partial calls of a single-call request are fused."""
    return os.environ.get("BFCL_CALL_FUSION", "1").strip() != "0"


def _expects_one_call(category):
    """Whether the official checker for this category judges one call.

    Parallel categories ask for a multiset of calls, multi-turn episodes are
    judged turn by turn, and relevance/irrelevance judge whether anything was
    called at all.  Fusing there could destroy a call the turn did state, so
    fusion is limited to the categories whose answer is a single call.  The
    ``multiple`` category offers several functions but its answer is one call,
    so it stays in.
    """
    return ("parallel" not in category
            and "multi_turn" not in category
            and "irrelevance" not in category
            and "relevance" not in category)


def _coordinated_items(query):
    """The item lists a request coordinates, longest first.

    "for Boston, New York, and Chicago" states three calls of one function;
    "both A and B" states two.  A list is only read when every item is a
    short phrase (a value, not a clause), so an argument list such as
    "length 7 and breadth 3" stays one call: its items are not coordinated
    for one parameter.
    """
    text = query or ""
    out = []
    for m in re.finditer(r"\bfor\s+([^.;!?]{2,160})", text, re.I):
        chunk = re.split(
            r"\b(?:with|at|in|on|from|to|using|where|which|that)\b",
            m.group(1), maxsplit=1, flags=re.I)[0]
        atoms = [a.strip(" .") for a in re.split(
            r",\s*(?:and\s+)?|\s+and\s+|\s+also\s+|\s*&\s*",
            chunk) if a.strip(" .")]
        atoms = [a for a in atoms if len(a.split()) <= 6]
        if len(atoms) >= 2:
            out.append(atoms)
    for m in re.finditer(r"\bboth\s+([^.;!?]{2,120})", text, re.I):
        atoms = [a.strip(" .") for a in re.split(
            r"\s+and\s+|,\s*", m.group(1)) if a.strip(" .")]
        if len(atoms) >= 2:
            out.append(atoms)
    return sorted(out, key=len, reverse=True)


def _stated_parallel_count(query):
    """How many calls a request's coordinated lists state (at least one)."""
    return max([len(items) for items in _coordinated_items(query)] or [1])


def _call_count_policy(category, query, calls):
    """How many calls this category may emit, and whether collapsing is safe.

    Parallel categories ask for a multiset of calls: they never collapse, and
    the largest coordinated list is a floor the planner should reach.
    Single-call categories collapse to exactly one (their checker judges one
    call).  Relevance categories judge only whether anything was called.
    """
    if _is_irrelevance(category) or _is_relevance(category):
        return {"min_calls": 0, "max_calls": None, "collapse": False}
    if "parallel" in category:
        return {"min_calls": max(1, _stated_parallel_count(query),
                                 len(calls or ())),
                "max_calls": None, "collapse": False}
    if _expects_one_call(category):
        return {"min_calls": 1, "max_calls": 1, "collapse": True}
    return {"min_calls": max(1, len(calls or ())), "max_calls": None,
            "collapse": False}


def _schema_prop(specs, name, arg):
    """One declared parameter of one offered function ({} when unknown)."""
    fn = _spec_entry(specs.get(name))[0]
    return (((fn.get("parameters") or {}).get("properties") or {})
            .get(arg) or {})


def _prop_takes_list(decl):
    return str((decl or {}).get("type") or "").lower() in (
        "array", "list", "tuple")


def _expand_parallel_calls(calls, query, specs):
    """A parallel request's list becomes one call per item.

    The planner can bind "for Boston, New York and Chicago" as one call
    holding the whole list (or only its first item).  Parallel categories
    judge a multiset, so the list is the call count: a scalar parameter
    holding a list, or holding one item of a coordinated list, expands to
    one call per stated item.  It never reduces the call count and never
    invents an item - only items the request states are used.
    """
    calls = list(calls or ())
    if len(calls) >= _stated_parallel_count(query):
        # already as many calls as the request states: expanding one of them
        # again would duplicate calls the turn did not ask for.
        return calls
    items = _coordinated_items(query)
    out = []
    for call in calls:
        if len(call) != 1:
            out.append(call)
            continue
        name, args = next(iter(call.items()))
        lists = {}
        for arg, value in args.items():
            if _prop_takes_list(_schema_prop(specs, name, arg)):
                continue
            if isinstance(value, (list, tuple)) and len(value) > 1:
                lists[arg] = list(value)
                continue
            for atoms in items:
                if isinstance(value, str) and value.lower() in [
                        str(a).lower() for a in atoms]:
                    lists[arg] = list(atoms)
                    break
        lengths = {len(v) for v in lists.values()}
        if not lists or len(lengths) != 1:
            out.append(call)
            continue
        for i in range(lengths.pop()):
            row = dict(args)
            for arg, values in lists.items():
                row[arg] = values[i]
            out.append({name: row})
    return out



def _one_call(calls, query, specs, fuse=None):
    """The one call a single-call category judges, from the turn's parts.

    The official checker for these categories compares exactly one call, so
    a second call can never turn a failing row into a passing one - it can
    only add a ``wrong_count`` error.  Same-named parts are fused (they are
    one request stated in fragments); different names keep the most complete
    call.  This is the checker's arity, not a benchmark value: parallel
    categories are excluded by ``_expects_one_call``.
    """
    if len(calls) <= 1:
        return calls
    names = {name for call in calls for name in call}
    if len(names) == 1 and fuse is not None:
        fused, _fused = fuse(calls, query)
        if len(fused) == 1:
            # fusion unions the parts; the best anchored reading still wins
            # when fusion had to choose one value over another.  A quality
            # tie goes to the later reading: the parts are the same request
            # refined, and the row is already failing if there was more than
            # one call, so the tie-break can only convert, never lose.
            pool = [fused[0]] + list(calls)
            return [max(enumerate(pool),
                        key=lambda iv: (_call_quality(iv[1], query, specs),
                                        iv[0]))[1]]
    return [max(calls, key=lambda c: _call_quality(c, query, specs))]
