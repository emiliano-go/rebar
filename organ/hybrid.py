"""Hybrid slot filling: the model proposes the template, the organ picks the
value as a verbatim span of the source.

A decoder proposal carries two kinds of bytes: template words it memorized
(reliable) and slot values it generated (unreliable - it substitutes a
memorized value for an unseen one, fluoxetine -> ibuprofen, 95% of the time
on the unseen-value control, plan section 2.10). Generating the value is
also where greedy decoding drifts: one wrong byte becomes the next prompt.

So when a slot's generated value is not in the source the person wrote, the
value is re-picked here as a span of that source (organ.spanselect, with the
slot declared from the template's own literals by organ.pointer.declare_for)
and scored by two signals: the template literal that follows the slot,
matched against what follows the span in the source (boundary), and edit
proximity to the model's own value (own - a typo'd value is still evidence
of the intended token, the same tolerance the copy gate allows). A value
already verbatim in the source is never replaced in this pass: the model
may be right and the selector's disagreement is not evidence enough.

The rebuilt proposal goes back through the copy gate unchanged, so the
gate remains the validator and this pass only ever proposes beside it -
the same separation organ.pointer.read documents. Anything that does not
align to a known template, or finds no span, passes through untouched:
the gate then decides as it always did.
"""

from core_py.loud import fell_back as _fell_back
from . import pointer, spanselect
from . import grounding


def _lev(a, b):
    """Edit distance, two rows, columns are bytes of the shorter string."""
    return grounding.edit_distance(a, b)


def align(prop, templates):
    """Split `prop` by the template it instantiates: (segments, values).

    segments is the template's own [('lit', s) | ('slot', name)] list and
    values the substrings the proposal puts in each slot, in order. A
    template aligns when every literal occurs in order (first occurrence,
    shortest slot - the reading the grammar's own segmentation implies)
    and literals cover the proposal's ends. Returns None when no template
    aligns, which is the passthrough case: guessing a segmentation would
    risk rewriting template words as if they were values.
    """
    from .grammar import _segments
    best = None
    for tmpl in templates:
        segs = _segments(tmpl)
        vals, cur, ok = [], 0, True
        slot_at = 0
        for i, (kind, val) in enumerate(segs):
            if kind == "lit":
                at = prop.find(val, cur)
                if at < 0 or (i == 0 and at != 0):
                    ok = False
                    break
                if i > 0 and segs[i - 1][0] == "slot":
                    vals.append(prop[slot_at:at])
                cur = at + len(val)
            else:
                slot_at = cur
        if not ok:
            continue
        if segs and segs[-1][0] == "slot":
            vals.append(prop[slot_at:])
        elif cur != len(prop):
            continue
        if len(vals) != sum(1 for k, _ in segs if k == "slot"):
            continue
        # Most literal coverage wins: a lead-only variant otherwise shadows
        # its anchored siblings, swallowing "amount 999 dollars" into the
        # first slot instead of aligning the amount slot it declares.
        cover = sum(len(v) for k, v in segs if k == "lit")
        if best is None or cover > best[0]:
            best = (cover, segs, vals)
    return (best[1], best[2]) if best else None


def _boundary(source, suffix):
    """Score a span by what follows it in the source: 1 when an occurrence
    is immediately followed by the template's next literal (the source-side
    form of the boundary signal measured at 63.8% first choice), else 0.
    Case-insensitive because the source is the person's words, whose case
    the proposal need not keep."""
    lit = suffix.lower()
    low = source.lower()

    def score(span):
        needle = span.lower()
        at = low.find(needle)
        while at >= 0:
            # left-aligned only: a mid-word occurrence ("a" inside "isla",
            # followed by the suffix) is not this span occurring, and
            # scoring it as one lets fragments win slots they cannot fill
            if at == 0 or not low[at - 1].isalnum():
                if not lit or low.startswith(lit, at + len(needle)):
                    return 1.0
            at = low.find(needle, at + 1)
        return 0.0

    return score


def _gate_passes(value, slot, low, toks):
    """Would the copy gate accept this slot value as-is? Mirrors
    ToolCtl._copy_ok's per-token test: verbatim in the source passes;
    digits must recur verbatim (a bleed like 25 -> 225 is invented);
    alpha tokens pass within edit distance 1 (2 for 6+ letters), which
    is what lets a clean canonical value stand over a typo'd source
    ("milk" over "mlk"). A value the gate accepts is never replaced -
    on typo'd paraphrases the model's clean value beats the source's
    own typo, and replacing it measured -22 exact on intent val."""
    return grounding.value_passes_gate(value, slot.kind, low, toks)


def _tokens(low):
    import re
    return re.findall(r"[a-z0-9:/]+", low)


_STOPWORDS = frozenset("""
a an the to my on in at for of and or is are was were be been being it this
that these those i you we he she they me him her us them do does did done
have has had got get take took off from as with when where what which who
will would should could can may might must not no yes please thanks today
tomorrow yesterday now here there about up down out over under after before
between into onto upon than then so if but because while during by per via
vs etc
""".split())


def _literals_in(segs):
    """The template's own words, which are not candidate slot values.

    A source such as "fluoxetine dose taken at 14:30" contains the template
    word `dose`; without this filter the selector can re-pick that literal as
    the drug name. The same failure produced `shop` from "when you shop" and
    `list` from "onto the list". `_STOPWORDS` also removes function words
    (`a`, `off`, `today`, `got`, `done`) that are never the answer when a
    content-bearing span exists. The original pool is restored if filtering
    would leave nothing, so a source whose only span is a stopword still gets
    the old choice rather than a silent no-op.
    """
    words = set()
    for kind, value in segs:
        if kind == "lit":
            words.update(_tokens(value.lower()))
    return words


def _content_ok(span, literals):
    """Whether a candidate span carries at least one non-literal token."""
    tokens = _tokens(span.lower()) or [span.lower()]
    return any(tok not in literals and tok not in _STOPWORDS for tok in tokens)


def templates_from_specs(specs):
    """Alignment templates derived from registry specs' phrasing tables.

    Each phrasing entry is [lead, {field: anchor}]: the lead carries
    {field} slots, anchors carry {v}. Variants per entry: the lead alone,
    lead + every anchor in dict order (the order decoder_data renders
    canonical sentences), and lead + each single anchor. Rows whose
    fills omit a middle anchor align only when they filled exactly the
    anchored subset a variant names - subset coverage is partial by
    construction, and a miss passes through safely (the copy gate still
    decides). This is what extends slot repair beyond the battery
    canonicals to every registered tool (plans/rebar-benchmarks.md
    step 2).
    """
    out = []
    for spec in specs or []:
        for entry in (spec.get("phrasing") or []):
            if not entry:
                continue
            lead = entry[0]
            anchors = entry[1] if len(entry) > 1 \
                and isinstance(entry[1], dict) else {}
            variants = [lead]
            keys = list(anchors)
            if keys:
                variants.append(lead + " " + " ".join(
                    anchors[k].replace("{v}", "{%s}" % k) for k in keys))
                for k in keys:
                    variants.append(
                        lead + " " + anchors[k].replace("{v}", "{%s}" % k))
            out.extend(variants)
    seen, uniq = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def repair(source, prop, templates, prefer=None, scorer=None):
    """`prop` with gate-failing slot values re-picked from `source`.

    Returns (new_prop, repairs) where repairs lists (old, new) per replaced
    slot. A slot whose value the copy gate would accept as-is (verbatim in
    the source, or - for alpha values - within its edit allowance of a
    source token) is kept; a slot with no candidate span is kept too -
    the copy gate will refuse the proposal downstream, exactly as it
    would have without this pass.

    `scorer(prefix, suffix, span) -> float` is an optional model-side score
    for one candidate (higher is better, the same direction as `own`). With
    it the joint score adds the model's reading of the candidate to the
    organ's own two signals; without it the heuristic is unchanged.
    """
    got = align(prop, templates)
    if got is None or not source:
        return prop, []
    prefer_set = {str(word).lower() for word in (prefer or ())}
    segs, vals = got
    low = source.lower()
    toks = _tokens(low)
    # Opt-in fusion (organ/fusion.py, mode "spans"): the source tokens each
    # slot has already claimed. A span that would spend a token past the
    # source's own count is not a candidate while a distinct one exists -
    # the selector's blind spot the joint budget in organ.contract catches
    # only after the fact, as an abstention.
    from . import fusion as _fusion
    budget = _fusion.on("spans")
    spent = {}

    def _fits(span):
        want = {}
        for tok in _tokens(str(span).lower()):
            want[tok] = want.get(tok, 0) + 1
        return all(spent.get(tok, 0) + n <= toks.count(tok)
                   for tok, n in want.items())

    def _spend(span):
        for tok in _tokens(str(span).lower()):
            spent[tok] = spent.get(tok, 0) + 1

    pre_spent = set()
    if budget:
        # Spend the values the selector will keep before it repairs anything,
        # longest first: a multi-token value is a stronger claim on the
        # source than a one-token fragment of it. Without this order a date
        # could be left with only its tail because an earlier slot had
        # already claimed its first tokens as its own value.
        keep = []
        owner = {}
        vi0 = 0
        for i, (kind, _val) in enumerate(segs):
            if kind != "slot":
                continue
            old0, idx = vals[vi0], vi0
            vi0 += 1
            for tok in set(_tokens(str(old0).lower())):
                owner[tok] = max(owner.get(tok, 0),
                                 len(_tokens(str(old0).lower())))
            prefix0 = segs[i - 1][1] if i > 0 else ""
            suffix0 = segs[i + 1][1] if i + 1 < len(segs) else ""
            slot0 = (pointer.declare_for(prefix0, suffix0, len(source))
                     if old0 else None)
            if old0 and slot0 is not None \
                    and _gate_passes(old0, slot0, low, toks):
                keep.append((len(_tokens(old0)), idx))
        for _n, idx in sorted(keep, reverse=True):
            # A one-token value that is a fragment of another slot's longer
            # value ("12" inside a date) is a misread of that value, not a
            # claim on the source: spending it would leave the real value with
            # only its tail.
            for tok in _tokens(str(vals[idx]).lower()):
                if _n < owner.get(tok, 0):
                    continue
                spent[tok] = spent.get(tok, 0) + 1
            pre_spent.add(idx)

    out, repairs = [], []
    vi = 0
    for i, (kind, val) in enumerate(segs):
        if kind == "lit":
            out.append(val)
            continue
        old = vals[vi]
        vi += 1
        prefix = segs[i - 1][1] if i > 0 else ""
        suffix = segs[i + 1][1] if i + 1 < len(segs) else ""
        new = old
        slot = pointer.declare_for(prefix, suffix, len(source)) if old else None
        if old and slot is not None and not _gate_passes(old, slot, low, toks):
            spans = [s for s in spanselect.candidates(source, slot)
                     if not old.split() or len(s.split()) == len(old.split())]
            if spans and budget:
                spans = [s for s in spans if _fits(s)]
            if spans:
                useful = [s for s in spans if _content_ok(s, _literals_in(segs))]
                if useful:
                    spans = useful
                elif budget:
                    # every remaining candidate is template words or a
                    # stopword: re-picking one would manufacture a plausible
                    # sentence out of the template itself. Keep the model's
                    # value and let the gate decide.
                    spans = []
                def own(s, _old=old):
                    score = -_lev(s.lower(), _old.lower()) / max(
                        len(s), len(_old), 1)
                    if s.lower() in prefer_set:
                        score += 2.0
                    return score
                boundary = _boundary(source, suffix)
                if scorer is not None:
                    model = {}
                    for s in spans:
                        try:
                            model[s] = float(scorer(prefix, suffix, s))
                        except Exception:
                            _fell_back()
                            model = {}
                            break
                    if model:
                        def joint(s, _own=own, _model=model,
                                  _b=boundary):
                            return (_model.get(s, -10.0)
                                    + 0.5 * _b(s) + 0.25 * _own(s))
                        choice = spanselect.choose(
                            source, slot, own=joint, spans=spans)
                        if choice.span is not None and choice.span != old:
                            new = choice.span
                            repairs.append((old, new))
                        if budget and (vi - 1) not in pre_spent:
                            _spend(new)
                        out.append(new)
                        continue
                choice = spanselect.choose(
                    source, slot, own=own,
                    boundary=boundary, spans=spans)
                if choice.span is not None and choice.span != old:
                    new = choice.span
                    repairs.append((old, new))
        if budget and (vi - 1) not in pre_spent:
            _spend(new)
        out.append(new)
    return "".join(out), repairs
