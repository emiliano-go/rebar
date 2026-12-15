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

from . import pointer, spanselect


def _lev(a, b):
    """Edit distance, two rows, columns are bytes of the shorter string."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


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
    v = value.lower()
    if slot.kind == "digits":
        return v in toks
    if v in low:
        return True
    reach = 2 if len(value) >= 6 else 1
    if any(_lev(v, t) <= reach for t in toks):
        return True
    # Adjacent transposition counts as one slip at the gate
    # (ToolCtl._swap_within): 'milk' over 'mlik' must pass here too, or
    # hybrid re-picks the typo'd token and un-repairs the decoder's fix
    # (songe/trace/capture suites, 11/12/26).
    for t in toks:
        if len(t) != len(v):
            continue
        diff = [i for i in range(len(v)) if v[i] != t[i]]
        if len(diff) == 2 and diff[1] == diff[0] + 1 \
                and v[diff[0]] == t[diff[1]] and v[diff[1]] == t[diff[0]]:
            return True
    return False


def _tokens(low):
    import re
    return re.findall(r"[a-z0-9:/]+", low)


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


def repair(source, prop, templates, prefer=None):
    """`prop` with gate-failing slot values re-picked from `source`.

    Returns (new_prop, repairs) where repairs lists (old, new) per replaced
    slot. A slot whose value the copy gate would accept as-is (verbatim in
    the source, or - for alpha values - within its edit allowance of a
    source token) is kept; a slot with no candidate span is kept too -
    the copy gate will refuse the proposal downstream, exactly as it
    would have without this pass.
    """
    got = align(prop, templates)
    if got is None or not source:
        return prop, []
    prefer_set = {str(word).lower() for word in (prefer or ())}
    segs, vals = got
    low = source.lower()
    toks = _tokens(low)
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
            if spans:
                def own(s, _old=old):
                    score = -_lev(s.lower(), _old.lower()) / max(
                        len(s), len(_old), 1)
                    if s.lower() in prefer_set:
                        score += 2.0
                    return score
                choice = spanselect.choose(
                    source, slot, own=own,
                    boundary=_boundary(source, suffix), spans=spans)
                if choice.span is not None and choice.span != old:
                    new = choice.span
                    repairs.append((old, new))
        out.append(new)
    return "".join(out), repairs
