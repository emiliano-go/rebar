"""Organ-model fusion: opt-in crossings between retrieval and the decoder.

The organ and the decoder are separate systems on purpose (docs/architecture/
layers.md): retrieval returns evidence, the decoder only proposes a canonical
rephrasing, and the gates replay the proposal. This module is the experiment
that asks whether a deeper crossing is actually useful, and every crossing is
behind one switch so an unmeasured behaviour never becomes the default.

    REBAR_ORGAN_MODEL_FUSION unset, "", 0, off, none, false -> every existing
    path is byte-identical. Otherwise a comma (or semicolon) list of modes:

      route  the organ's dense retrieval ranks the decoder's template set
             before constrained decode, across actions of the routed tool
             instead of only the action the deterministic hint named. The
             model still decodes under the grammar and the contract/copy
             gate still verify the proposal.
      score  at a value slot the organ proposes verbatim spans and the
             model scores each candidate continuation; the joint score
             chooses. Falls back to the existing heuristic when the model
             cannot score (no checkpoint, no template).
      veto   a repaired slot value that duplicates another filled slot is
             refused: the model's own two fields disagree, and neither the
             copy gate (each value is in the source) nor the span selector
             (each span is verbatim) can see the disagreement alone.

`all` (or `1`, `on`, `true`, `yes`) turns every mode on.

What the crossings measured (18/12/2026, AMD Ryzen host, Rust decoder, the
shipped intent arm, `tool_system/args_battery.py` with `REBAR_DECODER=1`):

    arm             recall    precision   median wall
    off             111/113   10/11       1627 ms
    veto            111/113   11/11       1614 ms
    route           111/113    9/11        ~1670 ms
    score           111/113   10/11       1760 ms

`veto` removed the one leak it was written for ("remember that my wifi" was
answered as `my wifi is wifi` - the selector re-picked the subject as the
value, and both values were grounded). `route` fixed nothing and added a leak
of the same shape; its premise is also weaker than it looked: the two
remaining battery misses never reach the decoder at all (the extraction path
answers them first), so conditioning the decoder cannot repair them. `score`
changed no choice and paid a model forward per candidate. On BFCL v3
(simple + irrelevance, 399 + 240 turns) every arm was identical to off:
route 252/399, action 192/399, args 63/399, irrelevance 212/240. The veto is
therefore kept opt-in, not default: one fixed leak is not a distribution, and
two slots may legitimately carry the same value.
"""
import os

MODES = ("route", "score", "veto")

_OFF = frozenset()


def modes():
    """The modes this process enables, parsed once per call (env is live)."""
    raw = os.environ.get("REBAR_ORGAN_MODEL_FUSION", "")
    low = raw.strip().lower()
    if low in ("", "0", "off", "none", "false"):
        return _OFF
    out = set()
    for part in raw.replace(";", ",").split(","):
        p = part.strip().lower()
        if p in ("1", "on", "all", "true", "yes"):
            out.update(MODES)
        elif p in MODES:
            out.add(p)
    return frozenset(out)


def on(mode):
    return mode in modes()


# --------------------------------------------------------------------- route
_DOC_CACHE = {}


def _template_doc(info, specs_by_name):
    """The text one template is retrieved by: its own words, its tool's name,
    and the spec anchors its slots will need. Cached by content."""
    spec = specs_by_name.get(info.tool) or {}
    anchors = []
    for entry in spec.get("phrasing") or []:
        if isinstance(entry, (list, tuple)) and len(entry) > 1 \
                and isinstance(entry[1], dict):
            anchors.extend(str(v) for v in entry[1].values())
    anchors.extend(str(v) for v in (spec.get("fields") or {}).values())
    return " ".join([info.template, info.tool, info.action or ""]
                    + anchors)


def _topk():
    """How many organ-ranked templates the grammar keeps.

    The default is deliberately wide. A grammar is a union, so keeping a
    template costs nothing at the byte level: the crossing only changes the
    decode when it *removes* the template the model would have taken. The
    experiment runs narrow values to measure that, and a narrow value is not
    a default because forcing one family is how a wrong repair gets made.
    """
    try:
        return max(1, int(os.environ.get(
            "REBAR_ORGAN_MODEL_FUSION_TOPK", "6")))
    except (TypeError, ValueError):
        return 6


def route_templates(text, templates, specs=None, result=None, k=None):
    """Organ-ranked template shortlist, or None when there is nothing to rank.

    Retrieval is the organ's own closed-form dense route (hashed byte n-grams
    over a spec's name, description and anchors). The routed tool, when the
    doorman named one, is a hard filter - the same "scope is not a ranking
    hint" rule retrieval follows - so the crossing can only choose among
    actions of a tool the turn already named. No named tool returns None and
    the caller keeps its existing family gate: opening every tool on a turn
    that named none would be a different, much larger experiment.
    """
    from . import contract, dense_route
    try:
        infos = contract.template_infos(templates, specs)
    except Exception:
        return templates
    if len(infos) <= 1:
        return templates
    specs_by_name = {}
    for spec in specs or []:
        if isinstance(spec, dict) and spec.get("name"):
            specs_by_name[str(spec["name"])] = spec
    tool = None
    if isinstance(result, dict) and isinstance(result.get("tool"), str):
        tool = result["tool"]
    if tool is None or tool not in {i.tool for i in infos}:
        try:
            tool = contract._tool_from_text(text)
        except Exception:
            tool = None
    if not tool:
        return None
    pool = [i for i in infos if i.tool == tool]
    if not pool:
        return None
    q = dense_route.embed_text(str(text or "").lower())
    ranked = []
    for i, info in enumerate(pool):
        doc = _DOC_CACHE.get(info.template)
        if doc is None:
            doc = _template_doc(info, specs_by_name)
            _DOC_CACHE[info.template] = doc
        emb = _DOC_CACHE.get(("emb", doc))
        if emb is None:
            emb = dense_route.embed_text(doc.lower())
            _DOC_CACHE[("emb", doc)] = emb
        ranked.append((dense_route.cosine(q, emb), i, info.template))
    ranked.sort(key=lambda r: (-r[0], r[1]))
    return [t for score, _i, t in ranked[:max(1, int(k or _topk()))]] or None


# --------------------------------------------------------------------- veto
def duplicate_after_repair(pre, post, templates):
    """True when a slot the hybrid pass changed now duplicates another slot.

    `pre` is the model's proposal, `post` the repaired one. Both are aligned
    to the same template family; a changed slot whose value (case-folded,
    stripped) equals a *different* slot's value is not new evidence - the
    model wrote the same bytes twice and the selector found them in the
    source. Refusing the repair leaves the original proposal for the copy
    gate, as every other failed pass does.
    """
    from .hybrid import align
    got = align(post, templates)
    if got is None:
        return False
    _segs, vals = got
    old = align(pre, templates)
    old_vals = old[1] if old else ()
    seen = {}
    for i, v in enumerate(vals):
        key = str(v or "").strip().lower()
        if key and key not in seen:
            seen[key] = i
    for i, v in enumerate(vals):
        key = str(v or "").strip().lower()
        if not key:
            continue
        prior = old_vals[i] if i < len(old_vals) else None
        if prior == v:
            continue                    # this slot was not re-picked
        if key in seen and seen[key] != i:
            return True
    return False
