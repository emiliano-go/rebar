"""Organ-model fusion: crossings between retrieval and the decoder.

The organ and the decoder are separate systems on purpose (docs/architecture/
layers.md): retrieval returns evidence, the decoder only proposes a canonical
rephrasing, and the gates replay the proposal. This module is the experiment
that asks whether a deeper crossing is actually useful.

    REBAR_ORGAN_MODEL_FUSION unset or empty -> the shipped default, `spans`.
    off, none, 0, false -> no modes at all: the explicit opt-out.
    Otherwise a comma (or semicolon) list: `all` (or 1, on, true, yes) turns
    every mode on, `default` adds the shipped set back, `-name` removes one,
    and an unknown word turns nothing on.

      spans  (default) the hybrid slot selector may not spend one source word
             twice: values the model already wrote are claimed first (longest
             first, and a one-token value that is a fragment of a longer one
             claims nothing), then a repaired slot only takes a verbatim span
             whose words are still unclaimed. It never invents bytes and never
             replaces a value the copy gate accepts; it only changes which of
             the person's own spans fills a slot.
      route  the organ's dense retrieval ranks the decoder's template set
             across actions of the routed tool instead of only the action the
             deterministic hint named.
      score  at a value slot the organ proposes verbatim spans and the model
             scores each candidate continuation; the joint score chooses.
      veto   a repaired slot value that duplicates another filled slot is
             refused: the model's own two fields disagree.
      budget the contract counts the source words all slots claim together; a
             word claimed twice must occur twice. `veto` only sees repairs,
             this sees model-written duplicates too.
      consistency  a repair the model scores lower than the proposal it
             replaced is cancelled.

Measured 18/12/2026 on the held-out set (tool_system/fusion_holdout.py, AMD
Ryzen host, Rust decoder, shipped intent arm). The decoder arm forces every
item through decode -> hybrid -> joint rules -> contract -> copy gate ->
replay, because the shipped pipeline sends only 15 of the 96 held-out turns
to the decoder at all; end to end nothing can move what never reaches it.

    arm          recall   precision   leaks   brier
    off           46/85    10/11       1       0.388
    spans         50/85    11/11       0       0.341
    budget        45/85    11/11       0       0.388
    veto          46/85    10/11       1       0.388
    route         46/85    10/11       1       0.388
    score         43/85    10/11       1       0.415
    consistency   31/85    10/11       1       0.531

The same decoder arm over the ARGS battery (124 items, the set the first
experiment used): off 59/113 with 10/11 precision, spans 65/113 with 11/11,
budget 58/113 with 11/11. End to end on that battery: off 111/113 and 10/11,
spans 111/113 and 11/11, veto and budget the same 11/11, route 111/113 and
9/11, score 111/113 and 10/11.

Latency and memory: every mode peaks at 43-44 MB. `spans` runs one decode
like `off` and only adds bookkeeping over its span candidates, so its medians
sit inside the decoder arm's own run-to-run noise (43 vs 31 ms on one run, 66
vs 75 on another); `score` and `consistency` ask the model for whole extra
decodes and cost 2-3x (score's p95 reached 1.4 s).

`spans` is therefore the default: it wins recall, precision and calibration on
both sets. `budget` fixes the same leak independently but pays one recall item
on each set, and adds nothing once `spans` is on (the selector no longer makes
the duplicate), so it stays opt-in as the contract-level safety net. `route`
and `score` were already rejected, `consistency` cancels good repairs (the
model's per-byte confidence is not comparable between a sentence it generated
and the same sentence forced as a grammar), and `veto` is a narrower version of
`budget`. Only `spans` is shipped on.
"""
from core_py.loud import fell_back as _fell_back
import os

ENV = "REBAR_ORGAN_MODEL_FUSION"

MODES = ("route", "score", "veto", "budget", "spans", "consistency")

# The shipped configuration. `spans` is the only mode that won on held-out
# data (tool_system/fusion_holdout.py): it never invents bytes, never replaces
# a value the gate accepts, and only changes which verbatim span the selector
# may claim, so an unmeasured behaviour is not what makes it default. Every
# other mode stays opt-in until it wins there too.
DEFAULT_MODES = ("spans",)

_OFF = frozenset()


def modes():
    """The modes this process enables, parsed once per call (env is live).

    Unset (or empty) is the shipped default. `off`/`none`/`0`/`false` is the
    explicit opt-out. An explicit list replaces the default, `default` adds it
    back, `all` names every mode, and a `-name` entry removes one, so
    `all,-consistency` is the whole experiment minus a rejected mode.
    """
    raw = os.environ.get(ENV)
    if raw is None or not raw.strip():
        return frozenset(DEFAULT_MODES)
    low = raw.strip().lower()
    if low in ("0", "off", "none", "false"):
        return _OFF
    out = set()
    for part in raw.replace(";", ",").split(","):
        p = part.strip().lower()
        if not p:
            continue
        if p in ("1", "on", "all", "true", "yes"):
            out.update(MODES)
        elif p == "default":
            out.update(DEFAULT_MODES)
        elif p in MODES:
            out.add(p)
        elif p.startswith("-") and p[1:] in MODES:
            out.discard(p[1:])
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
        _fell_back()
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
            _fell_back()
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
