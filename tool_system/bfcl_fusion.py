"""Schema-decoder / planner fusion for the BFCL official runner.

The decoder owns the call structure, the planner owns the values; a decoded
call is only fused when it passes the schema, grounding and confidence checks.
"""
import os
import re

from bfcl_arguments import _missing_required
from bfcl_support import _spec_entry

# -- decoder / planner fusion ------------------------------------------------
# The decoder owns the call structure (which function, how many calls); the
# planner owns the values it bound from the sentence.  Fusing them is only
# safe when the decoder's call can be checked against the schema and the
# sentence, so every path below is behind BFCL_DECODER_FUSION and refuses to
# override a planner call that fails a check.

def _decoder_fusion_on():
    """Whether the decoder's structure may be fused with the planner's values."""
    return os.environ.get("BFCL_DECODER_FUSION", "0").strip().lower() in (
        "1", "true", "yes", "on")


#: Categories whose answer is one call but whose catalogue is large: the
#: decoder's structure is worth comparing with the planner's choice there.
#: ``simple`` is deliberately absent - its top-1 shortlist is the measured
#: default and fusion would only add a second opinion.
_FUSION_CATEGORIES = ("multiple",)


def _fusion_category(category):
    return any(part in category for part in _FUSION_CATEGORIES)


#: Confidence a fused decoder call needs when the decoder exposes no score.
_DEFAULT_DECODER_MIN_CONFIDENCE = 0.5


def _decoder_min_confidence():
    try:
        return float(os.environ.get(
            "BFCL_DECODER_MIN_CONFIDENCE",
            str(_DEFAULT_DECODER_MIN_CONFIDENCE)))
    except ValueError:
        return _DEFAULT_DECODER_MIN_CONFIDENCE

class _DecoderCallView:
    """One decoded call, read through a single adapter.

    The decoder currently emits ``{function_name: {argument: value}}``.  A
    later API may emit an index token into the offered tool list, a
    ``(name, args)`` pair, or an envelope with explicit keys.  Every name and
    index access in this file goes through this view, so the fusion code
    keeps working when the decoder's spelling changes: only ``_read`` has to
    learn the new shape.
    """

    _NAME_KEYS = ("name", "function", "tool", "function_name")
    _ARG_KEYS = ("arguments", "args", "parameters", "params")
    _INDEX_KEYS = ("index", "tool_index", "function_index")
    _CONFIDENCE_KEYS = ("confidence", "score", "probability", "logprob")

    def __init__(self, call, specs=None):
        self.raw = call
        self.name = None
        self.args = {}
        self.index = None
        self.confidence = None
        self._read(call, specs)

    def _read(self, call, specs):
        if isinstance(call, (tuple, list)) and len(call) >= 2:
            self.name = str(call[0])
            self.args = dict(call[1]) if isinstance(call[1], dict) else {}
            return
        if not isinstance(call, dict):
            return
        for key in self._INDEX_KEYS:
            if key in call:
                try:
                    self.index = int(call[key])
                except (TypeError, ValueError):
                    self.index = None
                break
        for key in self._CONFIDENCE_KEYS:
            if key in call:
                try:
                    self.confidence = float(call[key])
                except (TypeError, ValueError):
                    pass
                break
        for key in self._NAME_KEYS:
            if call.get(key):
                self.name = str(call[key])
                break
        for key in self._ARG_KEYS:
            if isinstance(call.get(key), dict):
                self.args = dict(call[key])
                break
        if self.name is None and len(call) == 1:
            name, args = next(iter(call.items()))
            if isinstance(args, dict):
                self.name, self.args = name, dict(args)
        if self.name is None and self.index is not None and specs:
            offered = list(specs)
            if 0 <= self.index < len(offered):
                self.name = offered[self.index]
        if self.name is not None and specs:
            self.name = _resolve_decoder_name(self.name, specs)

    def __repr__(self):
        return "_DecoderCallView(name=%r, args=%r, index=%r)" % (
            self.name, self.args, self.index)


def _name_key(name):
    """A tool name's registry spelling: non-alphanumerics become underscores."""
    return re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_")


def _resolve_decoder_name(name, specs):
    """The offered name a decoder's spelling means.

    The decoder may emit the registry's sanitized name while the BFCL
    catalogue keeps the original dotted one.  An exact name wins; otherwise
    the sanitized spellings are compared, and a unique suffix match covers a
    decoder that dropped a namespace prefix.  An unresolvable name is
    returned unchanged (and then fails the schema check).
    """
    if name in specs:
        return name
    key = _name_key(name)
    matches = [offered for offered in specs if _name_key(offered) == key]
    if len(matches) == 1:
        return matches[0]
    suffix = [offered for offered in specs
              if _name_key(offered).endswith("_" + key)]
    return suffix[0] if len(suffix) == 1 else name


def _value_grounded(value, query):
    """Whether the request itself states this value (case/punctuation tolerant)."""
    text = str(query or "")
    low = text.lower()
    if isinstance(value, bool):
        return str(value).lower() in low or (
            "yes" if value else "no") in low
    if isinstance(value, (int, float)):
        return re.search(r"(?<![\d.])%s(?![\d.])" % re.escape(str(value)),
                         text) is not None
    if isinstance(value, (list, tuple)):
        return bool(value) and all(_value_grounded(v, text) for v in value)
    if isinstance(value, dict):
        return bool(value) and all(_value_grounded(v, text)
                                   for v in value.values())
    needle = str(value).strip().strip("'\"").lower()
    if not needle:
        return False
    if needle in low:
        return True
    # punctuation-insensitive: "Boston MA" matches "Boston, MA"
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()  # noqa: E731
    return norm(needle) in norm(text)


def _decoder_call_checks(view, query, specs):
    """Schema, query-grounding and confidence checks for one decoded call.

    The three checks are reported separately so a trace can say why a
    decoder call was not fused.  Confidence falls back to a high-confidence
    signal when the decoder exposes no score: the call is schema-complete and
    every value it states appears in the request.
    """
    from core_py.call_plan import _value_fits_base

    reasons = []
    if not view.name or view.name not in specs:
        return {"ok": False, "schema": False, "grounding": 0.0,
                "confidence": 0.0, "reasons": ["unknown_function"]}
    fn = _spec_entry(specs[view.name])[0]
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    required = [str(x) for x in (params.get("required") or [])]
    args = view.args if isinstance(view.args, dict) else {}
    for arg in args:
        if arg not in props:
            reasons.append("unknown_argument:%s" % arg)
    missing = [arg for arg in required if arg not in args]
    if missing:
        reasons.append("missing_required:%s" % ",".join(missing))
    for arg, value in args.items():
        decl = props.get(arg) or {}
        declared = str(decl.get("type") or "any").lower()
        base = ("number" if declared in ("integer", "number", "float")
                else "boolean" if declared == "boolean"
                else "date" if declared == "date" else "value")
        if not _value_fits_base(value, base, decl):
            reasons.append("type_mismatch:%s" % arg)
    values = list(args.values())
    grounded = [v for v in values if _value_grounded(v, query)]
    grounding = (len(grounded) / len(values)) if values else 1.0
    if values and len(grounded) != len(values):
        reasons.append("ungrounded_value")
    confidence = view.confidence
    if confidence is None:
        confidence = 1.0 if not missing and grounding == 1.0 else 0.0
    ok = (not reasons) and confidence >= _decoder_min_confidence()
    return {"ok": ok,
            "schema": not any(r.startswith(("unknown", "missing", "type"))
                              for r in reasons),
            "grounding": grounding, "confidence": confidence,
            "reasons": reasons}

def _fuse_decoder_with_planner(planned, decoded, query, specs, category):
    """Structure from the decoder, values from the planner - only when checked.

    Returns the planner's calls unchanged when fusion is off, the category is
    not a fusion category, no decoded call passes the checks, or the fused
    call would still lose a schema-required argument.  A caller can therefore
    run this unconditionally: refusal is the planner's own answer.

    A planner value always wins over the decoder's for the same argument; the
    decoder fills only arguments the planner left empty and only with values
    the request states.
    """
    if not _decoder_fusion_on() or not _fusion_category(category):
        return planned
    checked = []
    for call in decoded or ():
        view = _DecoderCallView(call, specs)
        evidence = _decoder_call_checks(view, query, specs)
        if evidence["ok"]:
            checked.append((view, evidence))
    if not checked:
        return planned
    checked.sort(key=lambda ve: (-ve[1]["confidence"],
                                 ve[0].index if ve[0].index is not None
                                 else 0))
    planner_by_name = {}
    for call in planned or ():
        name = next(iter(call), None)
        if name:
            planner_by_name.setdefault(name, []).append(call[name])
    fused = []
    for view, _evidence in checked:
        binder_args = {}
        if planner_by_name.get(view.name):
            # the planner chose the same function: its values are the binder's
            binder_args = dict(planner_by_name[view.name][0])
        elif len(planned or ()) == 1:
            # the planner chose another function: carry over only the values
            # whose names this schema also declares
            other = planned[0]
            name0 = next(iter(other), None)
            if name0:
                props = ((_spec_entry(specs.get(view.name))[0].get(
                    "parameters") or {}).get("properties") or {})
                binder_args = {k: v for k, v in other[name0].items()
                               if k in props}
        args = dict(binder_args)
        for arg, value in view.args.items():
            if arg in args:
                continue
            if _value_grounded(value, query):
                args[arg] = value
        call = {view.name: args}
        if _missing_required([call], specs):
            continue
        fused.append(call)
    return fused or planned
