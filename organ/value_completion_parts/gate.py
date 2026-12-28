"""The learned (or prior) logistic gate over candidate features."""
import json
import math
import os
from typing import Any, Sequence

from organ.value_completion_parts.common import (Candidate, _anchor_positions,
                                                 _decl_text, _enum_values,
                                                 _family, _field_words,
                                                 _items_of, _looks_money,
                                                 _looks_temporal, _valid_value,
                                                 _value_key, _words,
                                                 wants_fraction)


# ---------------------------------------------------------------------------
# the gate
# ---------------------------------------------------------------------------

#: Feature order is part of the stored weight contract.
FEATURES = (
    "bias",
    "mode_date", "mode_time", "mode_number", "mode_percent", "mode_currency",
    "mode_unit_convert", "mode_boolean", "mode_enum", "mode_list",
    "mode_object", "mode_default", "mode_copy", "mode_format", "mode_month",
    "mode_arithmetic", "mode_range",
    # schema agreement
    "type_match", "valid", "enum_member", "item_type_match",
    # grounding
    "grounded", "span_len", "anchor_dist", "has_year", "has_day",
    "has_unit", "has_currency", "has_percent", "word_numeral",
    # ambiguity / agreement
    "n_same_mode", "n_candidates", "margin", "heuristic",
    # field and description evidence
    "field_in_query", "desc_cue", "fraction_wanted", "fraction_cand",
    "temporal_field", "money_field", "required",
    # default-specific
    "declared_default", "query_silent", "default_x_silent",
    # list/object shape
    "list_len", "nested_ok",
    # comparison with the value already bound
    "is_current", "current_exists", "current_grounded", "current_valid",
    "same_as_current",
)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


#: Feature scales: each raw count is squashed into 0..1 by its own scale.
_SPAN_LEN_SCALE = 5.0
_ANCHOR_DISTANCE_SCALE = 120.0
_SAME_MODE_SCALE = 3.0
_CANDIDATE_COUNT_SCALE = 4.0
_HEURISTIC_SCALE = 1.5
#: The sigmoid is exactly 0/1 outside this range.
_SIGMOID_CLAMP = 60.0


def _feature_dict(cand: Candidate, ctx: dict) -> dict[str, float]:
    query: str = ctx["query"]
    field: str = ctx["field"]
    decl: dict = ctx["decl"]
    family = _family(decl)
    value = cand.value
    text = query.lower()
    surface = str(cand.surface or "")
    span = cand.span

    def has(name: str) -> float:
        return 1.0 if name in cand.mode else 0.0

    f: dict[str, float] = {name: 0.0 for name in FEATURES}
    f["bias"] = 1.0
    for mode in ("date", "time", "number", "percent", "currency",
                 "unit_convert", "boolean", "enum", "list", "object",
                 "default", "copy", "format", "month", "arithmetic", "range"):
        f["mode_" + mode] = has(mode)
    f["type_match"] = 1.0 if _valid_value(value, decl) else 0.0
    f["valid"] = f["type_match"]
    enum = _enum_values(decl)
    f["enum_member"] = 1.0 if enum and any(
        _value_key(value) == _value_key(e) for e in enum) else 0.0
    items = _items_of(decl)
    if family == "array" and isinstance(value, list) and items:
        f["item_type_match"] = sum(
            1.0 for v in value if _valid_value(v, items)) / max(1, len(value))
    f["grounded"] = 1.0 if surface and surface.lower() in text else (
        1.0 if isinstance(value, str) and value.lower() in text else 0.0)
    f["span_len"] = (
        math.log1p(abs(span[1] - span[0])) / _SPAN_LEN_SCALE if span else 0.0)
    anchors = _anchor_positions(query, _field_words(field))
    if span and anchors:
        dist = min(abs(span[0] - a) for a in anchors)
        f["anchor_dist"] = max(0.0, 1.0 - dist / _ANCHOR_DISTANCE_SCALE)
    elif not anchors:
        f["anchor_dist"] = 0.3
    f["has_year"] = 1.0 if cand.meta.get("has_year") else 0.0
    f["has_day"] = 1.0 if cand.meta.get("day") else 0.0
    f["has_unit"] = 1.0 if cand.meta.get("unit") else 0.0
    f["has_currency"] = 1.0 if cand.meta.get("currency") else 0.0
    f["has_percent"] = 1.0 if cand.mode == "percent" else 0.0
    f["word_numeral"] = 1.0 if cand.meta.get("kind") == "word" else 0.0
    same = [c for c in ctx["candidates"] if c.mode == cand.mode]
    f["n_same_mode"] = math.log1p(len(same)) / _SAME_MODE_SCALE
    f["n_candidates"] = math.log1p(len(ctx["candidates"])) / _CANDIDATE_COUNT_SCALE
    scores = sorted((c.score for c in ctx["candidates"]), reverse=True)
    top = scores[0] if scores else 0.0
    second = scores[1] if len(scores) > 1 else 0.0
    f["margin"] = max(0.0, (cand.score - second) / (top or 1.0))
    f["heuristic"] = min(1.0, cand.score / _HEURISTIC_SCALE)
    f["field_in_query"] = 1.0 if anchors else 0.0
    desc_words = {w for w in _words(_decl_text(field, decl)) if len(w) > 3}
    f["desc_cue"] = _jaccard(desc_words, set(_words(surface)))
    f["fraction_wanted"] = 1.0 if wants_fraction(field, decl) else 0.0
    f["fraction_cand"] = 1.0 if cand.meta.get("fraction") else 0.0
    f["temporal_field"] = 1.0 if _looks_temporal(field, decl) else 0.0
    f["money_field"] = 1.0 if _looks_money(field, decl) else 0.0
    f["required"] = 1.0 if ctx.get("required") else 0.0
    f["declared_default"] = 1.0 if cand.mode == "default" else 0.0
    grounded_alt = any(
        other.mode != "default" and (
            other.span is not None
            or (other.surface and other.surface.lower() in text))
        for other in ctx["candidates"])
    f["query_silent"] = 0.0 if grounded_alt else 1.0
    f["default_x_silent"] = f["declared_default"] * f["query_silent"]
    f["list_len"] = (
        min(len(value), 8) / 8.0 if isinstance(value, list) else 0.0)
    f["nested_ok"] = 1.0 if isinstance(value, (list, dict)) and \
        _valid_value(value, decl) else 0.0
    current = ctx.get("current")
    f["is_current"] = 1.0 if cand.mode == "current" else 0.0
    f["current_exists"] = 1.0 if current is not None else 0.0
    f["current_grounded"] = 1.0 if current is not None and str(
        current).lower() in text else 0.0
    f["current_valid"] = 1.0 if current is not None and _valid_value(
        current, decl) else 0.0
    f["same_as_current"] = 1.0 if current is not None and \
        _value_key(cand.value) == _value_key(current) else 0.0
    return f


def _sigmoid(x: float) -> float:
    if x < -_SIGMOID_CLAMP:
        return 0.0
    if x > _SIGMOID_CLAMP:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


class ValueGate:
    """Logistic gate over :data:`FEATURES` with a conservative prior.

    The built-in weights are the prior: a valid, grounded candidate whose
    type matches the schema is trusted; a default alone is not.  Learned
    weights replace them wholesale when loaded, so the prior never leaks
    into a measured model.
    """

    def __init__(self, weights: dict[str, float] | None = None,
                 add_threshold: float = 0.5,
                 replace_threshold: float = 0.65,
                 margin: float = 0.1,
                 add_policy: str = "required",
                 weak_only: bool = True,
                 add_modes: Sequence[str] | None = None,
                 repair_invalid: bool = True,
                 required_add_threshold: float = 0.5,
                 repair_rules: Sequence[str] | None = None) -> None:
        self.weights = dict(weights or PRIOR_WEIGHTS)
        self.add_threshold = float(add_threshold)
        self.replace_threshold = float(replace_threshold)
        self.margin = float(margin)
        #: "required" adds only required arguments (and explicit defaults
        #: under "required+default"); "all" adds any gated candidate.
        self.add_policy = str(add_policy)
        #: Only repair an existing value the organ can point at a defect.
        self.weak_only = bool(weak_only)
        #: Modes an optional argument may be added from ("default" is the
        #: only one the hand policy trusts without a learned calibration).
        self.add_modes = list(add_modes or ("default",))
        #: An existing value that violates its own schema cannot be right:
        #: replace it with the best typed candidate even if it ranks below
        #: the current one (the row is already failing on the type check).
        self.repair_invalid = bool(repair_invalid)
        #: A required argument that is absent already fails the schema; a
        #: weaker candidate can still only help, so it gets a lower bar.
        self.required_add_threshold = float(required_add_threshold)
        #: Named high-precision repairs for an existing value.  Each rule is
        #: a visible defect plus a better-grounded candidate; the pair is
        #: what makes the replacement safe, not the gate score alone.
        self.repair_rules = list(repair_rules if repair_rules is not None
                                 else DEFAULT_REPAIR_RULES)

    def score(self, cand: Candidate, ctx: dict) -> float:
        feats = _feature_dict(cand, ctx)
        z = sum(self.weights.get(name, 0.0) * value
                for name, value in feats.items())
        cand.meta["features"] = feats
        return _sigmoid(z)

    def rank(self, candidates: list[Candidate], ctx: dict) -> list[Candidate]:
        for cand in candidates:
            cand.score = self.score(cand, ctx)
        return sorted(candidates, key=lambda c: -c.score)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "ValueGate":
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        gate = cls(payload.get("weights"), **{
            k: payload[k] for k in ("add_threshold", "replace_threshold",
                                   "margin", "add_policy", "weak_only")
            if k in payload})
        if "add_modes" in payload:
            gate.add_modes = list(payload["add_modes"])
        if "repair_invalid" in payload:
            gate.repair_invalid = bool(payload["repair_invalid"])
        if "required_add_threshold" in payload:
            gate.required_add_threshold = float(
                payload["required_add_threshold"])
        if "repair_rules" in payload:
            gate.repair_rules = list(payload["repair_rules"])
        gate.meta = {k: v for k, v in payload.items() if k != "weights"}
        return gate

    def save(self, path: str | os.PathLike) -> None:
        payload = {"weights": self.weights,
                   "add_threshold": self.add_threshold,
                   "replace_threshold": self.replace_threshold,
                   "margin": self.margin,
                   "add_policy": self.add_policy,
                   "weak_only": self.weak_only,
                   "add_modes": list(self.add_modes),
                   "repair_invalid": self.repair_invalid,
                   "required_add_threshold": self.required_add_threshold,
                   "repair_rules": list(self.repair_rules),
                   "features": list(FEATURES)}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1, sort_keys=True)


#: A conservative hand prior used when no learned weights are available.
PRIOR_WEIGHTS = {
    "bias": -1.6,
    "valid": 1.4,
    "grounded": 1.2,
    "anchor_dist": 0.9,
    "type_match": 0.6,
    "enum_member": 1.2,
    "has_year": 0.7,
    "has_day": 0.5,
    "temporal_field": 0.5,
    "money_field": 0.4,
    "fraction_wanted": 0.6,
    "fraction_cand": 0.8,
    "mode_date": 0.4,
    "mode_number": 0.4,
    "mode_percent": 0.2,
    "mode_boolean": 0.5,
    "mode_enum": 0.8,
    "mode_default": -0.4,
    "declared_default": -0.4,
    "mode_list": 0.3,
    "mode_object": 0.2,
    "nested_ok": 0.4,
    "item_type_match": 0.8,
    "margin": 0.6,
}

#: Environment override for the learned weights file.
WEIGHTS_ENV = "REBAR_VALUE_COMPLETION_WEIGHTS"
#: The shipped learned weights, stored beside the organ package.
WEIGHTS_FILENAME = "value_completion_weights.json"
WEIGHTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    WEIGHTS_FILENAME)

#: The repair rules the shipped gate applies to an existing value.  Every
#: rule pairs a visible defect in the current value with a better-grounded
#: candidate; none of them looks at the expected answer.
DEFAULT_REPAIR_RULES = (
    "toolname", "extends", "enum_mismatch", "percent", "invalid",
    "grounded_enum",
)


def _repair_hits(current: Any, best: Candidate, decl: Any, call_name: str,
                 query: str, candidates: Sequence[Candidate] = ()) -> set[str]:
    tags: set[str] = set()
    low = str(current).lower() if isinstance(current, str) else ""
    name = str(call_name or "").lower()
    if low and name and (low in name or name in low):
        # the binder copied the operation's own name into an argument
        tags.add("toolname")
    if low and isinstance(best.value, str) \
            and best.value.lower().startswith(low) \
            and len(best.value) > len(current):
        tags.add("extends")
    enum = _enum_values(decl)
    if enum and best.mode == "enum" and not any(
            _value_key(current) == _value_key(e) for e in enum):
        tags.add("enum_mismatch")
    if best.mode == "percent":
        tags.add("percent")
    if not _valid_value(current, decl) and _valid_value(best.value, decl):
        tags.add("invalid")
    exact_enum = [c for c in candidates
                  if c.mode == "enum" and c.meta.get("exact")]
    if best.mode == "enum" and best.meta.get("exact") \
            and len(exact_enum) == 1:
        tags.add("grounded_enum")
    return tags


def gate_from_env() -> ValueGate:
    """The learned gate when present, else the built-in prior."""
    path = os.environ.get(WEIGHTS_ENV) or WEIGHTS_PATH
    if path and os.path.isfile(path):
        return ValueGate.load(path)
    return ValueGate()
