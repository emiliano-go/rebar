"""The per-argument candidate set, gathered from every family."""
from typing import Any

from organ.value_completion_parts.booleans import (_bool_mentions,
                                                   _field_bool_candidates)
from organ.value_completion_parts.common import (Candidate, _description_enum,
                                                 _enum_cues, _enum_values,
                                                 _family, _valid_value)
from organ.value_completion_parts.dates import _date_candidates
from organ.value_completion_parts.enums import (_enum_mentions,
                                                _ordinal_enum_candidates)
from organ.value_completion_parts.lists import (_list_candidates,
                                                _object_candidates)
from organ.value_completion_parts.numbers import (_arithmetic_mentions,
                                                  _number_candidates,
                                                  _range_candidates)
from organ.value_completion_parts.strings import (_default_candidate,
                                                  _format_candidates,
                                                  _string_candidates)


def generate_candidates(query: str, field: str, decl: Any) -> list[Candidate]:
    """Every typed candidate for one argument, best first by heuristic.

    The order is only a prior: ``ValueGate`` re-scores the set.  Duplicates
    (same JSON value) keep the highest-scoring mode.
    """
    text = str(query or "")
    decl = decl if isinstance(decl, dict) else {}
    family = _family(decl)
    out: list[Candidate] = []
    enum = _enum_values(decl)
    if enum:
        out.extend(_enum_mentions(text, enum, _enum_cues(decl)))
        out.extend(_ordinal_enum_candidates(text, enum))
    else:
        described = _description_enum(decl)
        if described:
            out.extend(_enum_mentions(text, described, _enum_cues(decl)))
            out.extend(_ordinal_enum_candidates(text, described))
    if family == "boolean":
        out.extend(_bool_mentions(text))
        out.extend(_field_bool_candidates(text, field))
    elif family in ("number", "integer"):
        out.extend(_number_candidates(text, field, decl))
        out.extend(_arithmetic_mentions(text))
    elif family == "array":
        out.extend(_list_candidates(text, field, decl))
        out.extend(_range_candidates(text, field, decl))
    elif family == "object":
        out.extend(_object_candidates(text, field, decl))
    else:
        out.extend(_date_candidates(text, field, decl))
        out.extend(_number_candidates(text, field, decl))
        out.extend(_arithmetic_mentions(text))
        out.extend(_bool_mentions(text))
        out.extend(_string_candidates(text, field, decl))
        out.extend(_format_candidates(text, field, decl))
        if family == "string":
            out.extend(_list_candidates(text, field, decl))
            out.extend(_object_candidates(text, field, decl))
            out.extend(_range_candidates(text, field, decl))
    out.extend(_default_candidate(field, decl))

    merged: dict[str, Candidate] = {}
    for cand in out:
        if cand.value is None:
            continue
        if not _valid_value(cand.value, decl) and cand.mode not in (
                "default", "format"):
            continue
        key = cand.key()
        if key not in merged or cand.score > merged[key].score:
            merged[key] = cand
    ranked = sorted(merged.values(), key=lambda c: -c.score)
    return ranked
