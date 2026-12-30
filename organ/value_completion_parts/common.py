"""Schema helpers, the candidate type and shared text utilities."""
from core_py.loud import fell_back as _fell_back
import json
import re
from dataclasses import dataclass, field as dc_field
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# schema helpers
# ---------------------------------------------------------------------------

_STRING_TYPES = {"str", "string", "text", "char", "character", "enum", "keyword"}
_NUMBER_TYPES = {"number", "float", "double", "decimal", "int", "integer",
                 "long", "short", "byte", "bigint", "uint", "usize", "isize",
                 "i32", "i64", "u32", "u64", "f32", "f64"}
_BOOL_TYPES = {"bool", "boolean"}
_ARRAY_TYPES = {"array", "list", "tuple", "set", "arraylist", "sequence"}
_OBJECT_TYPES = {"object", "dict", "map", "hashmap", "json", "record"}

_FRACTION_WORDS = {"probability", "confidence", "ratio", "fraction", "rate",
                   "p_value", "significance", "alpha", "share"}


def _type_of(decl: Any) -> str:
    decl = decl if isinstance(decl, dict) else {}
    typ = decl.get("type")
    if isinstance(typ, (list, tuple)):
        typ = typ[0] if typ else ""
    return str(typ or "").strip().lower()


def _family(decl: Any) -> str:
    typ = _type_of(decl)
    if typ in _BOOL_TYPES:
        return "boolean"
    if typ in _NUMBER_TYPES:
        return "integer" if ("int" in typ or typ in (
            "long", "short", "byte", "usize", "isize", "i32", "i64",
            "u32", "u64")) else "number"
    if typ in _ARRAY_TYPES:
        return "array"
    if typ in _OBJECT_TYPES:
        return "object"
    if typ in _STRING_TYPES:
        return "string"
    if typ:
        return "other"
    return "any"


def _items_of(decl: Any) -> dict:
    items = (decl or {}).get("items") if isinstance(decl, dict) else None
    return items if isinstance(items, dict) else {}


def _props_of(decl: Any) -> dict:
    props = (decl or {}).get("properties") if isinstance(decl, dict) else None
    return props if isinstance(props, dict) else {}


def _required_of(decl: Any) -> list[str]:
    req = (decl or {}).get("required") if isinstance(decl, dict) else None
    return [str(x) for x in req] if isinstance(req, list) else []


def _decl_text(field: str, decl: Any) -> str:
    decl = decl if isinstance(decl, dict) else {}
    bits = [str(field or "").replace("_", " ")]
    for key in ("description", "title", "format"):
        if decl.get(key):
            bits.append(str(decl[key]))
    return " ".join(bits).lower()


def _words(text: Any) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def _field_words(field: str) -> list[str]:
    words = _words(str(field or "").replace("_", " "))
    return [w for w in words if len(w) > 1]


def wants_fraction(field: str, decl: Any) -> bool:
    """True when the argument stores a fraction (0.95), not a percent (95)."""
    words = set(_words(_decl_text(field, decl)))
    if words & {"percentage", "percent", "pct"}:
        return False
    return bool(words & _FRACTION_WORDS)


def _looks_temporal(field: str, decl: Any) -> bool:
    text = _decl_text(field, decl)
    return bool(re.search(
        r"\b(date|time|datetime|timestamp|day|month|year|deadline|schedule"
        r"|when|duration|period|start|end|until|since|epoch)\b", text))


def _looks_money(field: str, decl: Any) -> bool:
    return bool(re.search(r"\b(price|cost|amount|budget|fee|salary|money"
                          r"|payment|total|revenue|income|spent|balance"
                          r"|currency)\b", _decl_text(field, decl)))
# ---------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    """One possible value for one argument, with the evidence behind it."""

    value: Any
    mode: str
    span: tuple[int, int] | None = None
    surface: str = ""
    score: float = 0.0
    meta: dict = dc_field(default_factory=dict)

    def key(self) -> str:
        return _value_key(self.value)


def _value_key(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except Exception:
        _fell_back()
        return repr(value)


def _valid_value(value: Any, decl: Any) -> bool:
    """Schema-shaped validation of one candidate (type, enum, required keys)."""
    if value is None:
        return False
    decl = decl if isinstance(decl, dict) else {}
    family = _family(decl)
    if family == "boolean":
        return isinstance(value, bool)
    if family in ("number", "integer"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if family == "array":
        return isinstance(value, (list, tuple))
    if family == "object":
        return isinstance(value, dict)
    if family == "string":
        return isinstance(value, str)
    return True


def _enum_values(decl: Any) -> list:
    enum = (decl or {}).get("enum") if isinstance(decl, dict) else None
    return list(enum) if isinstance(enum, list) and enum else []


def _description_enum(decl: Any) -> list[str]:
    """Quoted choices a description names: "can be 'list' or 'dictionary'".

    Only quoted words are taken, so ordinary prose never invents an enum.
    """
    decl = decl if isinstance(decl, dict) else {}
    text = str(decl.get("description") or "")
    out: list[str] = []
    for match in re.finditer(r"['\"]([^'\"]{1,40})['\"]", text):
        word = match.group(1).strip()
        if word and word.lower() not in {x.lower() for x in out}:
            out.append(word)
    for match in re.finditer(
            r"\b(?:one of|either|options? (?:are|is)|values? (?:are|is))\s*:?\s*"
            r"([^.;]{1,120})", text, re.I):
        for part in re.split(r",|\bor\b|\band\b", match.group(1)):
            word = part.strip().strip("'\" ")
            if re.fullmatch(r"[A-Za-z][\w -]{0,30}", word) and \
                    word.lower() not in {x.lower() for x in out}:
                out.append(word)
    return out[:12]


def _enum_cues(decl: Any) -> dict[str, set[str]]:
    """Description words attached to one enum choice: 'metric' for Celsius."""
    decl = decl if isinstance(decl, dict) else {}
    text = str(decl.get("description") or "")
    cues: dict[str, set[str]] = {}
    for match in re.finditer(
            r"['\"]([^'\"]{1,40})['\"]\s*(?:for|means|is|refers to|:)\s*"
            r"([^,;.)]{1,60})", text, re.I):
        item = match.group(1).strip().lower()
        words = {w for w in _words(match.group(2)) if len(w) > 2}
        cues.setdefault(item, set()).update(words)
    return cues


def _anchor_positions(text: str, words: Sequence[str]) -> list[int]:
    out: list[int] = []
    for word in words:
        for m in re.finditer(r"\b%s\b" % re.escape(word), text, re.I):
            out.append(m.start())
    return sorted(set(out))


def _anchored_segment(text: str, anchors: Sequence[int], limit: int = 180) -> str:
    if not anchors:
        return ""
    start = anchors[0]
    end = min(len(text), start + limit)
    for pos in anchors[1:]:
        if pos > start + 4:
            end = min(end, pos)
            break
    segment = text[start:end]
    # a list or a value never crosses a clause boundary
    cut = re.search(r"[;?]|\.\s", segment)
    if cut:
        segment = segment[:cut.start()]
    return segment
