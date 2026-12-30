"""Schema world for the non-generative multi-turn controller.

This module compiles offered function documents into typed tool cards.  It is
benchmark-agnostic: no tool names, episode IDs, or benchmark-specific rules
live here.  The cards are the shared contract used by schema retrieval, the
learned controller organelles, the verifier, and the executor.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional


_READ_PREFIXES = (
    "get_", "list_", "find", "search_", "view_", "display_", "show_",
    "read_", "lookup_", "query_", "check_", "fetch_", "retrieve_",
    "count_", "calculate_", "estimate_", "convert_", "compare_", "diff",
    "status", "describe_",
)
_READ_VERBS = (
    "list", "get", "show", "display", "find", "search", "read", "view",
    "check", "count", "calculate", "estimate", "compare", "describe",
    "retrieve", "lookup", "query",
)
_READ_NAMES = {
    "cat", "ls", "tail", "head", "wc", "grep", "pwd", "du", "stat",
    "find", "diff", "sort", "uniq", "which", "whereis", "tree",
}


def _slug(value: Any) -> str:
    return "".join(c.lower() if c.isalnum() else "_"
                   for c in str(value or "")).strip("_")


def _as_spec(raw: Any) -> dict:
    if isinstance(raw, Mapping):
        if isinstance(raw.get("function"), Mapping):
            return dict(raw["function"])
        return dict(raw)
    # Agent Method object.
    return {
        "name": str(getattr(raw, "name", "") or ""),
        "description": str(getattr(raw, "description", "") or ""),
        "parameters": {
            "type": "object",
            "properties": dict(getattr(raw, "properties", {}) or {}),
            "required": list(getattr(raw, "required", ()) or ()),
        },
    }


def _parameters(spec: Mapping[str, Any]) -> dict:
    raw = spec.get("parameters") or {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            _fell_back()
            raw = {}
    if not isinstance(raw, Mapping):
        return {"type": "object", "properties": {}, "required": []}
    props = raw.get("properties") or spec.get("properties") or {}
    if not isinstance(props, Mapping):
        props = {}
    required = raw.get("required") or spec.get("required") or []
    if not isinstance(required, (list, tuple)):
        required = []
    return {
        "type": str(raw.get("type") or "object"),
        "properties": {str(k): dict(v) if isinstance(v, Mapping) else {}
                       for k, v in props.items()},
        "required": [str(x) for x in required],
    }


def _output_fields(spec: Mapping[str, Any]) -> tuple[str, ...]:
    raw = spec.get("returns") or spec.get("output") or spec.get("return") or {}
    if isinstance(raw, Mapping):
        props = raw.get("properties") or raw
        if isinstance(props, Mapping) and props:
            return tuple(str(k) for k in props)
    if isinstance(raw, str) and raw.strip():
        return (str(raw).strip(),)
    return ("result",)


def _read_only(name: str, desc: str, spec: Mapping[str, Any]) -> bool:
    explicit = spec.get("read_only")
    if isinstance(explicit, bool):
        return explicit
    explicit = spec.get("mutating")
    if isinstance(explicit, bool):
        return not explicit
    low_name = _slug(name)
    low_desc = str(desc or "").strip().lower()
    if low_name in _READ_NAMES:
        return True
    if low_name.startswith(_READ_PREFIXES):
        return True
    first = low_desc.split(None, 1)[0] if low_desc else ""
    return first in _READ_VERBS


@dataclass(frozen=True)
class ToolCard:
    name: str
    description: str
    parameters: dict
    properties: dict
    required: tuple[str, ...]
    output_fields: tuple[str, ...]
    read_only: bool
    signature: str
    raw: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def mutating(self) -> bool:
        return not self.read_only

    def param_spec(self, name: str) -> dict:
        return dict(self.properties.get(str(name)) or {})

    def enum_values(self, name: str) -> list:
        raw = self.param_spec(name).get("enum") or []
        return list(raw) if isinstance(raw, (list, tuple)) else []

    def type_of(self, name: str) -> str:
        value = self.param_spec(name).get("type") or "string"
        if isinstance(value, (list, tuple)):
            value = next((x for x in value if x != "null"), "string")
        return str(value or "string").lower()

    def has_param(self, name: str) -> bool:
        return str(name) in self.properties

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "required": list(self.required),
            "output_fields": list(self.output_fields),
            "read_only": self.read_only,
            "mutating": self.mutating,
            "signature": self.signature,
        }


@dataclass
class SchemaIssue:
    code: str
    detail: str = ""

    def line(self) -> str:
        return "%s:%s" % (self.code, self.detail) if self.detail else self.code


@dataclass
class CallValidation:
    ok: bool
    issues: list[SchemaIssue] = field(default_factory=list)

    def codes(self) -> list[str]:
        return [i.code for i in self.issues]

    def lines(self) -> list[str]:
        return [i.line() for i in self.issues]


def _type_matches(value: Any, kind: str) -> bool:
    kind = str(kind or "string").lower()
    if value is None:
        return True
    if kind in ("string", "str", "text"):
        return isinstance(value, str)
    if kind in ("integer", "int"):
        return isinstance(value, int) and not isinstance(value, bool)
    if kind in ("number", "float", "double"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind in ("array", "list"):
        return isinstance(value, (list, tuple))
    if kind in ("object", "dict", "mapping"):
        return isinstance(value, Mapping)
    return True


def _deferred_value(value: Any) -> bool:
    """A planner reference resolved only after earlier calls execute."""
    return hasattr(value, "resolve") and not isinstance(
        value, (str, bytes, int, float, bool, list, tuple, dict))


class SchemaWorld:
    """Normalized view of the currently offered tools."""

    def __init__(self, tools: Iterable[Any] = ()) -> None:
        self.cards: dict[str, ToolCard] = {}
        for raw in tools or ():
            card = tool_card(raw)
            if card is not None:
                self.cards[card.name] = card

    @classmethod
    def from_offered(cls, offered: Mapping[str, Any] | Iterable[Any]
                     ) -> "SchemaWorld":
        if isinstance(offered, Mapping):
            tools = []
            for name, raw in offered.items():
                spec = _as_spec(raw)
                spec.setdefault("name", str(name))
                tools.append(spec)
            return cls(tools)
        return cls(offered)

    def __contains__(self, name: Any) -> bool:
        return str(name) in self.cards

    def __len__(self) -> int:
        return len(self.cards)

    def names(self) -> list[str]:
        return list(self.cards)

    def get(self, name: str) -> Optional[ToolCard]:
        return self.cards.get(str(name))

    def validate_call(self, name: str, args: Mapping[str, Any] | None
                      ) -> CallValidation:
        card = self.get(name)
        if card is None:
            return CallValidation(False, [SchemaIssue("unknown_tool",
                                                      str(name))])
        args = dict(args or {})
        issues: list[SchemaIssue] = []
        for required in card.required:
            if required not in args or args[required] in (None, ""):
                issues.append(SchemaIssue(
                    "missing_required", "%s.%s" % (name, required)))
        for key, value in args.items():
            if not card.has_param(key):
                issues.append(SchemaIssue(
                    "unknown_arg", "%s.%s" % (name, key)))
                continue
            if _deferred_value(value):
                continue
            kind = card.type_of(key)
            if not _type_matches(value, kind):
                issues.append(SchemaIssue(
                    "type_mismatch", "%s.%s:%s" % (name, key, kind)))
            enums = card.enum_values(key)
            if enums and value not in enums:
                issues.append(SchemaIssue(
                    "enum_mismatch", "%s.%s" % (name, key)))
        return CallValidation(not issues, issues)

    def validate_calls(self, calls: Iterable[Mapping[str, Any] | str]
                       ) -> CallValidation:
        issues: list[SchemaIssue] = []
        for raw in calls or ():
            name, args = split_call(raw)
            if not name:
                issues.append(SchemaIssue("malformed_call", str(raw)[:80]))
                continue
            check = self.validate_call(name, args)
            issues.extend(check.issues)
        return CallValidation(not issues, issues)

    def signature_set(self) -> set[str]:
        return {card.signature for card in self.cards.values()}


def split_call(raw: Mapping[str, Any] | str) -> tuple[str, dict]:
    if isinstance(raw, str):
        text = raw.strip()
        if "(" not in text:
            return text, {}
        name = text.split("(", 1)[0].strip()
        body = text.split("(", 1)[1].rsplit(")", 1)[0].strip()
        args: dict = {}
        if body:
            try:
                import ast
                call = ast.parse("f(%s)" % body, mode="eval").body
                if isinstance(call, ast.Call):
                    for node in call.keywords:
                        if node.arg:
                            try:
                                args[node.arg] = ast.literal_eval(node.value)
                            except Exception:
                                _fell_back()
                                args[node.arg] = ast.unparse(node.value)
            except Exception:
                _fell_back()
                pass
        return name, args
    if isinstance(raw, Mapping):
        if "name" in raw:
            return str(raw.get("name") or ""), dict(raw.get("args") or {})
        if len(raw) == 1:
            name, args = next(iter(raw.items()))
            return str(name), dict(args or {})
    return "", {}


def tool_card(raw: Any, name_hint: str = "") -> Optional[ToolCard]:
    spec = _as_spec(raw)
    name = str(spec.get("name") or name_hint or "").strip()
    if not name:
        return None
    desc = str(spec.get("description") or "").strip()
    params = _parameters(spec)
    props = params["properties"]
    required = tuple(params["required"])
    outputs = _output_fields(spec)
    signature_bits = []
    for key in sorted(props):
        signature_bits.append("%s:%s:%d" % (
            _slug(key), _type_matches_name(props[key]), int(key in required)))
    signature_src = "|".join([_slug(desc[:120])] + signature_bits
                             + ["->" + ",".join(outputs)])
    signature = hashlib.sha1(signature_src.encode("utf-8")).hexdigest()[:12]
    return ToolCard(
        name=name, description=desc, parameters=params,
        properties=props, required=required, output_fields=outputs,
        read_only=_read_only(name, desc, spec), signature=signature,
        raw=spec)


def _type_matches_name(decl: Mapping[str, Any]) -> str:
    kind = decl.get("type") or "string"
    if isinstance(kind, (list, tuple)):
        kind = next((x for x in kind if x != "null"), "string")
    return str(kind or "string").lower()


def cards_from_offered(offered: Mapping[str, Any] | Iterable[Any]
                       ) -> dict[str, ToolCard]:
    return SchemaWorld.from_offered(offered).cards
