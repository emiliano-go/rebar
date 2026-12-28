"""Tool parameter schemas as callers write them, put into the one subset the binder checks.

Java, JavaScript and Python type names ("String", "ArrayList", "List[int]", "float", "dict",
"any") become the standard ones; keywords the checker does not know are dropped. Deterministic,
and applied once, where a request comes in.
"""
from __future__ import annotations

from typing import Any

from organ.graph.schema import KEYWORDS, TYPES

_NAMES = {
    "dict": "object", "map": "object", "hashmap": "object", "object": "object", "record": "object",
    "str": "string", "string": "string", "char": "string", "character": "string", "path": "string",
    "int": "integer", "integer": "integer", "long": "integer", "short": "integer", "byte": "integer",
    "bigint": "integer",
    "float": "number", "double": "number", "number": "number", "decimal": "number", "bigdecimal": "number",
    "bool": "boolean", "boolean": "boolean",
    "list": "array", "array": "array", "arraylist": "array", "tuple": "array", "set": "array",
    "null": "null", "none": "null",
}


def _type(name: str) -> tuple[str | None, str | None]:
    """(standard type, item type) for a type name, (None, None) when it says nothing ("any")."""
    text = name.strip()
    if text.endswith("[]"):
        head, rest = "array", text[:-2]
    else:
        head, _, rest = text.replace("<", "[").partition("[")
    kind = _NAMES.get(head.strip().lower())
    item = _type(rest.rstrip("]> ").split(",")[0])[0] if kind == "array" and rest.strip("]> ") else None
    return kind, item


def standard(schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {}
    out = {k: v for k, v in schema.items() if k in KEYWORDS}
    if "type" in out:
        kind, item = _type(out["type"]) if isinstance(out["type"], str) else (None, None)
        if kind in TYPES:
            out["type"] = kind
            if item and "items" not in out:
                out["items"] = {"type": item}
        else:
            out["type"] = "string"   # "any" or an unknown class: the request can name it
    if "properties" in out:
        out["properties"] = {k: standard(v) for k, v in (out["properties"] or {}).items()}
    if "items" in out:
        out["items"] = standard(out["items"])
    if "required" in out and not (isinstance(out["required"], list) and all(isinstance(r, str) for r in out["required"])):
        del out["required"]
    if "enum" in out and not isinstance(out["enum"], list):
        del out["enum"]
    if "additionalProperties" in out and not isinstance(out["additionalProperties"], bool):
        del out["additionalProperties"]
    return out
