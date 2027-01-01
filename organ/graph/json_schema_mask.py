# Proven in proofs/RebarWriter.lean
"""JSON Schema Extraction & Masking: validates arbitrary user-supplied JSON schemas
and projects values into live TurnGraph bound-value slots.

Enforces RebarWriter.lean invariants:
1. A reverted TurnGraph node can never be emitted.
2. Every emitted value points to a live node in TurnGraph.
"""
from __future__ import annotations

import json
from typing import Any

from organ.graph.turn_graph import TurnGraph

VALID_TYPES = frozenset({"object", "array", "string", "number", "integer", "boolean", "null"})


class SchemaValidationError(ValueError):
    """Raised when a JSON schema is invalid or a bound TurnGraph node is missing/reverted."""


def validate_schema(schema: Any) -> None:
    """Validate that `schema` is a well-formed JSON schema subset."""
    if not isinstance(schema, dict):
        raise SchemaValidationError(f"Schema must be a dict, got {type(schema).__name__}")
    schema_type = schema.get("type")
    if schema_type is not None and schema_type not in VALID_TYPES:
        raise SchemaValidationError(f"Unsupported schema type: {schema_type!r}")
    if schema_type == "object" or "properties" in schema:
        props = schema.get("properties", {})
        if not isinstance(props, dict):
            raise SchemaValidationError("'properties' must be a dict")
        for key, subschema in props.items():
            if not isinstance(key, str):
                raise SchemaValidationError(f"Property key must be str, got {type(key).__name__}")
            validate_schema(subschema)
        req = schema.get("required", [])
        if not isinstance(req, list) or not all(isinstance(r, str) for r in req):
            raise SchemaValidationError("'required' must be a list of strings")
    if schema_type == "array" or "items" in schema:
        items = schema.get("items")
        if items is not None:
            validate_schema(items)


def _coerce_value(val: Any, schema: dict[str, Any], path: str) -> Any:
    """Coerce or validate a value against its leaf JSON schema."""
    t = schema.get("type")
    if val is None:
        if t in (None, "null"):
            return None
        defaults = {"string": "", "number": 0.0, "integer": 0, "boolean": False, "array": [], "object": {}}
        return defaults.get(t)
    if t == "string":
        return str(val)
    if t == "integer":
        if isinstance(val, bool):
            raise SchemaValidationError(f"Expected integer at {path}, got bool")
        return int(val)
    if t == "number":
        if isinstance(val, bool):
            raise SchemaValidationError(f"Expected number at {path}, got bool")
        return float(val)
    if t == "boolean":
        return bool(val)
    if t == "null":
        return None
    return val


def project_to_graph(
    graph: TurnGraph,
    schema: dict[str, Any],
    values: dict[str, Any] | None = None,
    *,
    for_: str = "",
    move: str = "extract",
) -> dict[str, Any]:
    """Project `values` according to `schema` into live `TurnGraph` 'value' nodes.

    Values may be raw Python values or `{"$node": "<node_id>"}` references to existing
    live nodes in `graph`. Returns `{"json": <dict|...>, "bindings": {path: node_id}}`.
    """
    validate_schema(schema)
    values = values or {}
    live = graph.nodes(live_only=True)
    bindings: dict[str, str] = {}

    def _project(sub: dict[str, Any], val: Any, path: str) -> Any:
        if isinstance(val, dict) and set(val.keys()) == {"$node"}:
            nid = val["$node"]
            if nid not in live:
                raise SchemaValidationError(f"Bound node {nid!r} at {path} is not live in TurnGraph")
            bindings[path] = nid
            node_data = live[nid]["data"]
            return node_data.get("value")

        t = sub.get("type")
        if t == "object" or "properties" in sub:
            props = sub.get("properties", {})
            src = val if isinstance(val, dict) else {}
            req = set(sub.get("required", []))
            for r in req:
                if r not in src:
                    raise SchemaValidationError(f"Missing required property {r!r} at {path}")
            out: dict[str, Any] = {}
            for k, prop_schema in props.items():
                child_path = f"{path}.{k}" if path else k
                out[k] = _project(prop_schema, src.get(k), child_path)
            return out

        if t == "array" or "items" in sub:
            items_schema = sub.get("items", {})
            src_list = val if isinstance(val, list) else []
            return [_project(items_schema, item, f"{path}[{i}]") for i, item in enumerate(src_list)]

        coerced = _coerce_value(val, sub, path)
        nid = graph.add(
            "value",
            {"slot": path, "value": coerced, "schema_type": t or "any"},
            move=move,
            for_=for_,
        )
        live[nid] = graph.nodes(live_only=True)[nid]
        bindings[path] = nid
        return coerced

    projected = _project(schema, values, "")
    # Guarantee 100% valid JSON round-trip
    json.dumps(projected)
    return {"json": projected, "bindings": bindings}


def render_bound_json(graph: TurnGraph, bindings: dict[str, str], schema: dict[str, Any]) -> str:
    """Re-verify all bound nodes are live in `graph` and serialize to valid JSON.

    Raises `SchemaValidationError` if any bound node was reverted or is missing.
    """
    validate_schema(schema)
    live = graph.nodes(live_only=True)
    for path, nid in bindings.items():
        if nid not in live:
            raise SchemaValidationError(f"Bound node {nid!r} at {path} was reverted or is not live")

    def _build(sub: dict[str, Any], path: str) -> Any:
        if path in bindings:
            return live[bindings[path]]["data"].get("value")
        t = sub.get("type")
        if t == "object" or "properties" in sub:
            return {
                k: _build(prop_schema, f"{path}.{k}" if path else k)
                for k, prop_schema in sub.get("properties", {}).items()
            }
        if t == "array" or "items" in sub:
            prefix = f"{path}["
            indices = sorted(
                {int(p[len(prefix):].split("]", 1)[0]) for p in bindings if p.startswith(prefix)}
            )
            items_schema = sub.get("items", {})
            return [_build(items_schema, f"{path}[{i}]") for i in indices]
        return _coerce_value(None, sub, path)

    return json.dumps(_build(schema, ""))
