"""Strict JSON-Schema subset for tool parameters: checks the schema, then validates values."""

from __future__ import annotations

from typing import Any

from organ.graph.errors import SchemaError

KEYWORDS = frozenset({"type", "properties", "required", "items", "enum", "description",
                      "default", "additionalProperties", "title"})
TYPES = ("object", "string", "integer", "number", "boolean", "array", "null")


def check_schema(schema: dict[str, Any], path: str = "$") -> None:
    """Raise SchemaError if `schema` uses anything outside the supported subset."""
    if not isinstance(schema, dict):
        raise SchemaError("invalid_schema", f"{path}: schema must be an object")
    for key in schema:
        if key not in KEYWORDS:
            raise SchemaError("unsupported_keyword", f"{path}: keyword {key!r} is not supported")
    if "type" in schema and schema["type"] not in TYPES:
        raise SchemaError("invalid_schema", f"{path}: type must be one of {TYPES}")
    if "required" in schema:
        req = schema["required"]
        if not isinstance(req, list) or not all(isinstance(r, str) for r in req):
            raise SchemaError("invalid_schema", f"{path}: required must be a list of strings")
    if "enum" in schema and not isinstance(schema["enum"], list):
        raise SchemaError("invalid_schema", f"{path}: enum must be a list")
    if "additionalProperties" in schema and not isinstance(schema["additionalProperties"], bool):
        raise SchemaError("invalid_schema", f"{path}: additionalProperties must be a boolean")
    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, dict):
            raise SchemaError("invalid_schema", f"{path}: properties must be an object")
        for name, sub in props.items():
            check_schema(sub, f"{path}.{name}")
    if "items" in schema:
        check_schema(schema["items"], f"{path}[]")


def _matches(value: Any, type_name: str) -> bool:
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "null":
        return value is None
    if isinstance(value, bool):
        return False
    if type_name == "integer":
        return isinstance(value, int)
    return isinstance(value, (int, float))  # number


def _walk(value: Any, schema: dict[str, Any], path: str) -> None:
    if "type" in schema and not _matches(value, schema["type"]):
        raise SchemaError("wrong_type",
                          f"{path}: expected {schema['type']}, got {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaError("not_in_enum", f"{path}: {value!r} is not an allowed value")
    if isinstance(value, dict) and ("properties" in schema or "required" in schema
                                    or "additionalProperties" in schema):
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                raise SchemaError("missing_required", f"{path}: missing required {name!r}")
        for key, item in value.items():
            if key in props:
                _walk(item, props[key], f"{path}.{key}")
            elif not schema.get("additionalProperties", False):
                raise SchemaError("unknown_property", f"{path}.{key}: unknown property")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            _walk(item, schema["items"], f"{path}[{i}]")


def validate(value: Any, schema: dict[str, Any]) -> None:
    """Raise SchemaError if `value` does not match `schema`. Checks the schema first."""
    check_schema(schema)
    _walk(value, schema, "$")
