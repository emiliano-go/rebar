"""Strict schema audit for generated generalization suites.

The split audit checks domain/template leakage; this audit checks that every
gold call is itself schema-valid and that non-state literals agree with the
query text.  The suite builder calls it before freezing and fails on errors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

_INT = ("integer", "int")
_NUM = ("number", "float", "double")


def _is_empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _type_errors(value: Any, prop: dict, path: str = "") -> list[str]:
    prop = prop if isinstance(prop, dict) else {}
    typ = str(prop.get("type") or "").lower()
    if not typ or typ == "any":
        return []
    if typ in ("string", "str"):
        return [] if isinstance(value, str) else [
            "%s expected string, got %s" % (path, type(value).__name__)]
    if typ in _INT:
        return [] if isinstance(value, int) and not isinstance(value, bool) \
            else ["%s expected integer, got %s" % (path, type(value).__name__)]
    if typ in _NUM:
        return [] if isinstance(value, (int, float)) and not isinstance(
            value, bool) else [
                "%s expected number, got %s" % (path, type(value).__name__)]
    if typ in ("boolean", "bool"):
        return [] if isinstance(value, bool) else [
            "%s expected boolean, got %s" % (path, type(value).__name__)]
    if typ in ("array", "list"):
        if not isinstance(value, list):
            return ["%s expected array, got %s" % (
                path, type(value).__name__)]
        errors = []
        items = prop.get("items") or {}
        for i, item in enumerate(value):
            errors.extend(_type_errors(item, items, "%s[%d]" % (path, i)))
        return errors
    if typ in ("object", "dict"):
        if not isinstance(value, dict):
            return ["%s expected object, got %s" % (
                path, type(value).__name__)]
        errors = []
        props = prop.get("properties") or {}
        for key, item in value.items():
            if key in props:
                errors.extend(_type_errors(
                    item, props[key], "%s.%s" % (path, key)))
        return errors
    return []


def _required_errors(value: Any, prop: dict, path: str = "") -> list[str]:
    prop = prop if isinstance(prop, dict) else {}
    typ = str(prop.get("type") or "").lower()
    if typ in ("object", "dict") and isinstance(value, dict):
        props = prop.get("properties") or {}
        errors = []
        for key in prop.get("required") or []:
            child = value.get(key)
            child_path = "%s.%s" % (path, key) if path else key
            if _is_empty(child):
                errors.append("%s required value missing/empty" % child_path)
            if key in props:
                errors.extend(_required_errors(child, props[key], child_path))
        return errors
    if typ in ("array", "list") and isinstance(value, list):
        errors = []
        items = prop.get("items") or {}
        for i, item in enumerate(value):
            errors.extend(_required_errors(
                item, items, "%s[%d]" % (path, i)))
        return errors
    return []


def _enum_errors(value: Any, prop: dict, path: str) -> list[str]:
    enum = prop.get("enum") if isinstance(prop, dict) else None
    if isinstance(enum, list) and enum and value not in enum:
        return ["%s value %r not in enum" % (path, value)]
    return []


def audit_suite_rows(rows: Iterable[dict]) -> dict:
    errors = []
    rows_n = 0
    calls_n = 0
    for row_index, row in enumerate(rows):
        rows_n += 1
        funcs = {str(fn.get("name")): fn for fn in row.get("functions") or []
                 if isinstance(fn, dict)}
        catalogue = {str(fn.get("name")): fn for fn in funcs.values()}
        chained = str(row.get("chained_param") or "")
        for call in row.get("calls") or []:
            calls_n += 1
            name = str(call.get("name") or "")
            args = dict(call.get("args") or {})
            fn = catalogue.get(name)
            if fn is None:
                errors.append("row %d: call %s not in functions" % (
                    row_index, name))
                continue
            params = fn.get("parameters") or {}
            props = params.get("properties") or {}
            required = list(params.get("required") or [])
            for key, value in args.items():
                if key not in props:
                    errors.append("row %d: %s unknown arg %s" % (
                        row_index, name, key))
                    continue
                errors.extend("%s.%s: %s" % (name, key, e) for e in
                              _type_errors(value, props[key],
                                           "%s.%s" % (name, key)))
                errors.extend("%s.%s: %s" % (name, key, e) for e in
                              _enum_errors(value, props[key],
                                           "%s.%s" % (name, key)))
                errors.extend(_required_errors(
                    value, props[key], "%s.%s" % (name, key)))
            for key in required:
                if _is_empty(args.get(key)):
                    errors.append("row %d: %s missing required arg %s" % (
                        row_index, name, key))
            # Non-state literals must be the same value in query and gold.
            for key, value in args.items():
                if chained and key == chained:
                    continue
                rendered = repr(value)
                if rendered not in str(row.get("query") or ""):
                    errors.append(
                        "row %d: query/gold literal mismatch for %s.%s (%r)"
                        % (row_index, name, key, rendered))
    return {
        "rows": rows_n,
        "calls": calls_n,
        "errors": len(errors),
        "examples": errors[:40],
        "ok": not errors,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    args = ap.parse_args(argv)
    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines()
            if line.strip()]
    result = audit_suite_rows(rows)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
