"""Tests for organ.source.contract: declarations, typed results, parsers and the JSON Schemas."""

import json

import pytest

from organ.graph.errors import ContractError
from organ.source.contract import (LEVEL_FIELDS, SCHEMA_DIR, SCHEMA_ID, Hit, ListResult,
                                   ReadResult, Scope, Skip, Source, ToolDeclaration,
                                   guaranteed_fields, parse_list, parse_read, parse_timestamp)

def decl(**overrides):
    base = {"name": "t", "operation": "search", "access": "read", "level": 3,
            "guarantees": ["hits", "total", "truncated", "cursor", "scope"]}
    base.update(overrides)
    return base


def test_declaration_accepts_a_full_level_3_search():
    d = ToolDeclaration.from_dict(decl())
    assert d.schema == SCHEMA_ID
    assert d.level == 3


def test_declaration_level_0_needs_no_guarantees():
    d = ToolDeclaration(name="g", operation="search", access="read", level=0)
    assert d.guarantees == ()


@pytest.mark.parametrize("bad", [4, -1, "2", 2.0, True, None])
def test_declaration_rejects_bad_levels(bad):
    with pytest.raises(ContractError) as exc:
        ToolDeclaration(name="t", operation="search", access="read", level=bad)
    assert exc.value.reason == "invalid_level"


def test_declaration_rejects_unknown_operation_and_access():
    with pytest.raises(ContractError) as exc:
        ToolDeclaration(name="t", operation="delete", access="read", level=0)
    assert exc.value.reason == "unknown_operation"
    with pytest.raises(ContractError) as exc:
        ToolDeclaration(name="t", operation="search", access="admin", level=0)
    assert exc.value.reason == "invalid_access"


def test_declaration_level_needs_its_guarantees():
    with pytest.raises(ContractError) as exc:
        ToolDeclaration(name="t", operation="search", access="read", level=2,
                        guarantees=("hits",))
    assert exc.value.reason == "guarantee_missing"


def test_declaration_rejects_guarantees_the_operation_cannot_make():
    with pytest.raises(ContractError) as exc:
        ToolDeclaration(name="t", operation="read", access="read", level=1,
                        guarantees=("locator", "digest", "content", "hits"))
    assert exc.value.reason == "unknown_guarantee"


def test_declaration_rejects_unknown_keys_and_other_schema_ids():
    with pytest.raises(ContractError) as exc:
        ToolDeclaration.from_dict(decl(extra=1))
    assert exc.value.reason == "unknown_key"
    with pytest.raises(ContractError) as exc:
        ToolDeclaration.from_dict(decl(schema="rebar.source/v2"))
    assert exc.value.reason == "invalid_schema"


def test_declaration_from_dict_requires_its_keys():
    with pytest.raises(ContractError) as exc:
        ToolDeclaration.from_dict({"name": "t", "operation": "read", "access": "read"})
    assert exc.value.reason == "missing_key"


def test_guaranteed_fields_are_cumulative():
    assert guaranteed_fields("search", 1) == {"hits"}
    assert guaranteed_fields("search", 2) == {"hits", "total", "truncated", "cursor"}
    assert guaranteed_fields("read", 3) == {"locator", "digest", "content"}
    assert set(LEVEL_FIELDS) == {"catalogue", "search", "read", "query", "scan"}


def test_parse_search_page_into_typed_hits():
    payload = {
        "hits": [{"locator": "a.md", "digest": "sha256:1", "snippet": "x", "line": 3}],
        "total": 1, "truncated": False, "cursor": None,
        "scope": {"searched": ["root/"], "skipped": [{"locator": "b", "reason": "too_large"}],
                  "freshness": "2026-01-01T00:00:00Z"},
        "unknown_field": "ignored",
    }
    result = parse_list("search", payload)
    assert isinstance(result, ListResult)
    assert result.items == (Hit("a.md", "sha256:1", "x", 3),)
    assert result.total == 1 and result.truncated is False and result.cursor is None
    assert result.scope == Scope(("root/",), (Skip("b", "too_large"),),
                                 "2026-01-01T00:00:00Z")


def test_parse_catalogue_fills_title_and_searchable_defaults():
    result = parse_list("catalogue", {"sources": [{"id": "s1"}]})
    assert result.items == (Source(id="s1", title="s1", size=None, freshness=None,
                                   searchable=True),)


def test_parse_query_keeps_rows_and_key_columns():
    result = parse_list("query", {"rows": [{"id": 1, "v": "a"}], "key_columns": ["id"]})
    assert result.items == ({"id": 1, "v": "a"},)
    assert result.key_columns == ("id",)


@pytest.mark.parametrize("payload, reason", [
    ({}, "missing_items"),
    ({"hits": "nope"}, "missing_items"),
    ({"hits": [{"locator": "a"}]}, "missing_field"),
    ({"hits": [{"locator": "a", "digest": "d"}], "total": -1}, "wrong_type"),
    ({"hits": [{"locator": "a", "digest": "d"}], "truncated": "yes"}, "wrong_type"),
    ({"hits": [], "scope": {"skipped": [{"locator": "x"}]}}, "missing_field"),
    ({"hits": [], "scope": {"searched": [""]}}, "wrong_type"),
    ("not a mapping", "wrong_type"),
])
def test_parse_list_rejects_bad_shapes(payload, reason):
    with pytest.raises(ContractError) as exc:
        parse_list("search", payload)
    assert exc.value.reason == reason


def test_parse_list_refuses_unknown_operations():
    with pytest.raises(ContractError) as exc:
        parse_list("read", {})
    assert exc.value.reason == "unknown_operation"


def test_parse_read_requires_content_locator_and_digest():
    result = parse_read({"locator": "a.md", "digest": "sha256:1", "content": "hi"})
    assert result == ReadResult("a.md", "sha256:1", "hi", None)
    with pytest.raises(ContractError) as exc:
        parse_read({"locator": "a.md", "digest": "sha256:1"})
    assert exc.value.reason == "missing_field"


def test_parse_timestamp_accepts_z_and_offsets_and_rejects_text():
    assert parse_timestamp("2026-01-02T03:04:05Z").utcoffset().total_seconds() == 0
    assert parse_timestamp("2026-01-02T03:04:05+02:00").utcoffset().total_seconds() == 7200
    with pytest.raises(ContractError) as exc:
        parse_timestamp("last tuesday")
    assert exc.value.reason == "bad_timestamp"


SCHEMA_FILES = ("declaration", "catalogue", "search", "read", "query", "scan", "scope")


@pytest.mark.parametrize("name", SCHEMA_FILES)
def test_schema_files_are_json_schema_2020_12(name):
    doc = json.loads((SCHEMA_DIR / f"{name}.json").read_text(encoding="utf-8"))
    assert doc["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert doc["$id"].startswith("rebar.source/v1/")
    assert doc["type"] == "object"


@pytest.mark.parametrize("operation, file", [
    ("catalogue", "catalogue"), ("search", "search"), ("read", "read"),
    ("query", "query"), ("scan", "scan"),
])
def test_schema_required_keys_match_level_1_fields(operation, file):
    doc = json.loads((SCHEMA_DIR / f"{file}.json").read_text(encoding="utf-8"))
    assert set(doc["required"]) == set(LEVEL_FIELDS[operation][1])


def test_declaration_schema_enumerates_the_contract_values():
    doc = json.loads((SCHEMA_DIR / "declaration.json").read_text(encoding="utf-8"))
    props = doc["properties"]
    assert props["level"]["enum"] == [0, 1, 2, 3]
    assert props["operation"]["enum"] == ["catalogue", "search", "read", "query", "scan"]
    assert props["access"]["enum"] == ["read", "write"]
    assert props["schema"]["const"] == SCHEMA_ID
