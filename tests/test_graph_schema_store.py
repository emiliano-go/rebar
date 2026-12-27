"""Tests for the tool-schema validator and the append-only evidence store."""

import pytest

from organ.graph.errors import SchemaError, StoreError
from organ.graph.schema import check_schema, validate
from organ.graph.store import EvidenceStore

SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "description": "where"},
        "days": {"type": "integer", "default": 1},
        "tags": {"type": "array", "items": {"type": "string"}},
        "unit": {"type": "string", "enum": ["c", "f"]},
    },
    "required": ["city"],
}


def _reason(fn, *args):
    with pytest.raises(SchemaError) as info:
        fn(*args)
    return info.value.reason, info.value.message


def test_valid_value_passes():
    validate({"city": "Oslo", "days": 3, "tags": ["a"], "unit": "c"}, SCHEMA)


def test_bool_is_not_integer_or_number():
    s = {"type": "integer"}
    assert _reason(validate, True, s)[0] == "wrong_type"
    assert _reason(validate, False, {"type": "number"})[0] == "wrong_type"
    validate(2.5, {"type": "number"})
    validate(None, {"type": "null"})


def test_wrong_nested_type_reports_path():
    reason, message = _reason(validate, {"city": "x", "tags": ["a", 2]}, SCHEMA)
    assert reason == "wrong_type"
    assert "$.tags[1]" in message


def test_missing_required():
    reason, message = _reason(validate, {"days": 1}, SCHEMA)
    assert reason == "missing_required"
    assert "city" in message


def test_unknown_property_rejected_by_default():
    reason, message = _reason(validate, {"city": "x", "zip": "1"}, SCHEMA)
    assert reason == "unknown_property"
    assert "$.zip" in message


def test_additional_properties_true_allows_unknown():
    s = {"type": "object", "properties": {}, "additionalProperties": True}
    validate({"anything": 1}, s)


def test_not_in_enum_reports_path():
    reason, message = _reason(validate, {"city": "x", "unit": "k"}, SCHEMA)
    assert reason == "not_in_enum"
    assert "$.unit" in message


@pytest.mark.parametrize("keyword", ["$ref", "oneOf", "pattern", "minimum", "format"])
def test_check_schema_rejects_unsupported_keyword(keyword):
    reason, message = _reason(check_schema, {"type": "object", keyword: 1})
    assert reason == "unsupported_keyword"
    assert keyword in message


def test_check_schema_rejects_unsupported_keyword_in_nested_property():
    bad = {"type": "object", "properties": {"x": {"type": "string", "maxLength": 3}}}
    assert _reason(check_schema, bad)[0] == "unsupported_keyword"


def test_check_schema_rejects_unknown_type_name():
    assert _reason(check_schema, {"type": "date"})[0] == "invalid_schema"


def test_check_schema_accepts_supported_subset():
    check_schema(SCHEMA)


def test_validate_checks_schema_first():
    assert _reason(validate, {}, {"type": "object", "not": {}})[0] == "unsupported_keyword"


def test_store_add_and_get_round_trip():
    store = EvidenceStore()
    a = store.add("text", "hello", "tool", source={"url": "u"})
    b = store.add("derived", {"n": 2}, "planner", parents=(a,), status="derived")
    assert (a, b) == ("ev_1", "ev_2")
    first = store.get(a)
    assert first["value"] == "hello"
    assert first["source"] == {"url": "u"}
    assert first["parents"] == ()
    assert store.get(b)["parents"] == (a,)
    assert len(store.get(a)["digest"]) == 64


def test_digest_is_canonical():
    store = EvidenceStore()
    a = store.add("record", {"b": 1, "a": 2}, "tool")
    b = store.add("record", {"a": 2, "b": 1}, "tool")
    assert store.get(a)["digest"] == store.get(b)["digest"]


def test_get_returns_deep_copy():
    store = EvidenceStore()
    eid = store.add("collection", {"xs": [1]}, "tool")
    item = store.get(eid)
    item["value"]["xs"].append(2)
    item["status"] = "verified"
    assert store.get(eid)["value"] == {"xs": [1]}
    assert store.get(eid)["status"] == "raw"


def test_items_returns_copies_in_order():
    store = EvidenceStore()
    store.add("number", 1, "tool")
    store.add("number", 2, "tool")
    listing = store.items()
    assert [i["value"] for i in listing] == [1, 2]
    listing[0]["value"] = 99
    assert store.get("ev_1")["value"] == 1


def test_store_has_no_mutators():
    store = EvidenceStore()
    for name in ("update", "delete", "remove", "set", "clear"):
        assert not hasattr(store, name)


@pytest.mark.parametrize("kwargs, reason", [
    ({"kind": "blob"}, "unknown_kind"),
    ({"status": "maybe"}, "unknown_status"),
    ({"produced_by": " "}, "empty_producer"),
    ({"parents": ["ev_1"]}, "wrong_type"),
    ({"parents": ("ev_9",)}, "unknown_parent"),
    ({"kind": "derived"}, "derived_without_parents"),
    ({"source": {"f": object()}}, "not_json"),
    ({"value": {1, 2}}, "not_json"),
])
def test_store_rejections(kwargs, reason):
    store = EvidenceStore()
    store.add("text", "seed", "tool")
    base = {"kind": "text", "value": "v", "produced_by": "tool"}
    base.update(kwargs)
    with pytest.raises(StoreError) as info:
        store.add(**base)
    assert info.value.reason == reason
    assert len(store.items()) == 1


def test_get_unknown_id_raises():
    with pytest.raises(StoreError) as info:
        EvidenceStore().get("ev_1")
    assert info.value.reason == "unknown_id"
