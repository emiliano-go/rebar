"""Tests for organ.internal.adapters: statements, record rows, table rows and tool results."""

import pytest

from organ.graph.store import EvidenceStore
from organ.internal import adapters
from organ.internal.factset import FactSet, Value


def _expense_schema():
    return adapters.RowSchema.from_json({"entity_field": "id", "fields": {
        "amount": {"field": "amount", "vtype": "number", "unit_field": "currency"},
        "category": {"field": "category", "vtype": "text"},
        "date": {"field": "date", "vtype": "date"},
    }})


def test_schema_parses_units_and_refuses_bad_shapes():
    schema = _expense_schema()
    assert schema.fields["amount"].unit_field == "currency"
    with pytest.raises(adapters.AdapterError):
        adapters.RowSchema.from_json({"fields": {"x": {"field": "x", "vtype": "blob"}}})
    with pytest.raises(adapters.AdapterError):
        adapters.RowSchema.from_json({"fields": {"x": {"field": "x", "vtype": "text",
                                                        "unit": "kg"}}})
    with pytest.raises(adapters.AdapterError):
        adapters.RowSchema.from_json({"fields": {"x": {"field": "x", "vtype": "number",
                                                        "unit": "kg", "unit_field": "u"}}})


def test_rows_write_raw_records_and_one_fact_per_field_with_parents():
    store = EvidenceStore()
    report = adapters.from_rows(store, [{"id": "e1", "amount": 12.5, "currency": "USD",
                                         "category": "food", "date": "2026-03-02"}],
                                _expense_schema(), complete=True)
    assert len(report.raw) == 1 and len(report.facts) == 3
    fs = FactSet(store)
    amount = fs.find("amount", "e1")[0]
    assert amount.value == Value.number(12.5, "USD")
    assert amount.complete is True
    assert amount.source == report.raw[0]
    assert store.get(report.facts[0])["parents"] == (report.raw[0],)


def test_absent_and_null_fields_produce_no_fact_and_are_reported():
    store = EvidenceStore()
    report = adapters.from_rows(store, [{"id": "e2", "amount": 7, "currency": None,
                                         "category": None, "date": "2026-04"}],
                                _expense_schema(), complete=False)
    assert len(report.facts) == 1
    fields = {(a["attribute"], a["field"]) for a in report.absent}
    assert fields == {("amount", "currency"), ("category", "category")}
    assert FactSet(store).find("category") == ()


def test_a_bad_value_refuses_the_whole_batch_and_writes_nothing():
    store = EvidenceStore()
    rows = [{"id": "e1", "amount": 1, "currency": "USD", "category": "a", "date": "2026-01-01"},
            {"id": "e2", "amount": 2, "currency": "USD", "category": "b", "date": "2026-13-01"}]
    with pytest.raises(adapters.AdapterError) as info:
        adapters.from_rows(store, rows, _expense_schema(), complete=True)
    assert info.value.reason == "bad_value"
    assert store.items() == []


def test_unit_field_with_non_letters_is_refused_as_a_bad_value():
    store = EvidenceStore()
    rows = [{"id": "e1", "amount": 1, "currency": "US$", "category": "a", "date": "2026-01-01"}]
    with pytest.raises(adapters.AdapterError) as info:
        adapters.from_rows(store, rows, _expense_schema(), complete=True)
    assert info.value.reason == "bad_value" and store.items() == []


def test_not_json_rows_are_refused_before_writing():
    store = EvidenceStore()
    with pytest.raises(adapters.AdapterError) as info:
        adapters.from_rows(store, [{"id": "e1", "amount": float("nan"), "currency": "USD",
                                    "category": "a", "date": "2026-01-01"}],
                           _expense_schema(), complete=True)
    assert info.value.reason == "not_json" and store.items() == []


def test_same_entity_in_two_rows_keeps_both_values_visible_as_conflict():
    store = EvidenceStore()
    rows = [{"id": "e1", "amount": 1, "currency": "USD", "category": "a", "date": "2026-01-01"},
            {"id": "e1", "amount": 2, "currency": "USD", "category": "a", "date": "2026-01-01"}]
    adapters.from_rows(store, rows, _expense_schema(), complete=True)
    assert FactSet(store).lookup("e1", "amount").status == "conflict"


def test_table_rows_use_the_key_column_and_refuse_duplicate_keys():
    schema = adapters.RowSchema.from_json({"fields": {
        "birth_date": {"field": "birth_date", "vtype": "date"},
        "manager": {"field": "manager", "vtype": "entity"}}})
    store = EvidenceStore()
    rows = [{"id": "alice", "birth_date": "1990-06-15", "manager": "bob"},
            {"id": "bob", "birth_date": "1985-01-02", "manager": None}]
    report = adapters.from_table(store, "people", rows, ["id"], schema, complete=True)
    assert len(report.facts) == 3
    assert FactSet(store).lookup("alice", "manager").value == Value("entity", "bob")
    with pytest.raises(adapters.AdapterError) as info:
        adapters.from_table(EvidenceStore(), "people", rows + [rows[0]], ["id"], schema,
                            complete=True)
    assert info.value.reason == "duplicate_key"


def test_composite_table_key_is_table_prefixed_and_requires_every_column():
    schema = adapters.RowSchema.from_json({"fields": {"n": {"field": "n", "vtype": "number"}}})
    store = EvidenceStore()
    adapters.from_table(store, "ledger", [{"year": 2026, "seq": 3, "n": 4}],
                        ["year", "seq"], schema, complete=True)
    assert FactSet(store).find("n")[0].entity == "ledger/year=2026|seq=3"
    with pytest.raises(adapters.AdapterError) as info:
        adapters.from_table(EvidenceStore(), "ledger", [{"year": 2026, "n": 4}],
                            ["year", "seq"], schema, complete=True)
    assert info.value.reason == "missing_key"


def test_table_needs_key_columns_and_rows_need_an_entity():
    schema = adapters.RowSchema.from_json({"fields": {"n": {"field": "n", "vtype": "number"}}})
    with pytest.raises(adapters.AdapterError):
        adapters.from_table(EvidenceStore(), "t", [], [], schema, complete=True)
    keyed = adapters.RowSchema.from_json({"entity_field": "id",
                                          "fields": {"n": {"field": "n", "vtype": "number"}}})
    with pytest.raises(adapters.AdapterError) as info:
        adapters.from_rows(EvidenceStore(), [{"n": 1}], keyed, complete=True)
    assert info.value.reason == "missing_key"
    with pytest.raises(adapters.AdapterError) as info:
        adapters.from_rows(EvidenceStore(), [{"n": 1}], schema, complete=True)
    assert info.value.reason == "bad_schema"


def test_statements_keep_their_typed_value_and_are_never_complete():
    store = EvidenceStore()
    report = adapters.from_statements(store, [
        {"statement_id": "m7", "subject": "alice", "attribute": "Birth date",
         "value": "1990-06-15", "vtype": "date"},
        {"statement_id": "m8", "subject": "e1", "attribute": "amount", "value": "12.5",
         "vtype": "number", "unit": "USD", "confidence": 0.8},
    ])
    fs = FactSet(store)
    assert len(report.facts) == 2
    assert fs.lookup("alice", "birth_date").value == Value.date("1990-06-15")
    amount = fs.find("amount", "e1")[0]
    assert amount.complete is False and amount.confidence == 0.8
    assert store.get(report.raw[1])["value"]["statement_id"] == "m8"


def test_a_bad_statement_value_refuses_the_batch():
    store = EvidenceStore()
    with pytest.raises(adapters.AdapterError) as info:
        adapters.from_statements(store, [
            {"statement_id": "m1", "subject": "alice", "attribute": "age", "value": "3",
             "vtype": "number"},
            {"statement_id": "m2", "subject": "alice", "attribute": "age", "value": "three",
             "vtype": "number"}])
    assert info.value.reason == "bad_value" and store.items() == []


def test_statement_with_unknown_keys_is_refused():
    with pytest.raises(adapters.AdapterError):
        adapters.from_statements(EvidenceStore(), [
            {"statement_id": "m1", "subject": "a", "attribute": "b", "value": "c",
             "vtype": "text", "sentence": "free text"}])


def test_tool_result_object_or_list_becomes_rows_and_is_not_complete_by_default():
    schema = adapters.RowSchema.from_json({"entity_field": "id", "fields": {
        "temp": {"field": "temp", "vtype": "number", "unit": "C"}}})
    store = EvidenceStore()
    report = adapters.from_tool_result(store, "weather", [{"id": "oslo", "temp": -3}], schema)
    assert len(report.facts) == 1
    assert FactSet(store).find("temp")[0].complete is False
    single = adapters.from_tool_result(store, "weather", {"id": "rome", "temp": 14}, schema,
                                       complete=True)
    assert len(single.facts) == 1
    assert FactSet(store).find("temp", "rome")[0].complete is True


def test_tool_result_of_the_wrong_shape_is_refused():
    schema = adapters.RowSchema.from_json({"entity_field": "id", "fields": {
        "temp": {"field": "temp", "vtype": "number"}}})
    with pytest.raises(adapters.AdapterError) as info:
        adapters.from_tool_result(EvidenceStore(), "weather", "sunny", schema)
    assert info.value.reason == "wrong_type"
