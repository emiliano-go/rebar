"""Tests for organ.internal.collections_ops (M2): filter, sort, count, group, aggregate, sets."""

import math

import pytest

from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.executor import Catalogue, Executor, Operation
from organ.graph.store import EvidenceStore
from organ.internal.collections_ops import (MAX_CONDITIONS, MAX_ITEMS, PARAMETERS,
                                            collection_operations, evaluate)

ROWS = [
    {"name": "apple", "price": 3, "tag": "fruit", "stock": 10},
    {"name": "bread", "price": 1.5, "tag": "bakery", "stock": 0},
    {"name": "cherry", "price": 3, "tag": None, "stock": 4},
    {"name": "donut", "price": 2, "tag": "bakery", "stock": 7},
]


def where(combine, *conditions):
    return {"combine": combine, "conditions": list(conditions)}


def cond(field, op, value=None, **extra):
    out = {"field": field, "op": op}
    if value is not None or op not in ("is_null", "not_null"):
        out["value"] = value
    out.update(extra)
    return out


def names(result):
    assert result.status == "done", (result.status, result.reason)
    return [row["name"] for row in result.value]


def refused(result, status, reason):
    assert (result.status, result.reason) == (status, reason)
    assert result.value is None


def test_operation_metadata_and_strict_schema():
    (op,) = collection_operations()
    assert isinstance(op, Operation)
    assert (op.name, op.access, op.producer) == (
        "M2_collection", "read", "organ.internal.collections_ops")
    assert PARAMETERS["additionalProperties"] is False
    assert PARAMETERS["required"] == ["operation"]


# --- filter and predicates ----------------------------------------------------------------

def test_filter_all_and_any_combine():
    result = evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("price", "ge", 2), cond("stock", "gt", 0))})
    assert names(result) == ["apple", "cherry", "donut"]
    result = evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "any", cond("stock", "eq", 0), cond("price", "lt", 2))})
    assert names(result) == ["bread"]


@pytest.mark.parametrize("op, value, expected", [
    ("eq", 3, ["apple", "cherry"]),
    ("ne", 3, ["bread", "donut"]),
    ("lt", 2, ["bread"]),
    ("le", 2, ["bread", "donut"]),
    ("gt", 2, ["apple", "cherry"]),
    ("ge", 2, ["apple", "cherry", "donut"]),
    ("in", [1.5, 2], ["bread", "donut"]),
])
def test_numeric_operators(op, value, expected):
    result = evaluate({"operation": "filter", "items": ROWS,
                       "predicate": where("all", cond("price", op, value))})
    assert names(result) == expected


def test_string_operators_and_null_equality():
    by_prefix = evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("name", "startswith", "b"))})
    assert names(by_prefix) == ["bread"]
    by_text = evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("name", "contains", "rr"))})
    assert names(by_text) == ["cherry"]
    null_tag = evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("tag", "eq", None))})
    assert names(null_tag) == ["cherry"]
    not_null = evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("tag", "not_null"))})
    assert names(not_null) == ["apple", "bread", "donut"]
    is_null = evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("tag", "is_null"))})
    assert names(is_null) == ["cherry"]


def test_in_accepts_null_element_for_null_fields():
    result = evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("tag", "in", [None, "fruit"]))})
    assert names(result) == ["apple", "cherry"]


def test_bool_fields_support_equality_only():
    rows = [{"id": 1, "ok": True}, {"id": 2, "ok": False}]
    result = evaluate({"operation": "filter", "items": rows, "predicate": where(
        "all", cond("ok", "eq", True))})
    assert [r["id"] for r in result.value] == [1]
    refused(evaluate({"operation": "filter", "items": rows, "predicate": where(
        "all", cond("ok", "gt", False))}), "failed", "type_mismatch")


def test_empty_items_filter_to_empty():
    result = evaluate({"operation": "filter", "items": [], "predicate": where(
        "all", cond("price", "gt", 1))})
    assert result.status == "done" and result.value == []


def test_filter_evidence_records_input_and_output_counts():
    result = evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("price", "eq", 3))})
    ((kind, value, source),) = result.evidence
    assert kind == "collection" and len(value) == 2
    assert source == {"operation": "filter", "input_count": 4}


# --- sort -----------------------------------------------------------------------------------

def test_sort_multi_key_is_stable_and_mixes_directions():
    result = evaluate({"operation": "sort", "items": ROWS, "sort_by": [
        {"field": "price", "order": "desc"}, {"field": "name", "order": "asc"}]})
    assert names(result) == ["apple", "cherry", "donut", "bread"]


def test_sort_is_stable_for_equal_keys():
    rows = [{"k": 1, "id": "a"}, {"k": 0, "id": "b"}, {"k": 1, "id": "c"}]
    desc = evaluate({"operation": "sort", "items": rows,
                     "sort_by": [{"field": "k", "order": "desc"}]})
    assert [r["id"] for r in desc.value] == ["a", "c", "b"]


def test_sort_strings_and_does_not_mutate_input():
    snapshot = [dict(r) for r in ROWS]
    result = evaluate({"operation": "sort", "items": ROWS,
                       "sort_by": [{"field": "name", "order": "desc"}]})
    assert names(result) == ["donut", "cherry", "bread", "apple"]
    assert ROWS == snapshot


def test_sort_refuses_null_keys_as_ambiguous():
    refused(evaluate({"operation": "sort", "items": ROWS,
                      "sort_by": [{"field": "tag", "order": "asc"}]}),
            "ambiguous", "null_in_sort_key")


def test_sort_refuses_non_scalar_and_mixed_keys():
    refused(evaluate({"operation": "sort", "items": [{"k": [1]}, {"k": [2]}],
                      "sort_by": [{"field": "k", "order": "asc"}]}),
            "failed", "non_scalar_field")
    refused(evaluate({"operation": "sort", "items": [{"k": 1}, {"k": "1"}],
                      "sort_by": [{"field": "k", "order": "asc"}]}),
            "failed", "mixed_field_types")


def test_sort_key_validation():
    refused(evaluate({"operation": "sort", "items": ROWS, "sort_by": []}),
            "failed", "invalid_sort_keys")
    # Schema violations are caught before the operation runs.
    assert evaluate({"operation": "sort", "items": ROWS, "sort_by": [
        {"field": "name", "order": "up"}]}).reason == "not_in_enum"
    assert evaluate({"operation": "sort", "items": ROWS, "sort_by": [
        {"field": 5, "order": "asc"}]}).reason == "wrong_type"
    keys = [{"field": "name", "order": "asc"}] * 5
    refused(evaluate({"operation": "sort", "items": ROWS, "sort_by": keys}),
            "failed", "invalid_sort_keys")


def test_sort_of_empty_items_is_empty():
    result = evaluate({"operation": "sort", "items": [],
                       "sort_by": [{"field": "name", "order": "asc"}]})
    assert result.status == "done" and result.value == []


# --- count ----------------------------------------------------------------------------------

def test_count_with_and_without_predicate():
    assert evaluate({"operation": "count", "items": ROWS}).value == 4
    result = evaluate({"operation": "count", "items": ROWS, "predicate": where(
        "all", cond("tag", "eq", "bakery"))})
    assert result.value == 2
    ((kind, value, source),) = result.evidence
    assert kind == "number" and value == 2 and source["input_count"] == 4


def test_count_of_empty_is_zero():
    assert evaluate({"operation": "count", "items": []}).value == 0


# --- group ----------------------------------------------------------------------------------

def test_group_keeps_first_seen_order_and_indexes():
    result = evaluate({"operation": "group", "items": ROWS, "field": "tag"})
    assert result.status == "done"
    assert [g["key"] for g in result.value] == ["fruit", "bakery", None]
    bakery = result.value[1]
    assert bakery == {"key": "bakery", "count": 2, "indexes": [1, 3]}


def test_group_by_numeric_key_normalises_integral_floats():
    rows = [{"p": 2}, {"p": 2.0}, {"p": 3}]
    result = evaluate({"operation": "group", "items": rows, "field": "p"})
    assert [(g["key"], g["count"]) for g in result.value] == [(2, 2), (3, 1)]


def test_group_refuses_mixed_key_kinds():
    refused(evaluate({"operation": "group", "items": [{"k": 1}, {"k": "1"}], "field": "k"}),
            "failed", "mixed_field_types")


# --- aggregate ------------------------------------------------------------------------------

def test_sum_avg_min_max_are_exact():
    base = {"operation": "aggregate", "items": ROWS, "field": "price"}
    total = evaluate(dict(base, aggregate="sum")).value
    assert total["value"] == 9.5 and total["exact"] == "19/2" and total["count"] == 4
    assert evaluate(dict(base, aggregate="avg")).value["exact"] == "19/8"
    assert evaluate(dict(base, aggregate="min")).value["value"] == 1.5
    assert evaluate(dict(base, aggregate="max")).value["value"] == 3


def test_aggregate_with_predicate_limits_rows():
    result = evaluate({"operation": "aggregate", "items": ROWS, "field": "stock",
                       "aggregate": "sum", "predicate": where(
                           "all", cond("tag", "eq", "bakery"))})
    assert result.value["value"] == 7
    assert result.value["count"] == 2


def test_sum_of_empty_is_zero_but_min_of_empty_is_missing():
    assert evaluate({"operation": "aggregate", "items": [], "field": "p",
                     "aggregate": "sum"}).value["value"] == 0
    refused(evaluate({"operation": "aggregate", "items": [], "field": "p",
                      "aggregate": "min"}), "missing", "empty_input")


def test_aggregate_refuses_nulls_and_non_numbers():
    refused(evaluate({"operation": "aggregate", "items": ROWS, "field": "tag",
                      "aggregate": "sum"}), "ambiguous", "null_in_aggregate")
    strings = [{"s": "a"}, {"s": "b"}]
    refused(evaluate({"operation": "aggregate", "items": strings, "field": "s",
                      "aggregate": "sum"}), "failed", "type_mismatch")
    bools = [{"b": True}]
    refused(evaluate({"operation": "aggregate", "items": bools, "field": "b",
                      "aggregate": "sum"}), "failed", "type_mismatch")


def test_aggregate_sum_of_floats_is_exact_decimal():
    rows = [{"x": 0.1}, {"x": 0.2}]
    result = evaluate({"operation": "aggregate", "items": rows, "field": "x",
                       "aggregate": "sum"})
    assert result.value["exact"] == "3/10"


# --- set operations -------------------------------------------------------------------------

def test_union_intersection_difference_keep_types_apart():
    union = evaluate({"operation": "union", "left": [1, 1.0, "1", True],
                      "right": [True, 2, None]})
    assert union.value == [1, "1", True, 2, None]
    inter = evaluate({"operation": "intersection", "left": [1, 2, 3, 2],
                      "right": [3, 1, 4]})
    assert inter.value == [1, 3]
    diff = evaluate({"operation": "difference", "left": [1, "1", 2],
                     "right": ["1"]})
    assert diff.value == [1, 2]


def test_set_operations_on_empty_inputs():
    assert evaluate({"operation": "union", "left": [], "right": []}).value == []
    assert evaluate({"operation": "intersection", "left": [1], "right": []}).value == []
    assert evaluate({"operation": "difference", "left": [], "right": [1]}).value == []


def test_set_operations_refuse_records_and_nested_values():
    refused(evaluate({"operation": "union", "left": [{"a": 1}], "right": []}),
            "failed", "non_scalar_element")
    refused(evaluate({"operation": "union", "left": [[1]], "right": []}),
            "failed", "non_scalar_element")


# --- argument discipline --------------------------------------------------------------------

def test_arguments_not_used_by_the_operation_are_refused():
    refused(evaluate({"operation": "count", "items": ROWS, "field": "price"}),
            "failed", "unexpected_argument")
    refused(evaluate({"operation": "union", "left": [], "right": [], "items": ROWS}),
            "failed", "unexpected_argument")


def test_missing_arguments_are_refused():
    refused(evaluate({"operation": "filter", "items": ROWS}), "failed", "missing_argument")
    refused(evaluate({"operation": "group", "items": ROWS}), "failed", "missing_argument")
    refused(evaluate({"operation": "aggregate", "items": ROWS, "field": "price"}),
            "failed", "missing_argument")
    refused(evaluate({"operation": "difference", "left": []}), "failed", "missing_argument")


def test_unknown_operation_and_schema_violations():
    assert evaluate({"operation": "delete", "items": ROWS}).reason == "not_in_enum"
    assert evaluate({"operation": "count", "items": ROWS, "x": 1}).reason == "unknown_property"
    assert evaluate({"items": ROWS}).reason == "missing_required"
    assert evaluate({"operation": "count", "items": "rows"}).reason == "wrong_type"
    assert evaluate({"operation": "filter", "items": ROWS, "predicate": {
        "combine": "some", "conditions": []}}).reason == "not_in_enum"
    assert evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", {"field": "p", "op": "matches", "value": 1})}).reason == "not_in_enum"
    assert evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", {"field": "p", "op": "eq", "value": 1, "extra": True})}
    ).reason == "unknown_property"


def test_non_dict_arguments_refuse():
    refused(evaluate(["count"]), "failed", "wrong_type")
    refused(evaluate(None), "failed", "wrong_type")


# --- adversarial data -----------------------------------------------------------------------

def test_items_must_be_records():
    # The schema requires object items, so these never reach the operation.
    assert evaluate({"operation": "count", "items": [1, 2]}).reason == "wrong_type"
    assert evaluate({"operation": "count", "items": [["a"]]}).reason == "wrong_type"
    assert evaluate({"operation": "count", "items": "rows"}).reason == "wrong_type"


def test_missing_field_in_any_record_refuses():
    rows = [{"p": 1}, {"q": 2}]
    refused(evaluate({"operation": "filter", "items": rows, "predicate": where(
        "all", cond("p", "eq", 1))}), "failed", "missing_field")


def test_nested_value_in_filtered_field_refuses():
    rows = [{"p": {"x": 1}}, {"p": 2}]
    refused(evaluate({"operation": "filter", "items": rows, "predicate": where(
        "all", cond("p", "eq", 2))}), "failed", "non_scalar_field")


def test_non_finite_numbers_are_not_scalars():
    rows = [{"p": math.nan}, {"p": 1}]
    refused(evaluate({"operation": "count", "items": rows, "predicate": where(
        "all", cond("p", "eq", 1))}), "failed", "non_scalar_field")


def test_null_in_ordering_comparison_is_ambiguous_not_false():
    refused(evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("tag", "gt", "a"))}), "ambiguous", "null_in_comparison")


def test_comparing_across_kinds_refuses():
    refused(evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("price", "eq", "3"))}), "failed", "type_mismatch")
    refused(evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("price", "lt", "3"))}), "failed", "type_mismatch")
    refused(evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("name", "startswith", 3))}), "failed", "type_mismatch")
    refused(evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("price", "contains", "3"))}), "failed", "type_mismatch")


def test_in_with_mixed_element_kinds_refuses():
    refused(evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("price", "in", [3, "3"]))}), "failed", "type_mismatch")


def test_non_scalar_predicate_value_refuses():
    refused(evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("price", "eq", [3]))}), "failed", "non_scalar_value")
    refused(evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", cond("price", "in", []))}), "failed", "wrong_type")


def test_null_test_must_not_carry_a_value():
    refused(evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", {"field": "tag", "op": "is_null", "value": None})}),
            "failed", "unexpected_value")


def test_condition_without_value_refuses():
    refused(evaluate({"operation": "filter", "items": ROWS, "predicate": where(
        "all", {"field": "price", "op": "eq"})}), "failed", "missing_value")


def test_empty_and_oversized_predicates_refuse():
    refused(evaluate({"operation": "filter", "items": ROWS, "predicate": where("all")}),
            "failed", "empty_predicate")
    many = [cond("price", "gt", 0)] * (MAX_CONDITIONS + 1)
    refused(evaluate({"operation": "filter", "items": ROWS, "predicate": where("all", *many)}),
            "failed", "too_many_conditions")


def test_too_many_items_refuses():
    rows = [{"p": 1}] * (MAX_ITEMS + 1)
    refused(evaluate({"operation": "count", "items": rows}), "failed", "too_many_items")
    refused(evaluate({"operation": "union", "left": [1] * (MAX_ITEMS + 1), "right": []}),
            "failed", "too_many_items")


def test_predicate_does_not_evaluate_python_expressions():
    # The value is data. Strings that look like code are compared, never run.
    result = evaluate({"operation": "filter", "items": [{"s": "__import__('os')"}],
                       "predicate": where("all", cond("s", "eq", "__import__('os')"))})
    assert len(result.value) == 1


def test_bool_is_not_a_number_for_aggregates_or_ordering():
    rows = [{"n": True}, {"n": 2}]
    refused(evaluate({"operation": "filter", "items": rows, "predicate": where(
        "all", cond("n", "gt", 1))}), "failed", "mixed_field_types")
    only_bools = [{"n": True}, {"n": False}]
    refused(evaluate({"operation": "filter", "items": only_bools, "predicate": where(
        "all", cond("n", "gt", 1))}), "failed", "type_mismatch")


# --- executor integration -------------------------------------------------------------------

def test_runs_through_the_graph_executor():
    store = EvidenceStore()
    executor = Executor(Catalogue(collection_operations()), store)
    node = TaskNode(id="n1", operation="M2_collection", arguments={
        "operation": "aggregate", "items": ROWS, "field": "stock", "aggregate": "sum"})
    (obs,) = executor.execute(PlanDelta(turn_id="t1", planner_step=0, add_nodes=(node,)))
    assert obs.status == "done"
    assert obs.value["value"] == 21
    assert store.get(obs.evidence_ids[0])["kind"] == "number"
