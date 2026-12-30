"""Tests for organ.internal.program: checker, interpreter, outcomes, and the executor operation.

The same programs run unchanged over three sources built from one small world: saved memory
statements, record rows, and table rows. Only the completeness flag differs by source.
"""

import copy
import json

import pytest

from organ.graph.errors import GraphError
from organ.graph.executor import Catalogue
from organ.graph.store import EvidenceStore
from organ.internal import adapters, program
from organ.internal.factset import FactSet

TODAY = "2026-12-27"

PEOPLE = [
    {"id": "alice", "birth_date": "1990-06-15", "manager": "bob"},
    {"id": "bob", "birth_date": "1985-01-02", "manager": "carol"},
    {"id": "carol", "birth_date": "1970-09-30", "manager": None},
]
EXPENSES = [
    {"id": "e1", "amount": 12.5, "currency": "USD", "category": "food"},
    {"id": "e2", "amount": 7, "currency": "USD", "category": "travel"},
    {"id": "e3", "amount": 20, "currency": "USD", "category": "food"},
]


def _person_schema():
    return adapters.RowSchema.from_json({"entity_field": "id", "fields": {
        "birth_date": {"field": "birth_date", "vtype": "date"},
        "manager": {"field": "manager", "vtype": "entity"}}})


def _expense_schema():
    return adapters.RowSchema.from_json({"entity_field": "id", "fields": {
        "amount": {"field": "amount", "vtype": "number", "unit_field": "currency"},
        "category": {"field": "category", "vtype": "text"}}})


def _memory_store():
    statements = []
    for person in PEOPLE:
        statements.append({"statement_id": f"m-{person['id']}-b", "subject": person["id"],
                           "attribute": "birth_date", "value": person["birth_date"],
                           "vtype": "date"})
        if person["manager"]:
            statements.append({"statement_id": f"m-{person['id']}-m", "subject": person["id"],
                               "attribute": "manager", "value": person["manager"],
                               "vtype": "entity"})
    for row in EXPENSES:
        statements.append({"statement_id": f"m-{row['id']}-a", "subject": row["id"],
                           "attribute": "amount", "value": str(row["amount"]), "vtype": "number",
                           "unit": row["currency"]})
        statements.append({"statement_id": f"m-{row['id']}-c", "subject": row["id"],
                           "attribute": "category", "value": row["category"], "vtype": "text"})
    store = EvidenceStore()
    adapters.from_statements(store, statements)
    return store


def _row_store():
    store = EvidenceStore()
    adapters.from_rows(store, PEOPLE, _person_schema(), complete=True)
    adapters.from_rows(store, EXPENSES, _expense_schema(), complete=True)
    return store


def _table_store():
    store = EvidenceStore()
    adapters.from_table(store, "people", PEOPLE, ["id"], _person_schema(), complete=True)
    adapters.from_table(store, "expenses", EXPENSES, ["id"], _expense_schema(), complete=True)
    return store


SOURCES = {"memory": _memory_store, "rows": _row_store, "table": _table_store}


def _entity(eid):
    return {"op": "entity", "id": eid}


def _get(eid, attribute):
    return {"op": "get", "entity": _entity(eid), "attribute": attribute}


def _food():
    return {"op": "filter", "input": {"op": "find", "attribute": "amount"},
            "where": {"cmp": {"cmp": "eq", "left": {"attr": "category"},
                              "right": {"lit": {"vtype": "text", "value": "food"}}}}}


PROGRAMS = {
    "total_food": {"version": 1, "return": {"op": "aggregate", "fn": "sum", "input": _food()}},
    "food_count": {"version": 1, "return": {"op": "count", "input": _food()}},
    "alice_age": {"version": 1, "return": {"op": "age", "birth": _get("alice", "birth_date")}},
    "alice_older": {"version": 1, "return": {"op": "compare", "cmp": "gt",
                                             "left": _get("alice", "birth_date"),
                                             "right": _get("bob", "birth_date")}},
    "grand_manager_count": {"version": 1, "return": {"op": "count", "input": {
        "op": "follow", "from": _entity("alice"), "path": ["manager", "manager"]}}},
    "travel_exists": {"version": 1, "return": {"op": "exists", "input": {
        "op": "filter", "input": {"op": "find", "attribute": "amount"},
        "where": {"cmp": {"cmp": "eq", "left": {"attr": "category"},
                          "right": {"lit": {"vtype": "text", "value": "travel"}}}}}}},
}


@pytest.mark.parametrize("source", sorted(SOURCES))
def test_same_programs_give_the_same_values_over_every_source(source):
    facts = FactSet(SOURCES[source]())
    expect = {
        "total_food": {"kind": "scalar", "vtype": "number", "value": 32.5, "unit": "USD"},
        "food_count": {"kind": "scalar", "vtype": "number", "value": 2, "unit": ""},
        "alice_age": {"kind": "scalar", "vtype": "number", "value": 36, "unit": "year"},
        "alice_older": {"kind": "scalar", "vtype": "bool", "value": True},
        "grand_manager_count": {"kind": "scalar", "vtype": "number", "value": 1, "unit": ""},
        "travel_exists": {"kind": "scalar", "vtype": "bool", "value": True},
    }
    for name, body in PROGRAMS.items():
        outcome = program.run(body, facts, today=TODAY)
        assert outcome.status == "done", name
        assert outcome.value == expect[name], name


@pytest.mark.parametrize("source,complete", [("memory", False), ("rows", True),
                                             ("table", True)])
def test_completeness_is_only_claimed_when_the_source_declared_it(source, complete):
    facts = FactSet(SOURCES[source]())
    assert program.run(PROGRAMS["food_count"], facts).complete is complete
    assert program.run(PROGRAMS["travel_exists"], facts).complete is complete
    assert program.run(PROGRAMS["grand_manager_count"], facts).complete is complete


def test_derivation_steps_name_the_evidence_they_read():
    store = _table_store()
    facts = FactSet(store)
    outcome = program.run(PROGRAMS["total_food"], facts)
    amount_ids = {f.fact_id for f in facts.find("amount")}
    food_amounts = {f.fact_id for f in facts.find("amount") if f.entity in ("e1", "e3")}
    # The filter reads every expense's category to decide, so all three categories are parents.
    all_categories = {f.fact_id for f in facts.find("category")}
    assert set(outcome.parents) == food_amounts | all_categories
    ops = [s["op"] for s in outcome.steps]
    assert ops == ["find", "filter", "aggregate"]
    find_step = outcome.steps[0]
    assert set(find_step["parents"]) == amount_ids
    json.dumps(outcome.to_json())


def test_age_is_exact_at_day_precision_and_coarse_at_year_precision():
    store = EvidenceStore()
    adapters.from_statements(store, [
        {"statement_id": "s1", "subject": "dan", "attribute": "birth_date",
         "value": "1990-12-28", "vtype": "date"},
        {"statement_id": "s2", "subject": "eve", "attribute": "birth_date",
         "value": "1990", "vtype": "date"}])
    facts = FactSet(store)
    dan = program.run({"version": 1, "return": {"op": "age", "birth": _get("dan", "birth_date")}},
                      facts, today=TODAY)
    assert dan.value["value"] == 35  # 27 December is before 28 December
    eve = program.run({"version": 1, "return": {"op": "age", "birth": _get("eve", "birth_date")}},
                      facts, today=TODAY)
    assert eve.value["value"] == 36


def test_missing_fact_is_reported_exactly():
    outcome = program.run({"version": 1, "return": _get("dave", "birth_date")},
                          FactSet(_row_store()))
    assert outcome.status == "missing"
    assert outcome.missing == {"entity": "dave", "attribute": "birth_date"}


def test_conflicting_values_are_reported_not_picked():
    store = _row_store()
    adapters.from_statements(store, [{"statement_id": "x", "subject": "alice",
                                      "attribute": "birth_date", "value": "1991-01-01",
                                      "vtype": "date"}])
    outcome = program.run({"version": 1, "return": _get("alice", "birth_date")},
                          FactSet(store))
    assert outcome.status == "conflict"
    assert len(outcome.facts) == 2 and outcome.value is None


def test_get_on_several_entities_is_ambiguous_with_candidates():
    body = {"version": 1, "return": {"op": "get", "attribute": "birth_date",
                                     "entity": {"op": "subjects", "input": {
                                         "op": "find", "attribute": "birth_date"}}}}
    outcome = program.run(body, FactSet(_row_store()))
    assert outcome.status == "ambiguous"
    assert set(outcome.candidates) == {"alice", "bob", "carol"}


def test_count_over_a_key_with_two_values_is_a_conflict_not_a_count():
    store = _row_store()
    adapters.from_statements(store, [{"statement_id": "x", "subject": "bob",
                                      "attribute": "birth_date", "value": "1999-01-01",
                                      "vtype": "date"}])
    body = {"version": 1, "return": {"op": "count", "input": {"op": "find",
                                                              "attribute": "birth_date"}}}
    assert program.run(body, FactSet(store)).status == "conflict"


def test_mixed_vtypes_and_units_refuse_at_runtime():
    body = {"version": 1, "return": {"op": "compare", "cmp": "eq",
                                     "left": {"op": "lit", "literal": {"vtype": "number",
                                                                       "value": 1, "unit": "kg"}},
                                     "right": {"op": "lit", "literal": {"vtype": "number",
                                                                        "value": 1, "unit": "m"}}}}
    assert program.run(body, FactSet(EvidenceStore())).reason == "unit_mismatch"
    body["return"]["right"] = {"op": "lit", "literal": {"vtype": "date", "value": "2020"}}
    body["return"]["left"] = {"op": "lit", "literal": {"vtype": "text", "value": "x"}}
    with pytest.raises(program.ProgramError) as info:  # static: text against date
        program.run(body, FactSet(EvidenceStore()))
    assert info.value.reason == "type_mismatch"


def _lit_number(value, unit=""):
    return {"op": "lit", "literal": {"vtype": "number", "value": value, "unit": unit}}


def test_units_convert_exactly_within_one_dimension():
    body = {"version": 1, "return": {"op": "arith", "fn": "add", "left": _lit_number(1, "km"),
                                     "right": _lit_number(250, "m")}}
    outcome = program.run(body, FactSet(EvidenceStore()))
    assert outcome.value == {"kind": "scalar", "vtype": "number", "value": 1.25, "unit": "km"}
    conv = {"version": 1, "return": {"op": "convert", "input": _lit_number(3, "mi"),
                                     "unit": "km"}}
    # 3 mi is exactly 4.828032 km, kept as the exact rational 75438/15625 (not a float).
    assert program.run(conv, FactSet(EvidenceStore())).value["value"] == "75438/15625"


def test_convert_across_dimensions_is_refused():
    body = {"version": 1, "return": {"op": "convert", "input": _lit_number(3, "kg"),
                                     "unit": "m"}}
    assert program.run(body, FactSet(EvidenceStore())).reason == "unit_mismatch"


def _dates(start, end, unit):
    return {"version": 1, "return": {"op": "date_diff",
                                     "start": {"op": "lit", "literal": {"vtype": "date",
                                                                        "value": start}},
                                     "end": {"op": "lit", "literal": {"vtype": "date",
                                                                      "value": end}},
                                     "unit": unit}}


def test_date_diff_counts_whole_units_at_the_coarser_precision():
    empty = FactSet(EvidenceStore())
    assert program.run(_dates("2026-01-01", "2026-01-31", "day"), empty).value["value"] == 30
    assert program.run(_dates("2020-01-31", "2020-02-29", "month"),
                       empty).value["value"] == 0
    assert program.run(_dates("2020-01-31", "2020-03-01", "month"),
                       empty).value["value"] == 1
    assert program.run(_dates("2020", "2026", "year"), empty).value["value"] == 6
    assert program.run(_dates("2020-05", "2026-04", "year"), empty).value["value"] == 5
    assert program.run(_dates("2020-05", "2026-04", "month"), empty).value["value"] == 71


def test_date_diff_refuses_a_unit_finer_than_the_dates_allow():
    empty = FactSet(EvidenceStore())
    outcome = program.run(_dates("2020", "2021-03-01", "day"), empty)
    assert outcome.status == "refused" and outcome.reason == "precision_too_coarse"
    outcome = program.run(_dates("2020", "2021-03", "month"), empty)
    assert outcome.status == "refused" and outcome.reason == "precision_too_coarse"


def test_compare_refuses_dates_of_different_precision():
    body = {"version": 1, "return": {"op": "compare", "cmp": "lt",
                                     "left": {"op": "lit", "literal": {"vtype": "date",
                                                                       "value": "2020"}},
                                     "right": {"op": "lit", "literal": {"vtype": "date",
                                                                        "value": "2020-06-01"}}}}
    assert program.run(body, FactSet(EvidenceStore())).reason == "precision_mismatch"


def test_sum_over_nothing_is_zero_and_avg_over_nothing_is_refused():
    empty = FactSet(EvidenceStore())
    total = {"version": 1, "return": {"op": "aggregate", "fn": "sum",
                                      "input": {"op": "find", "attribute": "amount"}}}
    outcome = program.run(total, empty)
    assert outcome.value["value"] == 0 and outcome.complete is False
    avg = {"version": 1, "return": {"op": "aggregate", "fn": "avg",
                                    "input": {"op": "find", "attribute": "amount"}}}
    assert program.run(avg, empty).reason == "empty_input"


def test_as_of_selects_the_value_valid_on_that_day():
    store = EvidenceStore()
    adapters.from_statements(store, [
        {"statement_id": "h1", "subject": "alice", "attribute": "home", "value": "Oslo",
         "vtype": "text", "valid_from": "2010", "valid_to": "2015"},
        {"statement_id": "h2", "subject": "alice", "attribute": "home", "value": "Rome",
         "vtype": "text", "valid_from": "2016"}])
    facts = FactSet(store)
    body = {"version": 1, "return": {"op": "get", "entity": _entity("alice"),
                                     "attribute": "home",
                                     "as_of": {"op": "lit", "literal": {"vtype": "date",
                                                                        "value": "2012-03-01"}}}}
    assert program.run(body, facts).value["value"] == "Oslo"
    assert program.run({"version": 1, "return": _get("alice", "home")},
                       facts).status == "conflict"


def test_follow_fails_on_a_missing_link_or_skips_it_and_says_so():
    facts = FactSet(_row_store())
    chain = {"op": "follow", "from": _entity("carol"), "path": ["manager"]}
    outcome = program.run({"version": 1, "return": chain}, facts)
    assert outcome.status == "missing"
    assert outcome.missing == {"entity": "carol", "attribute": "manager"}
    skip = dict(chain, on_missing="skip")
    outcome = program.run({"version": 1, "return": {"op": "count", "input": skip}}, facts)
    assert outcome.status == "done" and outcome.value["value"] == 0
    assert outcome.complete is False


def test_filter_with_a_missing_operand_is_missing_not_false():
    where = {"cmp": {"cmp": "eq", "left": {"attr": "manager"},
                     "right": {"lit": {"vtype": "entity", "value": "bob"}}}}
    everyone = {"op": "subjects", "input": {"op": "find", "attribute": "birth_date"}}
    body = {"version": 1, "return": {"op": "count", "input": {
        "op": "filter", "input": everyone, "where": where}}}
    outcome = program.run(body, FactSet(_row_store()))
    assert outcome.status == "missing"  # carol has no manager fact: not "false"
    assert outcome.missing == {"entity": "carol", "attribute": "manager"}
    alice = {"op": "subjects", "input": {"op": "find", "attribute": "birth_date",
                                         "entity": "alice"}}
    body["return"]["input"]["input"] = alice
    outcome = program.run(body, FactSet(_row_store()))
    assert outcome.status == "done" and outcome.value["value"] == 1
    body["return"]["input"]["input"] = {"op": "subjects", "input": {
        "op": "find", "attribute": "birth_date", "entity": "zed"}}
    outcome = program.run(body, FactSet(_row_store()))
    assert outcome.status == "done" and outcome.value["value"] == 0


def test_nested_predicates_and_logic_compose():
    body = {"version": 1, "return": {"op": "logic", "fn": "and", "args": [
        {"op": "exists", "input": {"op": "filter", "input": _food(),
                                   "where": {"not": {"cmp": {"cmp": "lt", "left": {"value": True},
                                                             "right": {"lit": {
                                                                 "vtype": "number", "value": 15,
                                                                 "unit": "USD"}}}}}}},
        {"op": "compare", "cmp": "eq", "left": _get("e1", "category"),
         "right": {"op": "lit", "literal": {"vtype": "text", "value": "food"}}}]}}
    outcome = program.run(body, FactSet(_table_store()))
    assert outcome.status == "done" and outcome.value["value"] is True


def test_let_bindings_are_evaluated_once_and_referenced_by_name():
    body = {"version": 1,
            "let": [{"name": "total", "expr": {"op": "aggregate", "fn": "sum", "input": _food()}}],
            "return": {"op": "compare", "cmp": "gt", "left": {"op": "ref", "name": "total"},
                       "right": _lit_number(30, "USD")}}
    outcome = program.run(body, FactSet(_table_store()))
    assert outcome.status == "done" and outcome.value["value"] is True
    assert [s["op"] for s in outcome.steps].count("aggregate") == 1


def test_several_programs_for_one_compound_question_run_independently():
    outcomes = program.run_many([PROGRAMS["total_food"], PROGRAMS["alice_age"]],
                                FactSet(_table_store()), today=TODAY)
    assert [o.status for o in outcomes] == ["done", "done"]
    assert outcomes[0].value["value"] == 32.5 and outcomes[1].value["value"] == 36


def test_run_without_today_refuses_an_age_that_needs_it():
    outcome = program.run(PROGRAMS["alice_age"], FactSet(_table_store()))
    assert outcome.status == "refused" and outcome.reason == "no_today"


def test_program_json_round_trips_unchanged():
    for body in PROGRAMS.values():
        assert json.loads(json.dumps(body)) == body
        program.check(copy.deepcopy(body))


@pytest.mark.parametrize("bad,reason", [
    ({"version": 2, "return": _entity("a")}, "unsupported_version"),
    ({"version": 1}, "missing_field"),
    ({"version": 1, "return": {"op": "delete_everything"}}, "unknown_op"),
    ({"version": 1, "return": {"op": "find", "attribute": "amount", "limit": 3}},
     "unknown_field"),
    ({"version": 1, "return": {"op": "find", "attribute": "Birth Date"}}, "invalid_attribute"),
    ({"version": 1, "return": {"op": "aggregate", "fn": "sum", "input": _entity("a")}},
     "type_mismatch"),
    ({"version": 1, "return": {"op": "count", "input": _lit_number(1)}}, "type_mismatch"),
    ({"version": 1, "return": {"op": "ref", "name": "nope"}}, "unknown_name"),
    ({"version": 1,
      "let": [{"name": "a", "expr": _entity("x")}, {"name": "a", "expr": _entity("y")}],
      "return": {"op": "ref", "name": "a"}}, "duplicate_name"),
    ({"version": 1, "return": {"op": "lit", "literal": {"vtype": "number", "value": float("nan")}}},
     "not_json"),
    ({"version": 1, "return": {"op": "lit", "literal": {"vtype": "date", "value": "2021-02-30"}}},
     "invalid_literal"),
    ({"version": 1, "return": {"op": "follow", "from": _entity("a"), "path": []}},
     "invalid_path"),
    ({"version": 1, "return": {"op": "filter", "input": {"op": "subjects",
                                                        "input": {"op": "find",
                                                                  "attribute": "a"}},
                               "where": {"cmp": {"cmp": "eq", "left": {"value": True},
                                                 "right": {"value": True}}}}}, "invalid_operand"),
    ({"version": 1, "return": {"op": "logic", "fn": "not", "args": [
        {"op": "lit", "literal": {"vtype": "bool", "value": True}},
        {"op": "lit", "literal": {"vtype": "bool", "value": False}}]}}, "invalid_args"),
    ({"version": 1, "return": {"op": "compare", "cmp": "eq",
                               "left": {"op": "lit", "literal": {"vtype": "text", "value": "a"}},
                               "right": _lit_number(1)}}, "type_mismatch"),
])
def test_invalid_programs_are_refused_before_any_evaluation(bad, reason):
    with pytest.raises(program.ProgramError) as info:
        program.check(bad)
    assert info.value.reason == reason


def test_depth_and_size_budgets_are_enforced():
    deep = {"op": "lit", "literal": {"vtype": "bool", "value": True}}
    for _ in range(program.MAX_DEPTH + 2):
        deep = {"op": "logic", "fn": "not", "args": [deep]}
    with pytest.raises(program.ProgramError) as info:
        program.check({"version": 1, "return": deep})
    assert info.value.reason == "too_deep"
    block = {"op": "logic", "fn": "and", "args": [
        {"op": "lit", "literal": {"vtype": "bool", "value": True}} for _ in range(16)]}
    lets = [{"name": f"b{i}", "expr": copy.deepcopy(block)} for i in range(15)]
    fits = {"version": 1, "let": lets, "return": {"op": "ref", "name": "b0"}}
    assert program.check(fits) == "bool"  # 15 * 17 + 1 nodes is within budget
    over = {"version": 1, "let": lets, "return": {"op": "logic", "fn": "and", "args": [
        {"op": "ref", "name": "b0"}, {"op": "ref", "name": "b1"}]}}
    with pytest.raises(program.ProgramError) as info:
        program.check(over)
    assert info.value.reason == "too_large"


def test_checker_returns_the_static_type_of_the_return():
    assert program.check(PROGRAMS["total_food"]) == "number"
    assert program.check(PROGRAMS["travel_exists"]) == "bool"
    assert program.check(PROGRAMS["grand_manager_count"]) == "number"


def test_operation_runs_programs_from_the_store_and_reports_typed_statuses():
    store = _table_store()
    (operation,) = program.program_operations(store, today=TODAY)
    Catalogue([operation])
    done = operation.invoke({"programs": [PROGRAMS["total_food"]]})
    assert done.status == "done" and done.value[0]["value"]["value"] == 32.5
    assert done.evidence[0][0] == "number"
    missing = operation.invoke({"programs": [{"version": 1,
                                              "return": _get("dave", "birth_date")}]})
    assert missing.status == "missing" and missing.value[0]["missing"]["entity"] == "dave"
    refused = operation.invoke({"programs": [{"version": 1, "return": {"op": "nope"}}]})
    assert refused.status == "failed"
    bad_args = operation.invoke({"programs": [], "extra": 1})
    assert bad_args.status == "failed"


def test_operation_rejects_an_invalid_today_at_construction():
    with pytest.raises(GraphError):
        program.program_operations(EvidenceStore(), today="2026-12")


def test_a_conversion_shows_plain_figures_and_never_rounds_to_nothing():
    from organ.internal import math_organ
    small = math_organ.solve("1 mm in km", None).text
    assert small.startswith("1 mm is 0.000001 km") and "/ 1,000,000" in small
    cups = math_organ.solve("how many cups are in 750 ml", None).text
    assert "750 ml is 3.1701 cups" in cups and "473176473" not in cups and "[" not in cups
    assert "0.03527" in math_organ.solve("1 g in ounces", None).text
