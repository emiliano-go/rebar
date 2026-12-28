"""Tests for organ.internal.reasoner: typed derivations, refusals, conflicts, budget, operation."""

import datetime

import pytest

from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.errors import StoreError
from organ.graph.executor import Catalogue, Executor
from organ.graph.store import EvidenceStore
from organ.internal.reasoner import (COUNT_ANY, OPERATION, Candidate, ReasonerError, Want,
                                     exhaustive_chooser, reason, reasoner_operations,
                                     want_from_dict)

TODAY = datetime.date(2026, 12, 27)


def fact(store, entity, attribute, value, vtype, unit="", status="raw"):
    return store.add("record", {"entity": entity, "attribute": attribute, "value": value,
                                "vtype": vtype, "unit": unit}, "test.fixture", None,
                     status=status)


def text(store, value):
    return store.add("text", value, "test.fixture")


def derived_items(store):
    return [i for i in store.items() if i["kind"] == "derived"]


def assert_all_derived_have_parents(store):
    ids = {i["id"] for i in store.items()}
    for item in derived_items(store):
        assert item["parents"], item["id"]
        assert set(item["parents"]) <= ids


def test_arithmetic_over_same_entity_facts_records_parents():
    store = EvidenceStore()
    price = fact(store, "Ana", "price", 10, "number", "USD")
    discount = fact(store, "Ana", "discount", 3, "number", "USD")
    goal = Want("g", "Ana", "net", None, "arithmetic",
                {"expression": "price - discount",
                 "operands": {"price": "price", "discount": "discount"}})
    report = reason(store, [goal])
    assert report.goals == {"g": "satisfied"}
    (item,) = derived_items(store)
    assert item["value"]["value"] == 7 and item["value"]["unit"] == "USD"
    assert set(item["parents"]) == {price, discount}
    assert report.chain[0]["rule"] == "arithmetic"


def test_date_difference_in_days_and_age_from_injected_today():
    store = EvidenceStore()
    fact(store, "Ana", "start_date", "2026-01-01", "date")
    fact(store, "Ana", "end_date", "2026-03-01", "date")
    fact(store, "Ana", "birth_date", "1990-06-15", "date")
    goals = [
        Want("d", "Ana", "days", None, "date_diff", {"start": "start_date", "end": "end_date"}),
        Want("a", "Ana", "age", None, "age", {}),
    ]
    report = reason(store, goals, today=TODAY)
    values = {i["value"]["attribute"]: i["value"]["value"] for i in derived_items(store)}
    assert values == {"elapsed from start_date to end_date": 59,
                      "age from birth_date on 2026-12-27": 36}
    assert report.goals == {"d": "satisfied", "a": "satisfied"}
    assert_all_derived_have_parents(store)


def test_age_respects_birthday_boundary():
    for today, expected in [(datetime.date(2026, 6, 14), 35), (datetime.date(2026, 6, 15), 36)]:
        store = EvidenceStore()
        fact(store, "Ana", "birth_date", "1990-06-15", "date")
        reason(store, [Want("a", "Ana", "age", None, "age", {})], today=today)
        (item,) = derived_items(store)
        assert item["value"]["value"] == expected


def test_missing_birth_is_reported_not_guessed():
    store = EvidenceStore()
    report = reason(store, [Want("a", "Ana", "age", None, "age", {})], today=TODAY)
    assert report.goals == {"a": "missing"}
    (entry,) = report.missing
    assert entry["needs"][0]["attribute"] == "birth_date"
    assert entry["needs"][0]["vtype"] == "date"
    assert derived_items(store) == []


def test_birth_year_alone_is_missing_not_guessed():
    store = EvidenceStore()
    fact(store, "Ana", "birth_date", 1990, "number", "year")
    report = reason(store, [Want("a", "Ana", "age", None, "age", {})], today=TODAY)
    assert report.goals == {"a": "missing"}
    assert "range" in report.missing[0]["needs"][0]["why"]
    assert derived_items(store) == []


def test_missing_today_is_reported_not_guessed():
    store = EvidenceStore()
    fact(store, "Ana", "birth_date", "1990-06-15", "date")
    report = reason(store, [Want("a", "Ana", "age", None, "age", {})])
    assert report.goals == {"a": "missing"}
    assert report.missing[0]["needs"][0]["entity"] == "reasoner.clock"
    assert derived_items(store) == []


def test_birth_after_today_is_refused():
    store = EvidenceStore()
    fact(store, "Ana", "birth_date", "2030-01-01", "date")
    report = reason(store, [Want("a", "Ana", "age", None, "age", {})], today=TODAY)
    assert report.goals == {"a": "refused"}
    assert report.refused[0]["reason"] == "birth_after_today"


def test_comparison_gives_boolean_fact():
    store = EvidenceStore()
    fact(store, "Ana", "height", 180, "number", "cm")
    fact(store, "Ben", "height", 170, "number", "cm")
    goal = Want("g", "Ana", "taller", None, "compare",
                {"a": {"entity": "Ana", "attribute": "height"},
                 "b": {"entity": "Ben", "attribute": "height"}, "op": "gt"})
    reason(store, [goal])
    (item,) = derived_items(store)
    assert item["value"]["value"] is True and item["value"]["vtype"] == "bool"


def test_comparison_refuses_unit_mismatch():
    store = EvidenceStore()
    fact(store, "Ana", "height", 180, "number", "cm")
    fact(store, "Ben", "height", 2, "number", "m")
    goal = Want("g", "Ana", "taller", None, "compare",
                {"a": {"entity": "Ana", "attribute": "height"},
                 "b": {"entity": "Ben", "attribute": "height"}, "op": "gt"})
    report = reason(store, [goal])
    assert report.goals == {"g": "refused"}
    assert report.refused[0]["reason"] == "unit_mismatch"
    assert derived_items(store) == []


def test_unit_conversion_is_exact_and_not_a_conflict():
    store = EvidenceStore()
    fact(store, "Ana", "height", 2, "number", "km")
    report = reason(store, [Want("g", "Ana", "height", "m")])
    assert report.goals == {"g": "satisfied"}
    assert report.conflicts == []
    (item,) = derived_items(store)
    assert item["value"]["value"] == 2000 and item["value"]["unit"] == "m"


def test_count_states_what_it_counted_and_claims_no_completeness_by_default():
    store = EvidenceStore()
    ana = fact(store, "Ana", "member_of", "team_x", "text")
    ben = fact(store, "Ben", "member_of", "team_x", "text")
    fact(store, "Cy", "member_of", "team_y", "text")
    goal = Want("g", COUNT_ANY, "member_of", None, "count", {"value": "team_x"})
    report = reason(store, [goal])
    assert report.goals == {"g": "satisfied"}
    (item,) = derived_items(store)
    assert item["value"]["value"] == 2
    assert item["value"]["complete"] is False and item["value"]["basis"] is None
    assert "not a completeness claim" in item["value"]["claim"]
    assert item["value"]["counted"]["fact_ids"] == [ana, ben]
    assert item["value"]["counted"]["scope"] == "all entities"
    assert item["value"]["attribute"].startswith("count of member_of [")
    assert set(item["parents"]) == {ana, ben}


def test_count_for_one_entity_counts_only_that_entity():
    store = EvidenceStore()
    pet = fact(store, "Chloe", "owns a dog", True, "bool")
    fact(store, "Ben", "owns a dog", True, "bool")
    report = reason(store, [Want("g", "Chloe", "owns a dog", None, "count")])
    assert report.goals == {"g": "satisfied"}
    (item,) = derived_items(store)
    assert item["value"]["value"] == 1
    assert item["value"]["counted"]["scope"] == "entity Chloe"
    assert item["value"]["counted"]["fact_ids"] == [pet]


def test_count_with_no_stored_fact_is_not_a_silent_zero():
    store = EvidenceStore()
    report = reason(store, [Want("g", "Chloe", "owns a dog", None, "count")])
    assert report.goals == {"g": "missing"}
    assert "zero count" in report.missing[0]["needs"][0]["why"]
    assert derived_items(store) == []
    basis = text(store, "Chloe's pet register is complete and empty")
    report = reason(store, [Want("h", "Chloe", "owns a dog", None, "count",
                                 {"complete": True, "basis": basis})])
    assert report.goals == {"h": "satisfied"}
    (item,) = derived_items(store)
    assert item["value"]["value"] == 0 and item["value"]["counted"]["fact_ids"] == []
    assert item["parents"] == (basis,)


def test_count_claims_completeness_only_with_a_stated_basis():
    store = EvidenceStore()
    fact(store, "Chloe", "owns a dog", True, "bool")
    missing_basis = Want("g", "Chloe", "owns a dog", None, "count",
                         {"complete": True, "basis": text(store, "a note")})
    report = reason(store, [missing_basis])
    assert report.goals == {"g": "satisfied"}
    (first,) = derived_items(store)
    assert first["value"]["complete"] is True
    basis = text(store, "the pet register for Chloe is complete")
    report = reason(store, [Want("h", "Chloe", "owns a dog", None, "count",
                                 {"complete": True, "basis": basis})])
    assert report.goals == {"h": "satisfied"}
    item = [i for i in derived_items(store) if i["value"]["goal_id"] == "h"][0]
    assert item["value"]["complete"] is True and item["value"]["basis"] == basis
    assert "complete" in item["value"]["claim"] and basis in item["parents"]
    # the earlier answer, given a different basis, is not reused for this goal
    assert item["value"]["attribute"] != first["value"]["attribute"]


def test_count_asked_complete_with_unknown_basis_is_missing():
    store = EvidenceStore()
    fact(store, "Chloe", "owns a dog", True, "bool")
    report = reason(store, [Want("g", "Chloe", "owns a dog", None, "count",
                                 {"complete": True, "basis": "ev_404"})])
    assert report.goals == {"g": "missing"}
    assert derived_items(store) == []


def test_join_follows_a_link_between_two_entities():
    store = EvidenceStore()
    employer = fact(store, "Ana", "employer", "Acme", "text")
    city = fact(store, "Acme", "city", "Paris", "text")
    goal = Want("g", "Ana", "city", None, "join", {"link": "employer"})
    reason(store, [goal])
    (item,) = derived_items(store)
    assert item["value"]["value"] == "Paris"
    assert set(item["parents"]) == {employer, city}


def test_transitive_containment_reaches_the_top_when_complete():
    store = EvidenceStore()
    e1 = fact(store, "desk", "located_in", "room", "text")
    e2 = fact(store, "room", "located_in", "building", "text")
    basis = text(store, "containment is complete")
    goal = Want("g", "desk", "top_location", None, "transitive",
                {"relation": "located_in", "complete": True, "basis": basis})
    reason(store, [goal])
    (item,) = derived_items(store)
    assert item["value"]["value"] == "building"
    assert set(item["parents"]) == {basis, e1, e2}


def test_transitive_cycle_is_refused():
    store = EvidenceStore()
    fact(store, "a", "located_in", "b", "text")
    fact(store, "b", "located_in", "a", "text")
    basis = text(store, "complete")
    goal = Want("g", "a", "top_location", None, "transitive",
                {"relation": "located_in", "complete": True, "basis": basis})
    report = reason(store, [goal])
    assert report.refused[0]["reason"] == "cycle"
    assert derived_items(store) == []


def test_compound_question_is_split_before_its_parts_run():
    store = EvidenceStore()
    question = text(store, "How old is Ana and which city does she live in?")
    fact(store, "Ana", "birth_date", "1990-06-15", "date")
    fact(store, "Ana", "city", "Lyon", "text")
    compound = Want("q", rule="composite", evidence_id=question, parts=(
        Want("age", "Ana", "age", None, "age", {}),
        Want("city", "Ana", "city", None, "direct", {}),
    ))
    report = reason(store, [compound], today=TODAY)
    assert report.chain[0]["rule"] == "split"
    assert report.chain[0]["parents"] == [question]
    assert report.goals == {"age": "satisfied", "city": "satisfied", "q": "satisfied"}
    assert_all_derived_have_parents(store)


def test_conflicting_facts_are_reported_not_resolved():
    store = EvidenceStore()
    first = fact(store, "Ana", "height", 180, "number", "cm")
    second = fact(store, "Ana", "height", 170, "number", "cm")
    before = len(store.items())
    report = reason(store, [Want("g", "Ana", "height")])
    assert report.goals == {"g": "conflicted"}
    assert report.conflicts[0]["evidence_ids"] == [first, second]
    assert report.conflicts[0]["goal_ids"] == ["g"]
    assert len(store.items()) == before


def test_contested_fact_blocks_its_key():
    store = EvidenceStore()
    contested = fact(store, "Ana", "height", 180, "number", "cm", status="contested")
    report = reason(store, [Want("g", "Ana", "height")])
    assert report.goals == {"g": "conflicted"}
    assert report.conflicts[0]["evidence_ids"] == [contested]


def test_malformed_fact_raises_typed_error():
    store = EvidenceStore()
    store.add("record", {"entity": "Ana", "attribute": "age", "value": "x", "vtype": "number",
                         "unit": ""}, "test.fixture")
    with pytest.raises(ReasonerError) as info:
        reason(store, [Want("g", "Ana", "age")])
    assert info.value.reason == "malformed_fact"


def test_derived_store_rejects_parentless_derived_item():
    store = EvidenceStore()
    with pytest.raises(StoreError):
        store.add("derived", {"x": 1}, "test", parents=())


def test_unknown_rule_and_unknown_key_are_rejected():
    with pytest.raises(ReasonerError) as info:
        Want("g", "Ana", "x", rule="magic")
    assert info.value.reason == "unknown_rule"
    with pytest.raises(ReasonerError) as info:
        want_from_dict({"goal_id": "g", "entity": "Ana", "attribute": "x", "surprise": 1})
    assert info.value.reason == "unknown_key"


def test_budget_stops_the_search():
    store = EvidenceStore()
    fact(store, "Ana", "height", 2, "number", "km")
    fact(store, "Ben", "height", 3, "number", "km")
    goals = [Want("g1", "Ana", "height", "m"), Want("g2", "Ben", "height", "m")]
    report = reason(store, goals, max_steps=1)
    assert report.stopped == "budget_exhausted"
    assert report.steps == 1
    assert report.pending == ["g2"]
    zero = reason(EvidenceStore(), goals, max_steps=0)
    assert zero.steps == 0


def test_chooser_cannot_repeat_a_step():
    store = EvidenceStore()
    fact(store, "Ana", "height", 2, "number", "km")
    fact(store, "Ben", "height", 3, "number", "km")
    goals = [Want("g1", "Ana", "height", "m"), Want("g2", "Ben", "height", "m")]
    first = []

    def repeating(view, candidates):
        if first:
            return first[0]
        first.append(candidates[0])
        return candidates[0]

    with pytest.raises(ReasonerError) as info:
        reason(store, goals, chooser=repeating)
    assert info.value.reason == "chooser_invalid"


def test_chooser_returning_none_stops():
    store = EvidenceStore()
    fact(store, "Ana", "height", 2, "number", "km")
    report = reason(store, [Want("g", "Ana", "height", "m")], chooser=lambda v, c: None)
    assert report.stopped == "chooser_stopped"
    assert report.pending == ["g"]


def test_exhaustive_chooser_visits_every_candidate_and_is_bounded():
    store = EvidenceStore()
    fact(store, "Ana", "height", 2, "number", "km")
    seen = []

    def recording(view, candidates):
        choice = exhaustive_chooser(view, candidates)
        seen.append(choice)
        return choice

    report = reason(store, [Want("g", "Ana", "height", "m")], chooser=recording, max_steps=10)
    assert report.goals == {"g": "satisfied"}
    assert all(isinstance(c, Candidate) for c in seen)
    assert len(set(seen)) == len(seen)


def test_operation_runs_through_executor_and_reports_missing_input():
    store = EvidenceStore()
    fact(store, "Ana", "birth_date", "1990-06-15", "date")
    catalogue = Catalogue(reasoner_operations(store, max_steps=8))
    executor = Executor(catalogue, store)
    age = {"goal_id": "g_age", "entity": "Ana", "attribute": "age", "rule": "age"}
    node = TaskNode("n1", OPERATION, {"goals": [age], "today": "2026-12-27"}, access="read")
    (obs,) = executor.execute(PlanDelta("t1", 0, (node,)))
    assert obs.status == "done"
    assert obs.value["goals"] == {"g_age": "satisfied"}

    empty = Executor(Catalogue(reasoner_operations(EvidenceStore())), EvidenceStore())
    node = TaskNode("n2", OPERATION, {"goals": [age]}, access="read")
    (obs,) = empty.execute(PlanDelta("t2", 0, (node,)))
    assert obs.status == "missing"
    assert obs.reason == "missing_input"
