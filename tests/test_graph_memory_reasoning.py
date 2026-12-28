"""Derivation over saved statements, through MemoryTurn with fake injected heads."""

import datetime

from organ.graph.memory_turn import MemoryTurn, Reasoning
from organ.graph.segments import render
from organ.internal.fact_recall import Reading, StatementStore
from organ.internal.reasoner import Want

TODAY = datetime.date(2026, 12, 27)


def reader(table):
    def read(question, contexts):
        return [Reading(table[(question, c)], 9.0) if (question, c) in table else None
                for c in contexts]
    return read


def store():
    r = reader({})
    return StatementStore(primary=r, secondary=r)


def fake_facts(statements):
    """Test-only extractor: reads 'birthday is YYYY-MM-DD' and 'lives in X' sentences."""
    out = []
    for s in statements:
        if "birthday is " in s.text:
            date = s.text.split("birthday is ")[1].strip()
            out.append((s.id, {"entity": "user", "attribute": "birth_date", "value": date,
                               "vtype": "date", "unit": ""}))
        if " lives in " in s.text:
            city = s.text.split(" lives in ")[1].strip()
            out.append((s.id, {"entity": "user", "attribute": "city", "value": city,
                               "vtype": "text", "unit": ""}))
    return out


def fake_plan(question):
    if "old" in question:
        return [Want("age", "user", "age", None, "age", {})]
    if question.startswith("Where"):
        return [Want("city", "user", "city", None, "direct", {})]
    return None


def reasoning(plan=fake_plan, facts=fake_facts):
    return Reasoning(plan=plan, facts=facts, today=lambda: TODAY)


def test_without_reasoning_heads_the_path_is_unchanged():
    t = MemoryTurn(store())
    t.handle("my birthday is 1990-06-15")
    assert t.handle("How old am I?") is None


def test_derived_answer_is_rendered_through_the_checker_with_a_trace():
    t = MemoryTurn(store(), reasoning())
    t.handle("my birthday is 1990-06-15")
    reply = t.handle("How old am I?")
    assert reply["status"] == "done"
    assert reply["text"].startswith("36.") and "my birthday is 1990-06-15" in reply["text"]
    assert reply["sources"] == ["memory:stmt_1"]
    assert any("age" in line for line in reply["reasoning_content"])


def test_missing_birth_date_is_asked_for_not_guessed():
    t = MemoryTurn(store(), reasoning())
    t.handle("my name is Ana")
    reply = t.handle("How old am I?")
    assert reply["status"] == "missing"
    assert "birth_date" in reply["text"]
    assert "36" not in reply["text"]


def test_derivation_question_without_a_plan_falls_through():
    t = MemoryTurn(store(), reasoning())
    t.handle("my name is Ana")
    assert t.handle("When is my meeting?") is None


def test_conflicting_statements_are_surfaced_not_resolved():
    def two_birthdays(statements):
        return [(s.id, {"entity": "user", "attribute": "birth_date", "value": s.text.split(
            "birthday is ")[1], "vtype": "date", "unit": ""})
            for s in statements if "birthday is " in s.text]

    t = MemoryTurn(store(), reasoning(facts=two_birthdays))
    t.handle("my birthday is 1990-06-15")
    t.handle("my birthday is 1991-06-15")
    reply = t.handle("How old am I?")
    assert reply["status"] == "ambiguous"
    assert "conflicting" in reply["text"]


def test_unknown_statement_id_from_extractor_is_a_typed_failure():
    def bogus(statements):
        return [("stmt_999", {"entity": "user", "attribute": "birth_date",
                              "value": "1990-06-15", "vtype": "date", "unit": ""})]

    t = MemoryTurn(store(), reasoning(facts=bogus))
    t.handle("my name is Ana")
    reply = t.handle("How old am I?")
    assert reply["status"] == "failed"
    assert "unknown_statement" in reply["reasoning_content"][0]


def test_bool_result_is_refused_by_the_checker_not_printed():
    def compare_plan(question):
        if "older" in question:
            return [Want("g", "user", "older", None, "compare", {
                "a": {"entity": "user", "attribute": "birth_date"},
                "b": {"entity": "user", "attribute": "birth_date"}, "op": "eq"})]
        return None

    t = MemoryTurn(store(), reasoning(plan=compare_plan, facts=fake_facts))
    t.handle("my birthday is 1990-06-15")
    reply = t.handle("Do I count as older?")
    # a bool has no checked rendering yet: refused, never printed as text
    assert reply["status"] == "failed"
    assert reply["text"] == "I could not work that out."


def test_render_checker_rejects_unproven_field():
    from organ.graph.errors import GraphError
    from organ.graph.segments import Field
    from organ.graph.store import EvidenceStore
    store = EvidenceStore()
    evidence = store.add("record", {"value": 3}, "test")
    try:
        render([Field(evidence, ("value", "missing"))], store)
    except GraphError as exc:
        assert exc.reason == "missing_path"
    else:
        raise AssertionError("expected a refusal")


def test_a_plain_lookup_or_a_stranger_is_left_to_the_normal_path():
    plan = lambda q: ([Want("x", "france", "capital", None, "direct", {})] if "capital" in q
                      else [Want("a", "bo", "birth_date", None, "age", {})])
    t = MemoryTurn(store(), reasoning(plan=plan))
    t.handle("my name is Ana")
    assert t.handle("What is the capital of France?") is None
    assert t.handle("How old is Bo?") is None
