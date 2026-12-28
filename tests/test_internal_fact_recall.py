"""Tests for organ.internal.fact_recall: gate, raw statement store, grounded ask, correction."""

from __future__ import annotations

import pytest

from organ.internal.facts import FactError
from organ.internal.fact_recall import Reading, StatementStore, is_question


def table_reader(answers: dict[tuple[str, str], str | None], margin: float = 7.0):
    """Fake reader: answers[(question, context)] is a span of the context, or None."""
    def read(question: str, contexts: list[str]) -> list[Reading | None]:
        out: list[Reading | None] = []
        for context in contexts:
            span = answers.get((question, context))
            out.append(None if span is None else Reading(span, margin))
        return out
    return read


def store_with(primary, secondary, **kwargs) -> StatementStore:
    return StatementStore(primary=primary, secondary=secondary, **kwargs)


DOG = "My dog is called Rex."
CAR = "I drive a battered Civic."


# ---- gate ----

@pytest.mark.parametrize("text", [
    "what is my dogs name?",
    "is the flat big?",
    "could you tell me my dog's name",
    "Does Hugo play rugby",
])
def test_questions_are_recognised(text: str) -> None:
    assert is_question(text)


@pytest.mark.parametrize("text", [
    "My dog is called Rex.",
    "The gym shuts at 9pm.",
    "Ravi's girlfriend is named Leela.",
])
def test_statements_are_not_questions(text: str) -> None:
    assert not is_question(text)


def test_question_is_not_stored() -> None:
    store = store_with(table_reader({}), table_reader({}))
    with pytest.raises(FactError) as info:
        store.save("what is my dogs name?")
    assert info.value.reason == "question"
    assert store.list_all() == []


def test_secret_is_not_stored() -> None:
    store = store_with(table_reader({}), table_reader({}))
    with pytest.raises(FactError) as info:
        store.save("Our wifi password is hunter2.")
    assert info.value.reason == "secret"


def test_empty_statement_is_refused() -> None:
    store = store_with(table_reader({}), table_reader({}))
    with pytest.raises(FactError) as info:
        store.save("   ")
    assert info.value.reason == "empty_value"


# ---- ask ----

def test_found_when_both_readers_agree() -> None:
    qa = {("what is my dog called?", DOG): "Rex"}
    store = store_with(table_reader(qa), table_reader(qa))
    store.save(DOG)
    answer = store.ask("what is my dog called?")
    assert answer.status == "found"
    assert answer.value == "Rex"
    assert answer.statement_id == "stmt_1"


def test_missing_when_secondary_disagrees() -> None:
    qa = {("what is my dog called?", DOG): "Rex"}
    other = {("what is my dog called?", DOG): "dog"}
    store = store_with(table_reader(qa), table_reader(other))
    store.save(DOG)
    assert store.ask("what is my dog called?").status == "missing"


def test_missing_when_margin_below_minimum() -> None:
    qa = {("what is my dog called?", DOG): "Rex"}
    weak = table_reader(qa, margin=1.0)
    store = store_with(weak, table_reader(qa))
    store.save(DOG)
    assert store.ask("what is my dog called?").status == "missing"


def test_missing_when_no_statement_answers() -> None:
    store = store_with(table_reader({}), table_reader({}))
    store.save(DOG)
    assert store.ask("what is my cat called?").status == "missing"
    assert store_with(table_reader({}), table_reader({})).ask("anything?").status == "missing"


def test_related_fact_is_not_answered_for_another_question() -> None:
    # The readers answer only the question they were given; a different question gets nothing.
    qa = {("what is my dog called?", DOG): "Rex"}
    store = store_with(table_reader(qa), table_reader(qa))
    store.save(DOG)
    assert store.ask("what is my cat called?").status == "missing"


def test_ambiguous_when_two_values_are_close() -> None:
    first, second = "My sister is Mara.", "My cousin is Ines."
    qa = {("who is my relative?", first): "Mara", ("who is my relative?", second): "Ines"}
    store = store_with(table_reader(qa), table_reader(qa), did_you_mean_gap=1.0)
    store.save(first)
    store.save(second)
    answer = store.ask("who is my relative?")
    assert answer.status == "ambiguous"
    assert set(answer.candidates) == {"Mara", "Ines"}


def test_same_value_from_two_statements_is_not_ambiguous() -> None:
    first, second = "My sister is Mara.", "Mara is my sister."
    qa = {("who is my sister?", first): "Mara", ("who is my sister?", second): "Mara"}
    store = store_with(table_reader(qa), table_reader(qa))
    store.save(first)
    store.save(second)
    answer = store.ask("who is my sister?")
    assert answer.status == "found"
    assert answer.value == "Mara"


def test_reader_text_outside_its_context_is_refused() -> None:
    bad = {("what is my dog called?", DOG): "Max"}
    store = store_with(table_reader(bad), table_reader(bad))
    store.save(DOG)
    with pytest.raises(FactError) as info:
        store.ask("what is my dog called?")
    assert info.value.reason == "bad_reading"


def test_reader_with_wrong_result_count_is_refused() -> None:
    def short(question: str, contexts: list[str]) -> list[Reading | None]:
        return []

    store = store_with(short, table_reader({}))
    store.save(DOG)
    with pytest.raises(FactError) as info:
        store.ask("what is my dog called?")
    assert info.value.reason == "bad_reading"


def test_superseded_statement_is_not_answered() -> None:
    qa = {("what is my dog called?", DOG): "Rex"}
    store = store_with(table_reader(qa), table_reader(qa))
    store.save(DOG)
    store.apply_correction(
        store.propose_correction("actually make it Max", table_reader(
            {("what is the new value?", "actually make it Max"): "Max"})),
        confirmed=True)
    assert store.ask("what is my dog called?").status == "missing"


# ---- correction ----

def test_correction_proposes_value_from_last_statement() -> None:
    store = store_with(table_reader({}), table_reader({}))
    store.save(DOG)
    value = table_reader({("what is the new value?", "make it 1400 euros"): "1400 euros"})
    proposal = store.propose_correction("make it 1400 euros", value)
    assert proposal.statement_id == "stmt_1"
    assert proposal.new_value == "1400 euros"
    assert store.list_all()[0].superseded is False


def test_correction_needs_confirmation() -> None:
    store = store_with(table_reader({}), table_reader({}))
    store.save(DOG)
    proposal = store.propose_correction("make it Max", table_reader(
        {("what is the new value?", "make it Max"): "Max"}))
    for flag in (False, 1, None):
        with pytest.raises(FactError) as info:
            store.apply_correction(proposal, confirmed=flag)  # type: ignore[arg-type]
        assert info.value.reason == "needs_confirmation"
    assert store.list_all()[0].superseded is False


def test_applied_correction_cannot_be_applied_twice() -> None:
    store = store_with(table_reader({}), table_reader({}))
    store.save(DOG)
    proposal = store.propose_correction("make it Max", table_reader(
        {("what is the new value?", "make it Max"): "Max"}))
    store.apply_correction(proposal, confirmed=True)
    with pytest.raises(FactError) as info:
        store.apply_correction(proposal, confirmed=True)
    assert info.value.reason == "not_current"


def test_correction_without_a_grounded_value_is_refused() -> None:
    store = store_with(table_reader({}), table_reader({}))
    store.save(DOG)
    with pytest.raises(FactError) as info:
        store.propose_correction("actually make it a Corolla", table_reader({}))
    assert info.value.reason == "no_new_value"


def test_correction_value_must_be_in_the_correction() -> None:
    store = store_with(table_reader({}), table_reader({}))
    store.save(DOG)
    wrong = table_reader({("what is the new value?", "make it Max"): "Ace"})
    with pytest.raises(FactError) as info:
        store.propose_correction("make it Max", wrong)
    assert info.value.reason == "bad_reading"


def test_correction_needs_a_statement_to_correct() -> None:
    store = store_with(table_reader({}), table_reader({}))
    with pytest.raises(FactError) as info:
        store.propose_correction("make it Max", table_reader({}))
    assert info.value.reason == "nothing_to_correct"


def test_correction_targets_last_live_statement() -> None:
    store = store_with(table_reader({}), table_reader({}))
    store.save(DOG)
    store.save(CAR)
    value = table_reader({("what is the new value?", "make it a Corolla"): "Corolla"})
    assert store.propose_correction("make it a Corolla", value).statement_id == "stmt_2"
