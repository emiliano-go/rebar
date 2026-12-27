"""Tests for organ.internal.facts: typed fact memory with dates as stated and history."""

from __future__ import annotations

import zlib

import pytest

from organ.graph.errors import GraphError
from organ.internal.concept_index import ConceptIndex, Query
from organ.internal.facts import (
    Extraction,
    Fact,
    FactError,
    FactStore,
    looks_secret,
    parse_stated_date,
)


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic bag-of-words vectors, the same shape the real embedder returns."""
    vectors = []
    for text in texts:
        vec = [0.0] * 128
        for token in text.lower().split():
            vec[zlib.crc32(token.encode()) % 128] += 1.0
        vectors.append(vec)
    return vectors


def clock() -> str:
    return "2026-12-27T10:00:00+00:00"


def store_with_index() -> FactStore:
    return FactStore(clock=clock, index=ConceptIndex(fake_embed))


def fake_extract(candidates: list[Extraction]):
    def extract(_sentence: str) -> list[Extraction]:
        return candidates
    return extract


# ---- dates as stated ----

@pytest.mark.parametrize("text, precision, value", [
    ("2019", "year", "2019"),
    ("2019-03", "month", "2019-03"),
    ("2019-03-14", "day", "2019-03-14"),
    ("March 2019", "month", "2019-03"),
    ("Sept 2019", "month", "2019-09"),
    ("14 March 2019", "day", "2019-03-14"),
    ("March 14, 2019", "day", "2019-03-14"),
    ("June 30 2026", "day", "2026-06-30"),
])
def test_stated_date_keeps_only_stated_precision(text: str, precision: str, value: str) -> None:
    stated = parse_stated_date(text)
    assert stated.text == text
    assert stated.precision == precision
    assert stated.value == value


def test_year_is_never_turned_into_a_january_date() -> None:
    assert parse_stated_date("1961").value == "1961"
    assert parse_stated_date("1961").value != "1961-01-01"


@pytest.mark.parametrize("text", ["2019-02-30", "2019-13", "Smarch 2019", "last spring", "2019-3"])
def test_unrecognised_or_impossible_dates_are_refused(text: str) -> None:
    with pytest.raises(FactError) as info:
        parse_stated_date(text)
    assert info.value.reason == "bad_date"


# ---- save ----

def test_save_keeps_value_span_and_sentence() -> None:
    store = FactStore(clock=clock)
    sentence = "My dog is called Rex."
    fact = store.save(Extraction("dog", "name", "Rex"), sentence)
    assert isinstance(fact, Fact)
    assert fact.value == "Rex"
    assert fact.source.text == "Rex"
    assert sentence[fact.source.start:fact.source.end] == "Rex"
    assert fact.sentence == sentence
    assert fact.created == "2026-12-27T10:00:00+00:00"
    assert fact.supersedes is None


def test_value_occurring_twice_needs_an_offset() -> None:
    store = FactStore(clock=clock)
    sentence = "Rex is the dog and Rex is old."
    with pytest.raises(FactError) as info:
        store.save(Extraction("dog", "name", "Rex"), sentence)
    assert info.value.reason == "ambiguous_span"
    fact = store.save(Extraction("dog", "name", "Rex", value_at=sentence.rindex("Rex")),
                      sentence)
    assert fact.source.start == sentence.rindex("Rex")


def test_value_must_be_exact_substring() -> None:
    store = FactStore(clock=clock)
    with pytest.raises(FactError) as info:
        store.save(Extraction("dog", "name", "rex"), "My dog is called Rex.")
    assert info.value.reason == "not_substring"


def test_when_must_be_substring_and_is_kept_as_stated() -> None:
    store = FactStore(clock=clock)
    sentence = "My mother was born in 1961."
    fact = store.save(Extraction("mother", "birthday", "1961", when="1961"), sentence)
    assert fact.when is not None
    assert fact.when.text == "1961"
    assert fact.when.precision == "year"
    assert fact.when.value == "1961"
    with pytest.raises(FactError) as info:
        store.save(Extraction("mother", "birth", "1961", when="1 January 1961"), sentence)
    assert info.value.reason == "not_substring"


@pytest.mark.parametrize("subject, attribute, value, sentence", [
    ("wifi", "password", "hunter2", "The wifi password is hunter2."),
    ("me", "bank pin", "4411", "My bank pin is 4411."),
    ("app", "config", "sk-abcdef1234567890", "The key is sk-abcdef1234567890."),
    ("me", "card", "4111 1111 1111 1111", "My card is 4111 1111 1111 1111."),
    ("build", "id", "a9f8e7d6c5b4a3f2e1d0c9b8", "The build id is a9f8e7d6c5b4a3f2e1d0c9b8."),
])
def test_secrets_are_refused(subject: str, attribute: str, value: str, sentence: str) -> None:
    store = FactStore(clock=clock)
    with pytest.raises(FactError) as info:
        store.save(Extraction(subject, attribute, value), sentence)
    assert info.value.reason == "secret"
    assert store.list_all() == []


def test_looks_secret_passes_ordinary_facts() -> None:
    assert not looks_secret("dog", "name", "Rex", "My dog is called Rex.")
    assert not looks_secret("office", "address", "12 Elm Street", "The office is at 12 Elm.")


@pytest.mark.parametrize("subject, attribute, value", [
    ("", "name", "Rex"),
    ("dog", "   ", "Rex"),
    ("dog", "name", ""),
    ("dog", "name", "   "),
    ("the", "name", "Rex"),
])
def test_empty_values_are_refused(subject: str, attribute: str, value: str) -> None:
    store = FactStore(clock=clock)
    with pytest.raises(FactError) as info:
        store.save(Extraction(subject, attribute, value), "My dog is called Rex.")
    assert info.value.reason in ("empty_value",)


def test_wrong_types_are_refused() -> None:
    store = FactStore(clock=clock)
    with pytest.raises(FactError) as info:
        store.save(("dog", "name", "Rex"), "My dog is called Rex.")  # type: ignore[arg-type]
    assert info.value.reason == "wrong_type"
    with pytest.raises(FactError) as info:
        store.save(Extraction(None, "name", "Rex"),  # type: ignore[arg-type]
                   "My dog is called Rex.")
    assert info.value.reason == "wrong_type"


def test_duplicate_subject_attribute_is_refused_with_normalized_spelling() -> None:
    store = FactStore(clock=clock)
    store.save(Extraction("dog", "name", "Rex"), "My dog is called Rex.")
    with pytest.raises(FactError) as info:
        store.save(Extraction("Dogs", "NAME", "Max"), "My dogs are called Max.")
    assert info.value.reason == "exists"
    assert [f.value for f in store.list_all()] == ["Rex"]


# ---- candidates from one sentence ----

def test_two_candidates_in_one_sentence_are_two_facts() -> None:
    store = FactStore(clock=clock)
    sentence = "Tomas was born on 14 March 2019 and his sister is Ines."
    extract = fake_extract([
        Extraction("Tomas", "birthday", "14 March 2019", when="14 March 2019"),
        Extraction("Tomas", "sister", "Ines"),
    ])
    facts = store.save_sentence(sentence, extract)
    assert [(f.attribute, f.value) for f in facts] == [
        ("birthday", "14 March 2019"), ("sister", "Ines")]
    assert [f.id for f in store.list_all()] == [f.id for f in facts]


def test_batch_is_all_or_nothing() -> None:
    store = FactStore(clock=clock)
    sentence = "Tomas was born on 14 March 2019 and his sister is Ines."
    extract = fake_extract([
        Extraction("Tomas", "birthday", "14 March 2019", when="14 March 2019"),
        Extraction("Tomas", "sister", "Anna"),
    ])
    with pytest.raises(FactError) as info:
        store.save_sentence(sentence, extract)
    assert info.value.reason == "not_substring"
    assert store.list_all() == []


def test_two_candidates_for_one_key_in_a_batch_are_refused() -> None:
    store = FactStore(clock=clock)
    extract = fake_extract([Extraction("dog", "name", "Rex"), Extraction("dog", "name", "Rex")])
    with pytest.raises(FactError) as info:
        store.save_sentence("My dog is called Rex.", extract)
    assert info.value.reason == "duplicate_in_batch"


def test_extractor_must_return_extractions() -> None:
    store = FactStore(clock=clock)
    with pytest.raises(FactError) as info:
        store.save_sentence("My dog is called Rex.", fake_extract([("dog", "name", "Rex")]))
    assert info.value.reason == "wrong_type"
    with pytest.raises(FactError) as info:
        store.save_sentence("My dog is called Rex.", "not callable")  # type: ignore[arg-type]
    assert info.value.reason == "wrong_type"


def test_empty_sentence_is_refused() -> None:
    with pytest.raises(FactError) as info:
        FactStore(clock=clock).save(Extraction("dog", "name", "Rex"), "  ")
    assert info.value.reason == "empty_value"


# ---- update and history ----

def test_update_needs_confirmation() -> None:
    store = FactStore(clock=clock)
    fact = store.save(Extraction("dog", "name", "Rex"), "My dog is called Rex.")
    for flag in (False, 1, "yes", None):
        with pytest.raises(FactError) as info:
            store.update(fact.id, Extraction("dog", "name", "Max"), "My dog is called Max.",
                         confirmed=flag)  # type: ignore[arg-type]
        assert info.value.reason == "needs_confirmation"
    assert [f.value for f in store.list_all()] == ["Rex"]


def test_update_keeps_history_and_hides_superseded_from_list() -> None:
    store = FactStore(clock=clock)
    old = store.save(Extraction("dog", "name", "Rex"), "My dog is called Rex.")
    new = store.update(old.id, Extraction("dog", "name", "Max"), "My dog is called Max.",
                       confirmed=True)
    assert new.supersedes == old.id
    assert new.value == "Max"
    assert [f.id for f in store.list_all()] == [new.id]
    assert [f.id for f in store.list_all(include_superseded=True)] == [old.id, new.id]
    assert [f.value for f in store.history(new.id)] == ["Rex", "Max"]
    assert [f.value for f in store.history(old.id)] == ["Rex", "Max"]


def test_update_can_change_the_date_as_stated() -> None:
    store = FactStore(clock=clock)
    old = store.save(Extraction("Tomas", "birthday", "1988", when="1988"),
                     "Tomas was born in 1988.")
    new = store.update(old.id, Extraction("Tomas", "birthday", "7 July 1988",
                                          when="7 July 1988"),
                       "Tomas was born on 7 July 1988.", confirmed=True)
    assert new.when is not None
    assert new.when.value == "1988-07-07"
    assert new.when.precision == "day"


def test_superseded_fact_cannot_be_updated_again() -> None:
    store = FactStore(clock=clock)
    old = store.save(Extraction("dog", "name", "Rex"), "My dog is called Rex.")
    store.update(old.id, Extraction("dog", "name", "Max"), "My dog is called Max.",
                 confirmed=True)
    with pytest.raises(FactError) as info:
        store.update(old.id, Extraction("dog", "name", "Ace"), "My dog is called Ace.",
                     confirmed=True)
    assert info.value.reason == "not_current"


def test_update_cannot_change_subject_or_attribute() -> None:
    store = FactStore(clock=clock)
    old = store.save(Extraction("dog", "name", "Rex"), "My dog is called Rex.")
    with pytest.raises(FactError) as info:
        store.update(old.id, Extraction("cat", "name", "Rex"), "My dog is called Rex.",
                     confirmed=True)
    assert info.value.reason == "key_changed"
    assert [f.subject for f in store.list_all()] == ["dog"]


def test_update_unknown_fact_is_refused() -> None:
    with pytest.raises(FactError) as info:
        FactStore(clock=clock).update("fact_9", Extraction("dog", "name", "Rex"),
                                      "My dog is called Rex.", confirmed=True)
    assert info.value.reason == "unknown_fact"


def test_history_of_unknown_fact_is_refused() -> None:
    with pytest.raises(FactError):
        FactStore(clock=clock).history("fact_9")


# ---- recall through the concept index ----

def test_recall_finds_the_stored_fact_by_variant_spelling() -> None:
    store = store_with_index()
    store.save(Extraction("dog", "name", "Rex"), "My dog is called Rex.")
    store.save(Extraction("me", "fav color", "green"), "My fav color is green.")
    answer = store.recall("what is my dogs name", Query("dogs", "name"))
    assert answer.status == "found"
    assert answer.fact is not None and answer.fact.value == "Rex"
    answer = store.recall("what is my favourite colour", Query("me", "favourite colour"))
    assert answer.fact is not None and answer.fact.value == "green"


def test_recall_never_answers_with_a_related_different_fact() -> None:
    store = store_with_index()
    store.save(Extraction("brother", "name", "Jonas"), "Our brother is called Jonas.")
    answer = store.recall("what is my sister's name", Query("sister", "name"))
    assert answer.status == "missing"
    assert answer.fact is None


def test_recall_after_update_returns_the_new_value() -> None:
    store = store_with_index()
    old = store.save(Extraction("office", "address", "12 Elm Street"),
                     "The office address is 12 Elm Street.")
    store.update(old.id, Extraction("office", "address", "9 Pine Road"),
                 "The office moved to 9 Pine Road.", confirmed=True)
    answer = store.recall("where is the office", Query("office", "address"))
    assert answer.fact is not None and answer.fact.value == "9 Pine Road"


def test_recall_without_index_is_refused() -> None:
    with pytest.raises(FactError) as info:
        FactStore(clock=clock).recall("dog name", Query("dog", "name"))
    assert info.value.reason == "no_index"


def test_index_stays_in_step_with_store_on_refused_save() -> None:
    store = store_with_index()
    store.save(Extraction("dog", "name", "Rex"), "My dog is called Rex.")
    with pytest.raises(FactError):
        store.save(Extraction("wifi", "password", "hunter2"), "The wifi password is hunter2.")
    answer = store.recall("wifi password", Query("wifi", "password"))
    assert answer.status == "missing"


def test_errors_are_graph_errors() -> None:
    assert issubclass(FactError, GraphError)
