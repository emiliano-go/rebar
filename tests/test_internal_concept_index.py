"""Tests for organ.internal.concept_index: shortlist by cosine, then structural check."""

from __future__ import annotations

import math
import zlib

import pytest

from organ.graph.errors import GraphError
from organ.internal.concept_index import (
    ConceptError,
    ConceptIndex,
    Lookup,
    Query,
    normalize_term,
    term_matches,
)

DIMS = 128


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic bag-of-words vectors. Different words land in different dimensions."""
    vectors = []
    for text in texts:
        vec = [0.0] * DIMS
        for token in text.lower().split():
            vec[zlib.crc32(token.encode()) % DIMS] += 1.0
        vectors.append(vec)
    return vectors


def index_with(*facts: tuple[str, str, str], **kwargs) -> ConceptIndex:
    index = ConceptIndex(fake_embed, **kwargs)
    for fact_id, subject, attribute in facts:
        index.add(fact_id, subject, attribute)
    return index


def no_scorer(_a: str, _b: str) -> float:
    return 0.0


# ---- spelling ----

@pytest.mark.parametrize("text, expected", [
    ("dogs", "dog"),
    ("Dog's", "dog"),
    ("the Office", "office"),
    ("fav colour", "favorite color"),
    ("favourite colour", "favorite color"),
    ("my favorite color", "favorite color"),
    ("wife", "wife"),
    ("Mr Smith", "mr smith"),
    ("glasses", "glass"),
    ("Zoë's", "zoe"),
])
def test_normalize_term_folds_spelling(text: str, expected: str) -> None:
    assert normalize_term(text) == expected


def test_normalize_term_rejects_non_string() -> None:
    with pytest.raises(ConceptError) as info:
        normalize_term(42)  # type: ignore[arg-type]
    assert info.value.reason == "wrong_type"


def test_term_matches_typo_only_for_long_words() -> None:
    assert term_matches("sisster", "sister")
    assert term_matches("colur", "color")
    assert not term_matches("wife", "life")
    assert not term_matches("son", "sun")
    assert not term_matches("sister", "brother")


def test_term_matches_empty_term_raises() -> None:
    with pytest.raises(ConceptError) as info:
        term_matches("the", "dog")
    assert info.value.reason == "empty_term"


@pytest.mark.parametrize("score", [float("nan"), True, "0.9"])
def test_bad_scorer_output_raises(score: object) -> None:
    def bad(_a: str, _b: str) -> object:
        return score

    with pytest.raises(ConceptError) as info:
        term_matches("mum", "mother", bad, 0.5)  # type: ignore[arg-type]
    assert info.value.reason == "bad_score"


# ---- lookup ----

def test_found_by_plural_and_spelling_variant() -> None:
    index = index_with(("f1", "dog", "name"), ("f2", "me", "fav color"))
    assert index.lookup("what is my dogs name", Query("dogs", "name")) == Lookup(
        "found", fact_id="f1")
    assert index.lookup("what is my favourite colour", Query("me", "favourite colour")) == (
        Lookup("found", fact_id="f2"))


def test_related_but_different_fact_is_never_answered() -> None:
    index = index_with(("f1", "brother", "name"))
    assert index.lookup("what is my sister's name", Query("sister", "name")) == Lookup(
        "missing")


def test_same_subject_different_attribute_is_missing() -> None:
    index = index_with(("f1", "office", "address"))
    assert index.lookup("where is the office", Query("office", "phone")).status == "missing"


def test_same_attribute_different_subject_is_missing() -> None:
    index = index_with(("f1", "office", "address"))
    assert index.lookup("what is the home address", Query("home", "address")).status == (
        "missing")


def test_typo_in_subject_is_found() -> None:
    index = index_with(("f1", "sister", "name"))
    assert index.lookup("who is my sisster", Query("sisster", "name")).fact_id == "f1"


def test_scorer_decides_synonyms_only_when_given() -> None:
    def mum_is_mother(a: str, b: str) -> float:
        return 0.95 if {a, b} == {"mother", "mum"} else 0.0

    index = index_with(("f1", "mother", "birthday"))
    assert index.lookup("when was mum born", Query("mum", "birthday")).status == "missing"
    scored = index_with(("f1", "mother", "birthday"), same_concept=mum_is_mother,
                        same_concept_min=0.9)
    assert scored.lookup("when was mum born", Query("mum", "birthday")).fact_id == "f1"


def test_scorer_below_threshold_does_not_match() -> None:
    def weak(_a: str, _b: str) -> float:
        return 0.5

    index = index_with(("f1", "mother", "birthday"), same_concept=weak, same_concept_min=0.9)
    assert index.lookup("when was mum born", Query("mum", "birthday")).status == "missing"


def test_ambiguous_lists_every_structural_match() -> None:
    index = index_with(("f1", "dog", "name"), ("f2", "dogs", "name"))
    result = index.lookup("dog name", Query("dog", "name"))
    assert result.status == "ambiguous"
    assert result.candidates == ("f1", "f2")
    assert result.fact_id is None


def test_shortlist_floor_excludes_weak_cosine() -> None:
    index = index_with(("f1", "dog", "name"), shortlist_floor=0.99)
    assert index.lookup("what is my dogs name", Query("dogs", "name")).status == "missing"


def test_shortlist_size_limits_candidates() -> None:
    index = index_with(("f1", "dog", "name"), ("f2", "dogs", "name"), shortlist_size=1)
    result = index.lookup("dog name", Query("dog", "name"))
    assert result.status == "found"
    assert result.fact_id == "f1"


def test_empty_index_is_missing() -> None:
    assert ConceptIndex(fake_embed).lookup("dog name", Query("dog", "name")) == Lookup(
        "missing")


def test_remove_drops_fact_from_lookup() -> None:
    index = index_with(("f1", "dog", "name"))
    index.remove("f1")
    assert len(index) == 0
    assert index.lookup("dog name", Query("dog", "name")).status == "missing"


def test_remove_unknown_raises() -> None:
    with pytest.raises(ConceptError) as info:
        ConceptIndex(fake_embed).remove("nope")
    assert info.value.reason == "unknown_id"


def test_duplicate_id_raises() -> None:
    index = index_with(("f1", "dog", "name"))
    with pytest.raises(ConceptError) as info:
        index.add("f1", "cat", "name")
    assert info.value.reason == "duplicate_id"


def test_empty_question_and_empty_term_raise() -> None:
    index = index_with(("f1", "dog", "name"))
    with pytest.raises(ConceptError) as info:
        index.lookup("  ", Query("dog", "name"))
    assert info.value.reason == "empty_question"
    with pytest.raises(ConceptError) as info:
        index.lookup("dog name", Query("the", "name"))
    assert info.value.reason == "empty_term"
    with pytest.raises(ConceptError) as info:
        index.add("f2", "a", "name")
    assert info.value.reason == "empty_term"


def test_query_must_be_a_query() -> None:
    index = index_with(("f1", "dog", "name"))
    with pytest.raises(ConceptError) as info:
        index.lookup("dog name", ("dog", "name"))  # type: ignore[arg-type]
    assert info.value.reason == "wrong_type"


@pytest.mark.parametrize("bad", [
    lambda texts: [],                             # wrong count: one text, no vector
    lambda texts: [[1.0, 0.0], [0.0, 1.0]],       # wrong count: one text, two vectors
    lambda texts: [[0.0, 0.0] for _ in texts],    # zero length
    lambda texts: [[float("nan"), 1.0] for _ in texts],
    lambda texts: "not a list",
])
def test_bad_embedder_output_raises(bad) -> None:
    index = ConceptIndex(bad)
    with pytest.raises(ConceptError) as info:
        index.add("f1", "dog", "name")
    assert info.value.reason == "bad_embedding"


def test_lookup_result_rejects_unknown_status() -> None:
    with pytest.raises(ValueError):
        Lookup("guessed")


def test_errors_are_graph_errors() -> None:
    assert issubclass(ConceptError, GraphError)
    assert all(math.isfinite(x) for v in fake_embed(["dog"]) for x in v)
