"""Tests for organ.internal.who: person words, pronouns from mentions, and "my <relation>"."""

import pytest

from organ.graph.store import EvidenceStore
from organ.internal import who
from organ.internal.factset import FactSet
from organ.internal.ledger import Ledger


def _mentions(*entities):
    ledger = Ledger()
    for turn, entity in enumerate(entities, start=1):
        ledger.record(turn, "mention", entity, "user", f"u{turn}")
    return ledger


def _relations(*rows):
    """rows: (speaker, relation, value_entity) triples stored as entity-reference facts."""
    store = EvidenceStore()
    for entity, attribute, target in rows:
        raw = store.add("record", {}, "test.fixture")
        store.add("record", {"factset": 1, "entity": entity, "attribute": attribute,
                             "value": {"vtype": "entity", "value": target}, "source": raw,
                             "confidence": 1.0, "valid_from": None, "valid_to": None,
                             "complete": True}, "test.fixture", parents=(raw,),
                  status="extracted")
    return FactSet(store)


def test_first_person_is_the_speaker_exactly():
    result = who.resolve("me", speaker="alice", assistant="assistant", mentions=_mentions())
    assert result.status == "resolved" and result.entity == "alice"
    assert result.source == "speaker"


def test_second_person_is_the_assistant_exactly():
    result = who.resolve("You", speaker="alice", assistant="assistant", mentions=_mentions())
    assert result.entity == "assistant" and result.source == "assistant"


def test_it_resolves_to_the_newest_mention_when_recency_is_clear():
    mentions = _mentions("bob", "carol")
    result = who.resolve("it", speaker="alice", assistant="assistant", mentions=mentions)
    assert result.status == "resolved" and result.entity == "carol"
    assert result.source == "mention"


def test_pronoun_with_equal_scores_is_ambiguous_and_lists_candidates():
    mentions = _mentions("bob", "carol")

    def tie(surface, referents):
        return {r.entry_id: 0.6 for r in referents}

    result = who.resolve("he", speaker="alice", assistant="assistant", mentions=mentions,
                         scorer=tie)
    assert result.status == "ambiguous"
    assert set(result.candidates) == {"bob", "carol"}
    assert result.entity is None


def test_pronoun_without_mentions_is_missing_not_guessed():
    result = who.resolve("she", speaker="alice", assistant="assistant", mentions=_mentions())
    assert result.status == "missing" and result.entity is None


def test_a_scorer_that_scores_outside_the_candidates_fails_closed():
    def wrong(surface, referents):
        return {"led_99": 1.0}

    result = who.resolve("they", speaker="alice", assistant="assistant",
                         mentions=_mentions("bob"), scorer=wrong)
    assert result.status == "failed" and result.reason == "scorer_out_of_set"


def test_non_reference_word_is_reported_not_resolved():
    result = who.resolve("Oslo", speaker="alice", assistant="assistant", mentions=_mentions())
    assert result.status == "failed" and result.reason == "not_a_reference"


@pytest.mark.parametrize("bad", ["", "   ", 7])
def test_empty_or_non_text_surface_is_refused(bad):
    with pytest.raises(who.WhoError):
        who.resolve(bad, speaker="alice", assistant="assistant", mentions=_mentions())


def test_my_relation_resolves_through_the_relation_fact():
    facts = _relations(("alice", "sister", "bob"))
    result = who.resolve_my("my sister", speaker="alice", facts=facts)
    assert result.status == "resolved" and result.entity == "bob"
    assert result.source == "relation" and len(result.evidence) == 1


def test_my_relation_without_a_fact_is_missing_and_names_the_fact():
    facts = _relations(("alice", "sister", "bob"))
    result = who.resolve_my("my brother", speaker="alice", facts=facts)
    assert result.status == "missing"
    assert result.missing == ("alice", "brother")


def test_my_relation_with_two_sisters_is_a_conflict_not_a_pick():
    facts = _relations(("alice", "sister", "bob"), ("alice", "sister", "dana"))
    result = who.resolve_my("my sister", speaker="alice", facts=facts)
    assert result.status == "conflict"
    assert set(result.candidates) == {"bob", "dana"}


def test_my_relation_must_be_an_entity_reference():
    store = EvidenceStore()
    raw = store.add("record", {}, "test.fixture")
    store.add("record", {"factset": 1, "entity": "alice", "attribute": "age",
                         "value": {"vtype": "number", "value": 3, "unit": "year"},
                         "source": raw, "confidence": 1.0, "valid_from": None,
                         "valid_to": None, "complete": True}, "test.fixture", parents=(raw,))
    result = who.resolve_my("my age", speaker="alice", facts=FactSet(store))
    assert result.status == "failed" and result.reason == "relation_not_entity"


def test_my_phrase_must_start_with_my():
    with pytest.raises(who.WhoError) as info:
        who.resolve_my("sister", speaker="alice", facts=_relations())
    assert info.value.reason == "not_possessive"


def test_as_mapping_is_json_compatible():
    result = who.resolve("me", speaker="alice", assistant="assistant", mentions=_mentions())
    data = who.as_mapping(result)
    assert data["entity"] == "alice" and data["candidates"] == []
