"""Tests for organ.internal.factset: the fact format, dates, values, and the FactSet view."""

import datetime
from fractions import Fraction

import pytest

from organ.graph.store import EvidenceStore
from organ.internal.factset import (Fact, FactError, FactSet, Value, canon_value,
                                    normalize_attribute, parse_date)


def _store_with_fact(payload, parents_source=None, status="extracted"):
    store = EvidenceStore()
    raw = store.add("record", {"row": 1}, "test.fixture")
    source = raw if parents_source is None else parents_source
    fact_payload = dict(payload, source=source)
    store.add("record", fact_payload, "test.fixture", parents=(raw,), status=status)
    return store, raw


def _payload(entity="alice", attribute="birth_date", value=None, **extra):
    base = {"factset": 1, "entity": entity, "attribute": attribute,
            "value": value or {"vtype": "date", "value": "1990-06-15"}, "source": "pending",
            "confidence": 1.0, "valid_from": None, "valid_to": None, "complete": False}
    base.update(extra)
    return base


def test_normalize_attribute_lowers_and_joins_separators():
    assert normalize_attribute(" Birth Date ") == "birth_date"
    assert normalize_attribute("home-town") == "home_town"


@pytest.mark.parametrize("bad", ["", "1st", "a" * 65, "a.b", 3])
def test_normalize_attribute_refuses_non_names(bad):
    with pytest.raises(FactError) as info:
        normalize_attribute(bad)
    assert info.value.reason in ("invalid_attribute", "wrong_type")


@pytest.mark.parametrize("text,first,last,precision", [
    ("2020-02-29", datetime.date(2020, 2, 29), datetime.date(2020, 2, 29), "day"),
    ("2021-02", datetime.date(2021, 2, 1), datetime.date(2021, 2, 28), "month"),
    ("2020", datetime.date(2020, 1, 1), datetime.date(2020, 12, 31), "year"),
])
def test_parse_date_keeps_precision(text, first, last, precision):
    assert parse_date(text) == (first, last, precision)


@pytest.mark.parametrize("bad", ["2021-02-29", "2021-13", "21", "June 2020", "2020-1-1"])
def test_parse_date_refuses_what_is_not_iso(bad):
    with pytest.raises(FactError) as info:
        parse_date(bad)
    assert info.value.reason == "invalid_date"


def test_number_value_is_exact_and_round_trips_through_json():
    value = Value.number("1/3", "kg")
    assert value.value == Fraction(1, 3)
    assert Value.from_json(value.to_json()) == value
    assert Value.number(12.5, "USD").to_json()["value"] == 12.5


def test_unit_only_on_numbers_and_precision_only_on_dates():
    with pytest.raises(FactError):
        Value("text", "x", unit="kg")
    with pytest.raises(FactError):
        Value("number", Fraction(1), precision="day")


def test_date_value_infers_precision_and_refuses_a_wrong_one():
    assert Value.date("2020").precision == "year"
    with pytest.raises(FactError) as info:
        Value("date", "2020", precision="day")
    assert info.value.reason == "precision_mismatch"


def test_fact_refuses_bad_confidence_and_inverted_window():
    with pytest.raises(FactError):
        Fact("alice", "age", Value.number(3), "ev_1", confidence=1.5)
    with pytest.raises(FactError) as info:
        Fact("alice", "home", Value("text", "Oslo"), "ev_1", valid_from="2021", valid_to="2020")
    assert info.value.reason == "invalid_window"


def test_fact_window_covers_its_days_and_open_bounds():
    fact = Fact("alice", "home", Value("text", "Oslo"), "ev_1", valid_from="2019-05",
                valid_to=None)
    assert fact.covers(datetime.date(2019, 5, 1))
    assert not fact.covers(datetime.date(2019, 4, 30))
    assert fact.covers(datetime.date(2040, 1, 1))


def test_payload_round_trips_a_fact():
    fact = Fact("alice", "birth_date", Value.date("1990-06-15"), "ev_1", complete=True)
    restored = Fact.from_payload(dict(fact.payload()), fact_id="ev_2", contested=False)
    assert restored.value == fact.value and restored.complete is True
    assert restored.fact_id == "ev_2"


def test_fact_payload_with_extra_keys_is_refused():
    store = EvidenceStore()
    raw = store.add("record", {}, "test.fixture")
    payload = _payload(source=raw, extra="nope")
    with pytest.raises(FactError) as info:
        Fact.from_payload(payload, fact_id="ev_9", contested=False)
    assert info.value.reason == "invalid_payload"


def test_factset_reads_only_fact_items_and_skips_other_evidence():
    store, raw = _store_with_fact(_payload(source="pending"))
    store.add("text", "just a sentence", "test.fixture")
    fs = FactSet(store)
    assert len(fs) == 1
    assert fs.all()[0].source == raw


def test_factset_refuses_a_fact_whose_source_is_not_its_parent():
    store = EvidenceStore()
    raw = store.add("record", {}, "test.fixture")
    other = store.add("record", {}, "test.fixture")
    store.add("record", _payload(source=other), "test.fixture", parents=(raw,))
    with pytest.raises(FactError) as info:
        FactSet(store)
    assert info.value.reason == "source_not_parent"


def test_lookup_finds_one_value_and_keeps_equal_values_from_two_sources():
    store = EvidenceStore()
    a = store.add("record", {}, "test.fixture")
    b = store.add("record", {}, "test.fixture")
    store.add("record", _payload(source=a), "test.fixture", parents=(a,))
    store.add("record", _payload(source=b), "test.fixture", parents=(b,))
    look = FactSet(store).lookup("alice", "birth_date")
    assert look.status == "found"
    assert look.value == Value.date("1990-06-15")
    assert len(look.ids) == 2


def test_lookup_reports_missing_when_no_fact_exists():
    store = EvidenceStore()
    look = FactSet(store).lookup("alice", "birth_date")
    assert look.status == "missing" and look.ids == ()


def test_lookup_keeps_distinct_values_visible_as_conflict():
    store = EvidenceStore()
    a = store.add("record", {}, "test.fixture")
    b = store.add("record", {}, "test.fixture")
    store.add("record", _payload(source=a), "test.fixture", parents=(a,))
    store.add("record", _payload(source=b, value={"vtype": "date", "value": "1991-01-01"}),
              "test.fixture", parents=(b,))
    look = FactSet(store).lookup("alice", "birth_date")
    assert look.status == "conflict"
    assert look.value is None
    assert set(look.ids) == {"ev_3", "ev_4"}


def test_valid_time_separates_values_when_a_day_is_given():
    store = EvidenceStore()
    a = store.add("record", {}, "test.fixture")
    b = store.add("record", {}, "test.fixture")
    oslo = {"vtype": "text", "value": "Oslo"}
    rome = {"vtype": "text", "value": "Rome"}
    store.add("record", _payload(source=a, attribute="home", value=oslo,
                                 valid_from="2010", valid_to="2015"), "test.fixture", parents=(a,))
    store.add("record", _payload(source=b, attribute="home", value=rome,
                                 valid_from="2016", valid_to=None), "test.fixture", parents=(b,))
    fs = FactSet(store)
    assert fs.lookup("alice", "home").status == "conflict"
    look = fs.lookup("alice", "home", as_of=datetime.date(2012, 3, 1))
    assert look.status == "found" and look.value.value == "Oslo"
    assert fs.lookup("alice", "home", as_of=datetime.date(2009, 1, 1)).status == "missing"


def test_contested_evidence_is_a_conflict_even_with_one_value():
    store = EvidenceStore()
    raw = store.add("record", {}, "test.fixture")
    store.add("record", _payload(source=raw), "test.fixture", parents=(raw,), status="contested")
    assert FactSet(store).lookup("alice", "birth_date").status == "conflict"


def test_covered_requires_facts_and_every_one_complete():
    store = EvidenceStore()
    a = store.add("record", {}, "test.fixture")
    b = store.add("record", {}, "test.fixture")
    store.add("record", _payload(source=a, complete=True), "test.fixture", parents=(a,))
    fs = FactSet(store)
    assert fs.covered("birth_date") is True
    assert fs.covered("birth_date", "bob") is False  # no facts for bob, so no claim
    store.add("record", _payload(source=b, complete=False, entity="bob"), "test.fixture",
              parents=(b,))
    assert FactSet(store).covered("birth_date") is False
    assert FactSet(store).covered("birth_date", "alice") is True


def test_canon_value_is_equal_for_equal_values_and_distinct_otherwise():
    assert canon_value(Value.number(2)) == canon_value(Value.number("2"))
    assert canon_value(Value.number(2, "kg")) != canon_value(Value.number(2, "g"))
