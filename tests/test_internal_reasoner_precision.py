"""Reasoner tests: since/until against today, date precision, and first-person entities.

Covers the reasoner rules (no models) and the two decoders' first-person mapping, which run
on hand-set one-hot tag probabilities so no encoder weights are needed.
"""

import datetime
import sys
from pathlib import Path

import pytest

from organ.graph.store import EvidenceStore
from organ.internal.reasoner import TODAY_REF, ReasonerError, Want, reason

ROOT = Path(__file__).resolve().parents[1]
TODAY = datetime.date(2026, 12, 27)


def fact(store, entity, attribute, value, vtype, precision=None, unit=""):
    item = {"entity": entity, "attribute": attribute, "value": value, "vtype": vtype,
            "unit": unit}
    if precision is not None:
        item["precision"] = precision
    return store.add("record", item, "test.fixture", None, status="raw")


def derived(store):
    return [i for i in store.items() if i["kind"] == "derived"]


def since(entity, attribute):
    return Want("g", entity, attribute, None, "date_diff",
                {"start": attribute, "end": TODAY_REF})


def until(entity, attribute):
    return Want("g", entity, attribute, None, "date_diff",
                {"start": TODAY_REF, "end": attribute})


# -- since / until against today ------------------------------------------------------------

def test_since_is_days_from_the_stored_date_not_the_date_itself():
    store = EvidenceStore()
    fact(store, "Ana", "last visit", "2026-06-01", "date")
    report = reason(store, [since("Ana", "last visit")], today=TODAY)
    assert report.goals == {"g": "satisfied"}
    (item,) = derived(store)
    assert item["value"]["vtype"] == "number" and item["value"]["unit"] == "day"
    assert item["value"]["value"] == 209  # 2026-06-01 .. 2026-12-27
    assert item["value"]["value"] != "2026-06-01"


def test_until_is_days_from_today_to_the_stored_date():
    store = EvidenceStore()
    fact(store, "Ana", "passport expiry", "2027-01-27", "date")
    reason(store, [until("Ana", "passport expiry")], today=TODAY)
    (item,) = derived(store)
    assert item["value"]["value"] == 31 and item["value"]["unit"] == "day"


def test_since_without_an_injected_today_is_missing_not_guessed():
    store = EvidenceStore()
    fact(store, "Ana", "last visit", "2026-06-01", "date")
    report = reason(store, [since("Ana", "last visit")])
    assert report.goals == {"g": "missing"}
    assert report.missing[0]["needs"][0]["entity"] == "reasoner.clock"
    assert derived(store) == []


def test_since_is_recomputed_for_a_new_today_not_reused_from_an_old_answer():
    store = EvidenceStore()
    fact(store, "Ana", "last visit", "2026-06-01", "date")
    reason(store, [since("Ana", "last visit")], today=TODAY)
    report = reason(store, [since("Ana", "last visit")], today=datetime.date(2027, 1, 1))
    assert report.goals == {"g": "satisfied"}
    values = sorted(i["value"]["value"] for i in derived(store))
    assert values == [209, 214]  # 2026-06-01 .. 2027-01-01 is 214 days


# -- precision ------------------------------------------------------------------------------

def test_year_only_value_does_not_make_reason_raise_and_answers_at_year_precision():
    store = EvidenceStore()
    fact(store, "Ana", "first job year", "1990", "date", precision="year")
    report = reason(store, [Want("g", "Ana", "first job year")])
    assert report.goals == {"g": "satisfied"}


def test_year_precision_is_inferred_from_format_when_not_stated():
    store = EvidenceStore()
    fact(store, "Ana", "first job year", "1990", "date")
    report = reason(store, [Want("g", "Ana", "first job year")])
    assert report.goals == {"g": "satisfied"}


def test_since_a_year_is_whole_years_not_a_fake_day_count():
    store = EvidenceStore()
    fact(store, "Ana", "first job year", "1990", "date", precision="year")
    reason(store, [since("Ana", "first job year")], today=TODAY)
    (item,) = derived(store)
    assert item["value"]["value"] == 36
    assert item["value"]["unit"] == "year" and item["value"]["precision"] == "year"


def test_since_a_month_is_whole_months_not_a_fake_day_count():
    store = EvidenceStore()
    fact(store, "Ana", "rent due month", "2020-03", "date", precision="month")
    reason(store, [since("Ana", "rent due month")], today=TODAY)
    (item,) = derived(store)
    assert item["value"]["value"] == 81  # 2020-03 .. 2026-12
    assert item["value"]["unit"] == "month" and item["value"]["precision"] == "month"


def test_mixed_precision_comparison_is_refused():
    store = EvidenceStore()
    fact(store, "Ana", "first job year", "1990", "date", precision="year")
    fact(store, "Ana", "birthday", "1990-06-15", "date")
    goal = Want("g", "Ana", "first job year", None, "compare",
                {"a": {"entity": "Ana", "attribute": "first job year"},
                 "b": {"entity": "Ana", "attribute": "birthday"}, "op": "gt"})
    report = reason(store, [goal])
    assert report.goals == {"g": "refused"}
    assert report.refused[0]["reason"] == "precision_mismatch"


def test_age_from_a_year_only_birth_is_missing_not_guessed():
    store = EvidenceStore()
    fact(store, "Ana", "birth_date", "1990", "date", precision="year")
    report = reason(store, [Want("a", "Ana", "age", None, "age", {})], today=TODAY)
    assert report.goals == {"a": "missing"}
    assert "range" in report.missing[0]["needs"][0]["why"]
    assert derived(store) == []


def test_a_day_precision_date_with_a_wrong_format_still_raises():
    store = EvidenceStore()
    fact(store, "Ana", "birthday", "1990-13-01", "date", precision="day")
    with pytest.raises(ReasonerError) as info:
        reason(store, [Want("g", "Ana", "birthday")])
    assert info.value.reason == "malformed_fact"


def test_evidence_value_keeps_the_date_precision():
    sys.path.insert(0, str(ROOT))
    from model.reader_heads import evidence_value
    item = {"entity": "Ana", "attribute": "first job year", "value": "1990", "unit": "",
            "vtype": "date", "precision": "year", "confidence": 0.99}
    assert evidence_value(item) == {"entity": "Ana", "attribute": "first job year",
                                    "value": "1990", "vtype": "date", "unit": "",
                                    "precision": "year"}
    number = {"entity": "Ana", "attribute": "salary", "value": 5, "unit": "", "vtype": "number",
              "precision": None, "confidence": 0.99}
    assert "precision" not in evidence_value(number)


# -- count over stored facts -----------------------------------------------------------------

def test_count_goal_from_the_planner_counts_one_entitys_stored_facts():
    store = EvidenceStore()
    dog = fact(store, "Chloe", "owns a dog", True, "bool")
    fact(store, "Ben", "owns a dog", True, "bool")
    report = reason(store, [Want("g", "Chloe", "owns a dog", None, "count")])
    assert report.goals == {"g": "satisfied"}
    (item,) = derived(store)
    assert item["value"]["value"] == 1
    assert item["value"]["counted"]["fact_ids"] == [dog]
    assert item["value"]["complete"] is False


# -- first-person entity in both decoders ----------------------------------------------------

def _onehot(index: int, size: int) -> list[float]:
    return [1.0 if i == index else 0.0 for i in range(size)]


def test_extractor_decode_maps_first_person_owner_to_user():
    sys.path.insert(0, str(ROOT / "training" / "reasoner"))
    sys.modules.pop("common", None)   # another folder has a module of the same name
    import train_extract as ex
    from common import EXTRACT_TAGS, VALUE_TYPES
    words = ["I", "think", "my", "salary", "is", "5"]
    tags = ["O", "O", "B-ENT", "B-ATTR", "O", "B-VAL"]
    tags_p = [_onehot(EXTRACT_TAGS.index(t), len(EXTRACT_TAGS)) for t in tags]
    types_p = [None] * 5 + [_onehot(VALUE_TYPES.index("number"), len(VALUE_TYPES))]
    (fact_,) = ex.decode(words, tags_p, types_p)
    assert fact_["entity"] == "user"
    assert fact_["attribute"] == "salary" and fact_["value"] == "5"
    assert fact_["vtype"] == "number"


def test_planner_decode_gives_a_goal_for_a_first_person_question():
    sys.path.insert(0, str(ROOT / "training" / "reasoner"))
    sys.modules.pop("common", None)   # another folder has a module of the same name
    import train_plan as pl
    from common import PLAN_TAGS
    words = ["what", "is", "my", "salary"]
    tags = ["B-LOOKUP", "I-LOOKUP", "B-ENT", "B-ATTR"]
    probs = [_onehot(PLAN_TAGS.index(t), len(PLAN_TAGS)) for t in tags]
    (goal,) = pl.decode(words, probs, 0.5)
    assert goal["kind"] == "lookup" and goal["entity"] == "user"
    assert goal["attribute"] == "salary"


def test_planner_decode_gives_a_first_person_age_goal():
    sys.path.insert(0, str(ROOT / "training" / "reasoner"))
    sys.modules.pop("common", None)   # another folder has a module of the same name
    import train_plan as pl
    from common import PLAN_TAGS
    words = ["how", "old", "am", "I"]
    tags = ["B-AGE", "I-AGE", "I-AGE", "B-ENT"]
    probs = [_onehot(PLAN_TAGS.index(t), len(PLAN_TAGS)) for t in tags]
    (goal,) = pl.decode(words, probs, 0.5)
    assert goal == {"kind": "age", "entity": "user", "attribute": None, "conf": 1.0}
