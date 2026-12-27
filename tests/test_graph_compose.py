"""Tests for the composer: response_plan (O1), phrases (O2), surface (O3), compose.

All evidence is built in a plain EvidenceStore. The arranger is a deterministic fake.
"""

import re

import pytest

from organ.graph import compose as compose_mod
from organ.graph import surface
from organ.graph.compose import Answer, ComposeError, Refusal, compose, confirm
from organ.graph.errors import GraphError
from organ.graph.phrases import FRAMES, TABLE, PhraseError, Rotation
from organ.graph.response_plan import Goal, PlanError, arrange, legal_shapes
from organ.graph.segments import Connective, Field, SegmentError, render
from organ.graph.store import EvidenceStore


def _key(text):
    return re.sub(r"\s+", "", text).casefold()


def base_store():
    store = EvidenceStore()
    store.add("text", "Green", "fake.extract", source={"uri": "doc1", "page": 1,
                                                       "box": [0, 0, 10, 10]})
    store.add("text", "Blue", "fake.extract", source={"uri": "doc1", "page": 1,
                                                      "box": [20, 0, 30, 10]})
    store.add("number", {"value": 5, "unit": "kg"}, "fake.extract")
    store.add("number", {"value": 3, "unit": "kg"}, "fake.extract")
    store.add("number", {"value": 2, "unit": "m"}, "fake.extract")
    return store


# --- O1: response plan -------------------------------------------------------------------


def test_direct_shapes_skip_non_scalar_records():
    store = base_store()
    store.add("record", {"a": 1, "b": 2}, "fake.extract")
    kinds = [(s.kind, s.evidence_ids) for s in legal_shapes(store)]
    assert ("direct", ("ev_1",)) in kinds
    assert ("direct", ("ev_6",)) not in kinds


def test_comparison_only_within_one_unit_and_true_relation():
    shapes = legal_shapes(base_store())
    comparisons = {(s.evidence_ids, s.relation) for s in shapes if s.kind == "comparison"}
    assert (("ev_3", "ev_4"), "gt") in comparisons
    assert not any("ev_5" in ids for ids, _ in comparisons)


def test_spatial_comparison_from_boxes_on_same_page():
    shapes = legal_shapes(base_store())
    spatial = {(s.evidence_ids, s.relation) for s in shapes
               if s.kind == "comparison" and s.relation in ("left_of", "right_of")}
    assert (("ev_1", "ev_2"), "left_of") in spatial
    assert (("ev_2", "ev_1"), "right_of") in spatial


def test_aggregate_derivation_and_support_shapes():
    store = base_store()
    shapes = legal_shapes(store)
    sums = [s for s in shapes if s.kind == "derivation" and s.aggregate == "sum"]
    assert [s.evidence_ids for s in sums] == [("ev_3", "ev_4")]
    assert any(s.kind == "support" and s.evidence_ids == ("ev_1",) for s in shapes)


def test_contested_items_never_offered():
    store = EvidenceStore()
    store.add("text", "Maybe", "fake.extract", status="contested")
    store.add("text", "Green", "fake.extract")
    ids = {i for s in legal_shapes(store) for i in s.evidence_ids}
    assert "ev_1" not in ids and "ev_2" in ids


def test_missing_shape_from_unresolved_goal():
    store = EvidenceStore()
    store.add("text", "the capital of the region", "fake.goal")
    shapes = legal_shapes(store, [Goal("g1", "ev_1")])
    missing = [(s.kind, s.goal_id) for s in shapes if s.kind == "missing"]
    assert missing == [("missing", "g1")]


def test_default_order_is_fixed_and_arranger_orders_within_offered():
    store = base_store()
    candidates = legal_shapes(store)
    default = arrange(candidates)
    assert [s.kind for s in default][0] == "direct"

    def reverse(shapes):
        return [s.shape_id for s in reversed(shapes)]

    reordered = arrange(candidates, reverse)
    assert [s.shape_id for s in reordered] == list(reversed([s.shape_id for s in candidates]))


@pytest.mark.parametrize("answer, reason", [
    (["not:offered"], "shapes not offered"),
    (["direct:ev_1", "direct:ev_1"], "duplicate"),
    ("direct:ev_1", "list of shape ids"),
    ([1], "list of shape ids"),
])
def test_arranger_cannot_add_or_repeat_shapes(answer, reason):
    candidates = legal_shapes(base_store())
    with pytest.raises(PlanError) as info:
        arrange(candidates, lambda shapes: answer)
    assert info.value.reason == "arranger_rejected"
    assert reason in info.value.message


# --- O2: phrase table ------------------------------------------------------------------


def test_every_row_is_a_valid_frame_and_ids_are_unique():
    assert len({p.phrase_id for p in TABLE}) == len(TABLE)
    for phrase in TABLE:
        assert FRAMES[phrase.phrase_id].text == phrase.text
        assert phrase.language in ("en", "es")


def test_both_languages_cover_every_intent_used_by_compose():
    for intent in ("answer", "support", "caveat", "missing", "derivation", "confirm"):
        for language in ("en", "es"):
            assert Rotation().pick(intent, language, "plain", "short").language == language


def test_rotation_does_not_repeat_until_candidates_are_used():
    rotation = Rotation()
    picks = [rotation.pick("answer", "en", "plain", "short").phrase_id for _ in range(4)]
    assert picks[0] != picks[1]
    assert picks[:2] == picks[2:]


def test_exact_style_or_length_beats_any_rows():
    rotation = Rotation()
    chosen = {rotation.pick("answer", "en", "formal", "short").text for _ in range(4)}
    assert chosen == {"According to the evidence, {a}.", "The evidence gives {a}."}


def test_relation_frames_are_selected_by_relation():
    phrase = Rotation().pick("comparison", "en", "plain", "short", relation="gt")
    assert phrase.relation == "gt" and "{a}" in phrase.text and "{b}" in phrase.text


@pytest.mark.parametrize("args", [
    ("answer", "fr", "plain", "short"),
    ("answer", "en", "shouty", "short"),
    ("answer", "en", "plain", "tiny"),
    ("comparison", "en", "plain", "short", "unknown_relation"),
])
def test_unknown_lookups_raise(args):
    with pytest.raises(PhraseError):
        Rotation().pick(*args)


# --- surface ---------------------------------------------------------------------------


def test_typed_name_is_capitalized_only_when_it_occurs_once():
    assert surface.finish("paris is big.", [("paris", "place")]) == "Paris is big."
    with pytest.raises(surface.SurfaceError) as info:
        surface.finish("paris and paris.", [("paris", "place")])
    assert info.value.reason == "ambiguous_casing_slot"


def test_untyped_or_missing_casing_is_refused():
    with pytest.raises(surface.SurfaceError) as info:
        surface.finish("green.", [("green", "colour")])
    assert info.value.reason == "untyped_casing"
    with pytest.raises(surface.SurfaceError) as info:
        surface.finish("green.", [("blue", "place")])
    assert info.value.reason == "casing_slot_missing"


def test_spacing_and_sentence_start_only():
    assert surface.finish("  green   ,  blue  .", []) == "Green, blue."


def test_digits_are_never_changed_by_surface():
    text = "value 3.5 kg ."
    assert surface.finish(text, []) == "Value 3.5 kg."


def test_tables_and_dates_need_segment_types():
    with pytest.raises(surface.SurfaceError) as info:
        surface.table_segments()
    assert info.value.reason == "table_needs_segment_type"
    with pytest.raises(surface.SurfaceError) as info:
        surface.date_segments()
    assert info.value.reason == "date_needs_segment_type"


# --- compose ----------------------------------------------------------------------------


def test_direct_answer_is_checked_text_only():
    store = base_store()
    result = compose(store, arranger=lambda shapes: [shapes[0].shape_id])
    assert isinstance(result, Answer)
    assert result.text == "Green."
    assert _key(result.text) == _key(render(list(result.segments), store, FRAMES))


def test_comparison_renders_relation_frame():
    store = base_store()

    def only_gt(shapes):
        return [s.shape_id for s in shapes if s.kind == "comparison" and s.relation == "gt"]

    result = compose(store, arranger=only_gt)
    assert isinstance(result, Answer)
    assert result.text == "5 kg is greater than 3 kg."


def test_support_gets_claim_free_connective():
    store = base_store()
    store.add("text", "Red", "fake.extract", source={"uri": "doc1", "page": 1,
                                                     "box": [40, 0, 50, 10]})

    def direct_then_support(shapes):
        return ["direct:ev_1", "support:ev_2"]

    result = compose(store, arranger=direct_then_support)
    assert isinstance(result, Answer)
    assert result.text.startswith("Green. Also, ")
    assert any(isinstance(s, Connective) and s.name == "also" for s in result.segments)


def test_typed_place_is_capitalized_in_answer():
    store = EvidenceStore()
    store.add("text", "paris", "fake.extract")
    result = compose(store, typed={"ev_1": "place"})
    assert result.text == "Paris."


def test_list_layout_joins_items_with_checked_connectives():
    store = EvidenceStore()
    store.add("text", "Green", "fake.extract")
    store.add("text", "Blue", "fake.extract")
    result = compose(store, layout="list")
    assert result.text == "Green, Blue."


def test_table_layout_is_refused_with_reason():
    result = compose(base_store(), layout="table")
    assert result == Refusal("I can't support an answer.", "table_needs_segment_type")


def test_no_answer_shape_is_refused_with_fixed_text():
    store = EvidenceStore()
    store.add("text", "Maybe", "fake.extract", status="contested")
    result = compose(store)
    assert result == Refusal("I can't support an answer.", "no_answer_shape")


def test_spanish_refusal_text_is_fixed_too():
    store = EvidenceStore()
    result = compose(store, language="es")
    assert result == Refusal("No puedo respaldar una respuesta.", "no_answer_shape")


def test_checker_rejection_becomes_refusal(monkeypatch):
    def reject(*_args, **_kwargs):
        raise SegmentError("relation_not_proven", "forced for test")

    monkeypatch.setattr(compose_mod, "render", reject)
    result = compose(base_store())
    assert result == Refusal("I can't support an answer.", "relation_not_proven")


def test_arranger_rejection_becomes_refusal():
    result = compose(base_store(), arranger=lambda shapes: ["bogus"])
    assert isinstance(result, Refusal)
    assert result.reason == "arranger_rejected"


def test_caveat_is_rendered_after_answer():
    store = EvidenceStore()
    store.add("text", "Green", "fake.extract")
    store.add("text", "Source is an older draft", "caveat")

    result = compose(store, arranger=lambda shapes: ["direct:ev_1", "caveats:ev_2"])
    assert result.text == "Green. Caveat: Source is an older draft."


def test_missing_goal_is_rendered_as_not_found():
    store = EvidenceStore()
    store.add("text", "the population of the town", "fake.goal")
    result = compose(store, goals=[Goal("g1", "ev_1")],
                     arranger=lambda shapes: [s.shape_id for s in shapes if s.kind == "missing"])
    assert result.text == "Not found: the population of the town."


def test_confirmation_needs_verified_write_receipt():
    store = EvidenceStore()
    store.add("text", "Favorite color", "fake.label")
    store.add("text", "Green", "fake.value")
    store.add("text", "ok", "write:favorites", status="raw")
    result = confirm(store, label_id="ev_1", value_id="ev_2", receipt_id="ev_3")
    assert result == Refusal("I can't support an answer.", "no_write_receipt")


def test_confirmation_text_in_english_and_spanish():
    store = EvidenceStore()
    store.add("text", "Favorite color", "fake.label")
    store.add("text", "Green", "fake.value")
    store.add("text", "ok", "write:favorites", status="verified")
    en = confirm(store, label_id="ev_1", value_id="ev_2", receipt_id="ev_3")
    es = confirm(store, label_id="ev_1", value_id="ev_2", receipt_id="ev_3", language="es")
    assert en.text == "Saved. Favorite color: Green."
    assert es.text == "Guardado. Favorite color: Green."


def test_unsupported_language_or_layout_raises_not_refuses():
    with pytest.raises(ComposeError):
        compose(base_store(), language="fr")
    with pytest.raises(ComposeError):
        compose(base_store(), layout="poem")


def test_refusal_and_answer_errors_are_graph_errors():
    assert issubclass(ComposeError, GraphError)
    assert issubclass(PlanError, GraphError)
    assert issubclass(PhraseError, GraphError)
    assert issubclass(surface.SurfaceError, GraphError)


def test_field_segments_remain_renderable_by_store_ids():
    store = base_store()
    assert render([Field("ev_3", ())], store) == "5 kg"
