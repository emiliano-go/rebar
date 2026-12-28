"""Tests for organ.internal.retriever: lexical features, top-k by margin, injected ranker."""

from __future__ import annotations

import pytest

from organ.graph.errors import GraphError
from organ.internal.retriever import DEFAULT_WEIGHTS, RetrievalError, retrieve, tokens

TOOLS = [
    {
        "name": "get_weather",
        "description": "Current weather conditions for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
    {
        "name": "send_email",
        "description": "Send an email message to a recipient",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient address"},
                "body": {"type": "string", "description": "Message text"},
            },
            "required": ["to", "body"],
        },
    },
    {
        "name": "list_files",
        "description": "List files in a directory",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Directory path"}},
        },
    },
]


def test_error_is_graph_error_with_reason() -> None:
    with pytest.raises(RetrievalError) as info:
        retrieve("weather", [{"description": "no name"}])
    assert isinstance(info.value, GraphError)
    assert info.value.reason == "invalid_tool"


def test_tokens_split_camel_case_snake_case_and_plurals() -> None:
    assert {"get", "weather"} <= tokens("getWeather")
    assert {"list", "file"} <= tokens("list_files")
    assert "the" not in tokens("the file")


def test_name_and_description_match_selects_the_right_tool() -> None:
    result = retrieve("weather in a city", TOOLS)
    assert result.status == "done"
    assert result.hits[0].name == "get_weather"
    assert result.ranker == "lexical"


def test_name_weight_outranks_description_weight() -> None:
    tools = [
        {"name": "weather", "description": "unrelated text"},
        {"name": "other", "description": "weather report"},
    ]
    result = retrieve("weather", tools, k=2, margin=1.0)
    assert [h.name for h in result.hits] == ["weather", "other"]
    assert result.hits[0].score > result.hits[1].score


def test_enum_values_are_scored() -> None:
    result = retrieve("fahrenheit", TOOLS)
    assert result.status == "done"
    assert result.hits[0].name == "get_weather"
    fields = dict(result.hits[0].fields)
    assert fields["enums"] == 1.0
    assert fields["name"] == 0.0


def test_parameter_names_and_descriptions_are_scored() -> None:
    result = retrieve("recipient address", TOOLS)
    assert result.hits[0].name == "send_email"


def test_empty_query_is_missing() -> None:
    result = retrieve("the and of", TOOLS)
    assert result.status == "missing"
    assert result.reason == "no_query_terms"
    assert result.hits == ()


def test_no_overlap_is_missing_not_a_guess() -> None:
    result = retrieve("zebra xylophone", TOOLS)
    assert result.status == "missing"
    assert result.reason == "no_match"


def test_k_caps_the_hits() -> None:
    tools = [{"name": f"tool_{i}", "description": "shared word"} for i in range(5)]
    result = retrieve("shared", tools, k=2, margin=1.0)
    assert len(result.hits) == 2


def test_margin_drops_clearly_weaker_tools() -> None:
    tools = [
        {"name": "weather", "description": "x"},
        {"name": "other", "description": "weather"},
    ]
    wide = retrieve("weather", tools, k=2, margin=1.0)
    narrow = retrieve("weather", tools, k=2, margin=0.0)
    assert len(wide.hits) == 2
    assert [h.name for h in narrow.hits] == ["weather"]


def test_ties_are_kept_in_name_order() -> None:
    tools = [{"name": "b_tool", "description": "same"}, {"name": "a_tool", "description": "same"}]
    result = retrieve("same", tools, k=2, margin=0.0)
    assert [h.name for h in result.hits] == ["a_tool", "b_tool"]


def test_ranker_can_rescue_a_tool_with_no_lexical_overlap() -> None:
    seen: list[tuple[str, tuple[str, ...]]] = []

    def ranker(query, pool):
        seen.append((query, tuple(h.name for h in pool)))
        return {"list_files": 0.9}

    result = retrieve("contents of my folder", TOOLS, ranker=ranker)
    assert result.ranker == "injected"
    assert result.status == "done"
    assert [h.name for h in result.hits] == ["list_files"]
    assert seen[0][0] == "contents of my folder"
    assert set(seen[0][1]) == {t["name"] for t in TOOLS}


def test_ranker_scoring_nothing_is_missing() -> None:
    result = retrieve("weather", TOOLS, ranker=lambda q, pool: {})
    assert result.status == "missing"
    assert result.reason == "no_match"


def test_ranker_naming_a_tool_outside_the_pool_fails() -> None:
    result = retrieve("weather", TOOLS, ranker=lambda q, pool: {"ghost": 1.0})
    assert result.status == "failed"
    assert result.reason == "ranker_out_of_pool"


@pytest.mark.parametrize("bad", [1.5, -0.1, float("nan"), True, "0.5"])
def test_ranker_scores_outside_unit_interval_fail(bad) -> None:
    result = retrieve("weather", TOOLS, ranker=lambda q, pool: {"get_weather": bad})
    assert result.status == "failed"
    assert result.reason == "ranker_bad_score"


def test_ranker_cannot_change_which_tools_exist() -> None:
    names_offered = {t["name"] for t in TOOLS}

    def ranker(query, pool):
        assert {h.name for h in pool} == names_offered
        return {"send_email": 1.0}

    result = retrieve("anything", TOOLS, ranker=ranker)
    assert result.hits[0].name == "send_email"


def test_duplicate_tool_names_are_rejected() -> None:
    with pytest.raises(RetrievalError) as info:
        retrieve("x", [{"name": "a"}, {"name": "a"}])
    assert info.value.reason == "duplicate_tool"


@pytest.mark.parametrize("k", [0, -1, 2.0, True])
def test_invalid_k_is_rejected(k) -> None:
    with pytest.raises(RetrievalError) as info:
        retrieve("weather", TOOLS, k=k)
    assert info.value.reason == "invalid_k"


def test_weights_must_name_every_field() -> None:
    with pytest.raises(RetrievalError) as info:
        retrieve("weather", TOOLS, weights={"name": 1.0})
    assert info.value.reason == "invalid_weights"


def test_default_weights_cover_every_field() -> None:
    assert set(DEFAULT_WEIGHTS) == {"name", "description", "parameters", "enums"}
