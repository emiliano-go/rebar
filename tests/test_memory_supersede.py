"""Tests for organ.graph.memory_supersede."""
from __future__ import annotations

import pathlib

from organ.graph.memory_supersede import (
    DeterministicKVStore,
    TemporalMemoryStore,
    expand_query_aliases,
)
from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore


def test_temporal_memory_upsert_and_supersede() -> None:
    graph = TurnGraph()
    req_id = graph.request("Where does Alice live?")
    store = TemporalMemoryStore()

    nid1 = store.upsert_fact("Alice", "city", "Boston", graph, ts=100, for_=req_id)
    assert nid1 in graph.nodes(live_only=True)
    assert len(store.query_live_facts("Alice", "city")) == 1
    assert store.query_live_facts("Alice", "city")[0]["value"] == "Boston"

    # Supersede with a newer value: old node must be reverted (live=False)
    nid2 = store.upsert_fact("Alice", "city", "Seattle", graph, ts=200, for_=req_id)
    live_nodes = graph.nodes(live_only=True)
    all_nodes = graph.nodes(live_only=False)

    assert nid1 not in live_nodes
    assert nid1 in all_nodes
    assert nid2 in live_nodes

    facts = store.query_live_facts("Alice", "city")
    assert len(facts) == 1
    assert facts[0]["node_id"] == nid2
    assert facts[0]["value"] == "Seattle"
    assert facts[0]["ts"] == 200
    assert facts[0]["supersedes"] == [nid1]


def test_temporal_memory_filters_and_case_insensitivity() -> None:
    graph = TurnGraph()
    store = TemporalMemoryStore()
    store.upsert_fact("Lau", "birthday", "May 4", graph, ts=1)
    store.upsert_fact("Lau", "city", "Madrid", graph, ts=2)
    store.upsert_fact("Bob", "city", "Lisbon", graph, ts=3)

    # Case-insensitive overwrite
    store.upsert_fact("lau", "CITY", "Barcelona", graph, ts=4)

    all_live = store.query_live_facts()
    assert len(all_live) == 3

    lau_facts = store.query_live_facts(entity="LAU")
    assert {f["attribute"].lower(): f["value"] for f in lau_facts} == {
        "birthday": "May 4",
        "city": "Barcelona",
    }

    city_facts = store.query_live_facts(attribute="city")
    assert {f["entity"]: f["value"] for f in city_facts} == {
        "lau": "Barcelona",
        "Bob": "Lisbon",
    }


def test_expand_query_aliases_two_hop_and_possessive(tmp_path: pathlib.Path) -> None:
    profile = UserProfileStore(tmp_path / "profile.jsonl")
    profile.remember_alias("sister", "Lau")

    expanded, applied = expand_query_aliases(
        "When is my sister's birthday?",
        profile,
        alias_map={"Lau": "Laura Gomez"},
    )
    assert applied == [("sister", "Lau"), ("Lau", "Laura Gomez")]
    assert "Lau" in expanded
    assert "Laura Gomez" in expanded
    assert "sister's birthday" in expanded


def test_expand_query_aliases_from_live_turn_graph_ignores_reverted(tmp_path: pathlib.Path) -> None:
    profile = UserProfileStore(tmp_path / "profile.jsonl")
    profile.remember_alias("old_nick", "Ghost")
    profile.forget("alias:old_nick")

    graph = TurnGraph()
    store = TemporalMemoryStore()
    old_nid = store.upsert_fact("boss", "alias", "OldBoss", graph, ts=1)
    new_nid = store.upsert_fact("boss", "alias", "Elena", graph, ts=2)
    assert old_nid not in graph.nodes(live_only=True)
    assert new_nid in graph.nodes(live_only=True)

    expanded, applied = expand_query_aliases("Email my boss and old_nick", profile, alias_map=graph)
    assert applied == [("boss", "Elena")]
    assert "Elena" in expanded
    assert "OldBoss" not in expanded
    assert "Ghost" not in expanded


def test_expand_query_aliases_cycle_and_word_boundary() -> None:
    # Cycle protection: A -> B -> A must not loop
    expanded, applied = expand_query_aliases(
        "Tell A about it",
        profile=None,
        alias_map={"A": "B", "B": "A"},
    )
    assert applied == [("A", "B"), ("B", "A")]
    assert "B" in expanded

    # Word boundary: "cat" must not match "caterpillar"
    unchanged, none_applied = expand_query_aliases(
        "Look at the caterpillar",
        profile=None,
        alias_map={"cat": "Milo"},
    )
    assert unchanged == "Look at the caterpillar"
    assert none_applied == []


def test_deterministic_kv_store_lifecycle() -> None:
    kv = DeterministicKVStore()
    n1 = kv.kv_put("user:theme", "light")
    n2 = kv.kv_put("user:lang", "en")
    kv.kv_put("sys:version", 2)

    assert kv.kv_get("user:theme") == "light"
    assert kv.kv_get("missing", "fallback") == "fallback"
    assert kv.kv_list("user:") == {"user:theme": "light", "user:lang": "en"}
    assert kv.kv_list() == {"user:theme": "light", "user:lang": "en", "sys:version": 2}

    # Overwrite reverts old node
    n3 = kv.kv_put("user:theme", "dark")
    assert n1 not in kv.graph.nodes(live_only=True)
    assert n1 in kv.graph.nodes(live_only=False)
    assert n3 in kv.graph.nodes(live_only=True)
    assert kv.kv_get("user:theme") == "dark"

    # Delete reverts live node and returns True; second delete returns False
    assert kv.kv_delete("user:lang") is True
    assert kv.kv_delete("user:lang") is False
    assert n2 not in kv.graph.nodes(live_only=True)
    assert kv.kv_get("user:lang") is None
    assert kv.kv_list("user:") == {"user:theme": "dark"}
