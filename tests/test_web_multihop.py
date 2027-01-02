"""Tests for multi-hop web search with parallel escalation and schema-chained tool repair."""
from __future__ import annotations

import time
from typing import Any

from organ.graph.turn_graph import TurnGraph
from organ.graph.web_multihop import (
    WebHopResult,
    run_multihop_web_search,
    run_schema_chained_tool,
)


def test_multihop_entity_carryover_without_escalation() -> None:
    graph = TurnGraph()
    req_id = graph.request("find CEO of company that built Rebar")
    seen_queries: list[str] = []
    fetched_urls: list[str] = []

    def search_fn(query: str) -> list[dict[str, Any]]:
        seen_queries.append(query)
        if query == "creator of Rebar":
            return [
                {
                    "url": "https://example.com/rebar",
                    "title": "Acme Labs",
                    "entity": "Acme Labs",
                    "snippet": "Rebar was built by Acme Labs.",
                    "score": 0.92,
                }
            ]
        return [
            {
                "url": "https://example.com/acme-ceo",
                "title": "Ada Lovelace",
                "entity": "Ada Lovelace",
                "snippet": "Ada Lovelace is CEO of Acme Labs.",
                "score": 0.88,
            }
        ]

    def fetch_page_fn(url: str) -> str:
        fetched_urls.append(url)
        return f"full text of {url}"

    hops = run_multihop_web_search(
        ["creator of Rebar", "CEO of {prev_entity}"],
        search_fn,
        fetch_page_fn,
        graph,
        min_snippet_score=0.6,
        max_pages=2,
        for_=req_id,
    )

    assert len(hops) == 2
    assert isinstance(hops[0], WebHopResult)
    assert seen_queries == ["creator of Rebar", "CEO of Acme Labs"]
    assert fetched_urls == []
    assert [h.escalated for h in hops] == [False, False]
    assert [h.extracted_entity for h in hops] == ["Acme Labs", "Ada Lovelace"]

    nodes = graph.nodes()
    for hop in hops:
        assert len(hop.evidence_node_ids) == 1
        assert nodes[hop.evidence_node_ids[0]]["kind"] == "evidence"


def test_multihop_low_score_escalates_to_parallel_page_fetch() -> None:
    graph = TurnGraph()
    req_id = graph.request("multi-hop with low snippet confidence")
    seen_queries: list[str] = []

    def search_fn(query: str) -> list[dict[str, Any]]:
        seen_queries.append(query)
        if len(seen_queries) == 1:
            return [
                {"url": "https://example.com/p1", "title": "", "snippet": "vague 1", "score": 0.4},
                {"url": "https://example.com/p2", "title": "", "snippet": "vague 2", "score": 0.3},
                {"url": "https://example.com/p3", "title": "", "snippet": "vague 3", "score": 0.1},
            ]
        return [
            {
                "url": "https://example.com/final",
                "title": "Final Answer",
                "entity": "Final Answer",
                "snippet": "Resolved.",
                "score": 0.95,
            }
        ]

    def fetch_page_fn(url: str) -> dict[str, Any]:
        time.sleep(0.05)
        if url.endswith("/p1"):
            return {"text": "Detailed page 1 mentions Project Orion.", "entity": "Project Orion"}
        return {"text": f"Detailed page for {url}"}

    start = time.perf_counter()
    hops = run_multihop_web_search(
        ["obscure clue", "details about {prev_entity}"],
        search_fn,
        fetch_page_fn,
        graph,
        min_snippet_score=0.6,
        max_pages=2,
        for_=req_id,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    # Two 50ms page fetches run in parallel (should be well under 100ms + overhead).
    assert elapsed_ms < 140.0, f"Expected parallel page fetch, took {elapsed_ms:.1f}ms"
    assert hops[0].escalated is True
    assert len(hops[0].fetched_pages) == 2
    assert [p["url"] for p in hops[0].fetched_pages] == [
        "https://example.com/p1",
        "https://example.com/p2",
    ]
    assert hops[0].extracted_entity == "Project Orion"
    assert seen_queries[1] == "details about Project Orion"
    assert hops[1].escalated is False

    # Hop 0 committed 1 search evidence + 2 parallel page evidence nodes.
    nodes = graph.nodes()
    assert len(hops[0].evidence_node_ids) == 3
    assert [nodes[nid]["kind"] for nid in hops[0].evidence_node_ids] == [
        "evidence",
        "evidence",
        "evidence",
    ]


def test_schema_chained_tool_repairs_missing_field_and_runtime_error() -> None:
    graph = TurnGraph()
    req_id = graph.request("book flight with schema repair")
    schema = {
        "required": ["origin", "destination", "date"],
        "properties": {
            "origin": {"type": "string"},
            "destination": {"type": "string"},
            "date": {"type": "string"},
        },
    }
    repair_calls: list[str] = []

    def call_fn(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        assert tool_name == "book_flight"
        if args["date"] == "tomorrow":
            raise ValueError("date must be ISO YYYY-MM-DD")
        return {"confirmation": "ABC123", "args": args}

    def repair_fn(args: dict[str, Any], error_msg: str) -> dict[str, Any]:
        repair_calls.append(error_msg)
        updated = dict(args)
        if "missing required field: date" in error_msg:
            updated["date"] = "tomorrow"
        elif "YYYY-MM-DD" in error_msg:
            updated["date"] = "2027-01-02"
        return updated

    outcome = run_schema_chained_tool(
        "book_flight",
        schema,
        {"origin": "SFO", "destination": "NYC"},
        call_fn,
        repair_fn,
        graph,
        max_rounds=3,
        for_=req_id,
    )

    assert outcome.ok is True
    assert outcome.rounds_used == 3
    assert outcome.final_args["date"] == "2027-01-02"
    assert outcome.result["confirmation"] == "ABC123"
    assert len(repair_calls) == 2

    nodes = graph.nodes()
    assert [nodes[nid]["kind"] for nid in outcome.node_ids] == ["miss", "miss", "evidence"]
    assert nodes[outcome.node_ids[0]]["data"]["stage"] == "schema_validation"
    assert nodes[outcome.node_ids[1]]["data"]["stage"] == "tool_execution"


def test_schema_chained_tool_exhausts_max_rounds() -> None:
    graph = TurnGraph()
    req_id = graph.request("unrecoverable tool error")
    schema = {"required": ["query"], "properties": {"query": {"type": "string"}}}

    def call_fn(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {"ok": False, "error": "upstream 503"}

    def repair_fn(args: dict[str, Any], error_msg: str) -> dict[str, Any]:
        return dict(args)

    outcome = run_schema_chained_tool(
        "search_api",
        schema,
        {"query": "rebar"},
        call_fn,
        repair_fn,
        graph,
        max_rounds=2,
        for_=req_id,
    )

    assert outcome.ok is False
    assert outcome.rounds_used == 2
    assert "upstream 503" in outcome.error
    nodes = graph.nodes()
    assert [nodes[nid]["kind"] for nid in outcome.node_ids] == ["miss", "miss"]


def test_multihop_empty_results_commits_miss_and_skips_dependent_hop() -> None:
    graph = TurnGraph()
    req_id = graph.request("multi-hop with empty first hop")
    seen_queries: list[str] = []

    def search_fn(query: str) -> list[dict[str, Any]]:
        seen_queries.append(query)
        return []

    def fetch_page_fn(url: str) -> str:
        raise AssertionError(f"should not fetch {url}")

    hops = run_multihop_web_search(
        ["unknown topic xyz", "CEO of {prev_entity}"],
        search_fn,
        fetch_page_fn,
        graph,
        for_=req_id,
    )

    assert len(hops) == 2
    assert seen_queries == ["unknown topic xyz"]
    assert hops[0].snippets == []
    assert hops[0].extracted_entity == ""
    assert hops[1].snippets == []
    assert hops[1].extracted_entity == ""

    nodes = graph.nodes()
    n0 = nodes[hops[0].evidence_node_ids[0]]
    n1 = nodes[hops[1].evidence_node_ids[0]]
    assert n0["kind"] == "miss"
    assert n0["data"]["subtype"] == "web_empty_results"
    assert n1["kind"] == "miss"
    assert n1["data"]["subtype"] == "web_missing_prev_entity"


def test_multihop_escalated_page_entity_overrides_low_score_snippet_entity() -> None:
    graph = TurnGraph()
    req_id = graph.request("multi-hop prefers fetched page entity")
    seen_queries: list[str] = []

    def search_fn(query: str) -> list[dict[str, Any]]:
        seen_queries.append(query)
        if len(seen_queries) == 1:
            return [
                {
                    "url": "https://example.com/p1",
                    "title": "Weak Title",
                    "entity": "Noisy Snippet Entity",
                    "snippet": "low confidence snippet",
                    "score": 0.35,
                }
            ]
        return [
            {
                "url": "https://example.com/final",
                "title": "Confirmed",
                "entity": "Confirmed",
                "snippet": "ok",
                "score": 0.9,
            }
        ]

    def fetch_page_fn(url: str) -> dict[str, Any]:
        return {"text": "Full page text", "entity": "Authoritative Page Entity"}

    hops = run_multihop_web_search(
        ["ambiguous query", "details for {prev_entity}"],
        search_fn,
        fetch_page_fn,
        graph,
        min_snippet_score=0.6,
        max_pages=2,
        for_=req_id,
    )

    assert hops[0].escalated is True
    assert hops[0].extracted_entity == "Authoritative Page Entity"
    assert seen_queries == ["ambiguous query", "details for Authoritative Page Entity"]
