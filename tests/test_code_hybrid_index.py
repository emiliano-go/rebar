"""Tests for HybridCodeIndex (BM25 + Dense Vector + PageRank + incremental sync)."""
from __future__ import annotations

import pathlib

from organ.graph.code_hybrid_index import HybridCodeIndex
from organ.graph.turn_graph import TurnGraph


def test_hybrid_index_incremental_sync_and_pagerank(tmp_path: pathlib.Path) -> None:
    core = tmp_path / "core.py"
    core.write_text(
        'def verify_token(token: str) -> bool:\n    """Validate JWT auth token."""\n    return bool(token)\n',
        encoding="utf-8",
    )
    api = tmp_path / "api.py"
    api.write_text(
        "from core import verify_token\n"
        "def handle_login(tok: str) -> bool:\n    return verify_token(tok)\n"
        "def handle_refresh(tok: str) -> bool:\n    return verify_token(tok)\n",
        encoding="utf-8",
    )

    idx = HybridCodeIndex()
    assert idx.sync_directory(tmp_path) == 2
    # Second sync with no changes must be a no-op (incremental SHA-256)
    assert idx.sync_directory(tmp_path) == 0

    hits = idx.search("validate JWT auth token", top_k=3)
    assert hits
    assert hits[0]["name"] == "verify_token"
    assert hits[0]["citation"].startswith("core.py:")
    # verify_token is called by both handle_login and handle_refresh -> highest PageRank
    assert hits[0]["pagerank"] == 1.0

    # Inject grounded citations into TurnGraph
    g = TurnGraph()
    req_id = g.add("request", {"text": "fix auth token validation"}, move="test")
    nids = idx.inject_into_turn_graph("auth token validation", g, for_=req_id, top_k=2)
    assert len(nids) == 2
    assert g.nodes()[nids[0]]["data"]["citation"].startswith("core.py:")
