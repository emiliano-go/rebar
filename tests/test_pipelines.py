"""Tests for organ/graph/pipelines.py."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from organ.graph import big_loop
from organ.graph.pipelines import PipelineRegistry, PipelineSpec, run_pipeline
from organ.graph.turn_graph import TurnGraph


def test_from_natural_language():
    spec = PipelineSpec.from_natural_language(
        "Summarize open PRs every morning",
        schedule="0 9 * * *",
        tools=("github.list_prs",),
    )
    assert spec.prompt == "Summarize open PRs every morning"
    assert spec.schedule == "0 9 * * *"
    assert spec.tools == ("github.list_prs",)
    assert spec.source_kind == "natural_language"
    assert spec.name == "summarize_open_prs_every"

    with pytest.raises(ValueError):
        PipelineSpec.from_natural_language("   ")


def test_from_messages_with_node_ids():
    messages = [
        {"id": "n1", "content": "Check CI status"},
        {"node_id": "n2", "text": "Post summary to Slack"},
    ]
    spec = PipelineSpec.from_messages(
        messages,
        schedule="every 1h",
        name="ci_slack",
        tools=("slack.post",),
    )
    assert spec.name == "ci_slack"
    assert spec.prompt == "Check CI status\nPost summary to Slack"
    assert spec.schedule == "every 1h"
    assert spec.source_node_ids == ("n1", "n2")
    assert spec.source_kind == "turn_graph"
    assert spec.tools == ("slack.post",)

    with pytest.raises(ValueError):
        PipelineSpec.from_messages([])


def test_from_messages_with_past_turn_graph():
    past = TurnGraph([
        {"id": "c0", "live": True},
        {"id": "c1", "live": False},
    ])
    spec = PipelineSpec.from_messages(["Run nightly audit"], schedule="0 0 * * *", past=past)
    assert spec.source_node_ids == ("c0",)
    assert spec.prompt == "Run nightly audit"


def test_run_pipeline_executes_big_loop_and_tracks_rollback(monkeypatch):
    called: dict[str, object] = {}
    graph = TurnGraph([{"id": "c0", "live": False, "reverted": True}])

    def fake_run(request, moves, head=None, txn=None, past=None, **kwargs):
        called["request"] = request
        called["moves"] = moves
        called["txn"] = txn
        called["past"] = past
        return SimpleNamespace(status="pass", graph=graph)

    monkeypatch.setattr(big_loop, "run", fake_run)

    spec = PipelineSpec.from_natural_language(
        "Check disk usage",
        schedule="*/15 * * * *",
        tools=("fs.stat",),
    )
    past = TurnGraph()
    res = run_pipeline(spec, moves=(), txn="txn_obj", past=past, mcp_tools=("metrics.emit", "fs.stat"))

    assert called["request"] == "Check disk usage"
    assert called["txn"] == "txn_obj"
    assert called["past"] is past
    assert res.rolled_back is True
    assert res.mcp_tools == ("fs.stat", "metrics.emit")
    assert res.graph is graph


def test_pipeline_registry(monkeypatch):
    graph = TurnGraph()
    monkeypatch.setattr(
        big_loop,
        "run",
        lambda request, moves, **kwargs: SimpleNamespace(status="pass", graph=graph),
    )

    reg = PipelineRegistry()
    spec = PipelineSpec.from_natural_language("Sync docs", name="sync_docs")
    reg.register(spec)

    assert reg.list() == [spec]
    assert reg.get("sync_docs") is spec

    out = reg.run("sync_docs", moves=())
    assert out.result.status == "pass"
    assert out.rolled_back is False

    with pytest.raises(KeyError):
        reg.get("missing")
