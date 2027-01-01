"""Tests for richer UserProfileStore, HabitMiner, and ProactiveEngine."""

from __future__ import annotations

import json
import pathlib

import pytest

from organ.graph import big_loop
from organ.graph.pipelines import PipelineSpec
from organ.graph.proactive import HabitMiner, ProactiveEngine
from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore


def _dummy_moves():
    def _done(part: str, state: big_loop.State):
        return big_loop.Observation(
            ok=True,
            value=f"Prepared: {part.splitlines()[0]}",
            data={"draft": True},
        )

    return [big_loop.Move(name="draft", run=_done)]


def test_user_profile_rich_learning_and_persistence(tmp_path: pathlib.Path):
    p = tmp_path / "profile.jsonl"
    store = UserProfileStore(p)

    store.remember_alias("Lau", "Laura Gomez <finance@acme.com>")
    store.remember_style("client_email", "Formal Spanish, concise bullets")
    store.remember_constraint("currency", "Always use USD unless specified")
    store.record_tool_affinity("invoices", "mcp.sheets.read", 2.0)
    store.record_tool_affinity("invoices", "mcp.gmail.search", 1.0)
    store.learn_from_turn_graph(
        {"topic": "invoices", "tools": ["mcp.sheets.read", "mcp.drive.list"]}
    )

    assert store.top_tools_for_topic("invoices") == [
        "mcp.sheets.read",
        "mcp.gmail.search",
        "mcp.drive.list",
    ]

    # Reload from append-only JSONL and verify persistence
    reloaded = UserProfileStore(p)
    assert reloaded.top_tools_for_topic("invoices")[0] == "mcp.sheets.read"
    assert reloaded.prefs["alias:lau"].kind == "alias"
    assert reloaded.prefs["style:client_email"].kind == "style"
    assert reloaded.prefs["constraint:currency"].weight == 2.0

    # Inject into TurnGraph sorted by weight (constraints first)
    g = TurnGraph()
    req_id = g.add("request", {"text": "Send Q3 invoice to Lau"}, move="user")
    injected = reloaded.inject_into_turn_graph(g, req_id)
    assert len(injected) == 6


def test_habit_miner_detects_recurring_motifs_and_schedule(tmp_path: pathlib.Path):
    log_path = tmp_path / "turn_graphs.jsonl"
    # 3 Monday 09:00 UTC runs of the same 2-tool workflow + 1 one-off
    rows = [
        {
            "prompt": "Check my calendar and unread emails",
            "tools": ["mcp.gcal.list", "mcp.gmail.unread"],
            "timestamp": "2027-01-04T09:05:00Z",  # Monday
        },
        {
            "prompt": "Morning brief: calendar and unread mail",
            "tools": ["mcp.gcal.list", "mcp.gmail.unread"],
            "timestamp": "2027-01-11T09:10:00Z",  # Monday
        },
        {
            "prompt": "What is on my calendar and inbox today?",
            "tools": ["mcp.gcal.list", "mcp.gmail.unread"],
            "timestamp": "2027-01-18T09:00:00Z",  # Monday
        },
        {
            "prompt": "One-off weather check",
            "tools": ["mcp.weather.get"],
            "timestamp": "2027-01-19T14:00:00Z",
        },
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    miner = HabitMiner()
    habits = miner.mine_jsonl(log_path, min_occurrences=3)
    assert len(habits) == 1
    h = habits[0]
    assert h.occurrences == 3
    assert h.tools == ("mcp.gcal.list", "mcp.gmail.unread")
    assert h.inferred_schedule() == "weekly:mon@09:00"

    spec = miner.propose_pipeline(h)
    assert spec.schedule == "weekly:mon@09:00"
    assert spec.tools == ("mcp.gcal.list", "mcp.gmail.unread")
    assert spec.metadata["proactive"] is True


def test_proactive_engine_prefetch_staging_and_approval(tmp_path: pathlib.Path, monkeypatch):
    from types import SimpleNamespace

    profile = UserProfileStore(tmp_path / "profile.jsonl")
    profile.remember_alias("Lau", "finance@acme.com")
    engine = ProactiveEngine(profile)

    seen_calls: list[dict] = []

    def fake_run(request, moves, head=None, txn=None, past=None, **kwargs):
        seen_calls.append({"request": request, "past": past, "kwargs": kwargs})
        return SimpleNamespace(
            status="pass",
            answer=f"Prepared: {request.splitlines()[0]}",
            graph=past if past is not None else TurnGraph(),
        )

    monkeypatch.setattr(big_loop, "run", fake_run)

    records = [
        {"prompt": "Pull invoices and email Lau", "tools": ["mcp.sheets.read", "mcp.gmail.send"]},
        {"prompt": "Pull weekly invoices and email Lau", "tools": ["mcp.sheets.read", "mcp.gmail.send"]},
        {"prompt": "Get invoices and send to Lau", "tools": ["mcp.sheets.read", "mcp.gmail.send"]},
    ]
    proposals = engine.suggest_pipelines(records, min_occurrences=3)
    assert len(proposals) == 1
    spec = proposals[0]

    # Run read-only prefetch: mcp.gmail.send must be withheld and staged
    staged = engine.run_readonly_prefetch(
        spec,
        moves=(),
        write_tools=("mcp.gmail.send",),
    )
    assert staged.status == "pending_approval"
    assert staged.pending_writes == ("mcp.gmail.send",)
    assert staged.metadata["readonly_tools"] == ("mcp.sheets.read",)
    assert "Prepared:" in staged.draft_text
    assert seen_calls[0]["past"] is not None

    # Approve and run full pipeline
    res = engine.approve_staged(staged.action_id, moves=())
    assert staged.status == "approved"
    assert "mcp.gmail.send" in res.mcp_tools

    # Re-approving raises ValueError
    with pytest.raises(ValueError):
        engine.approve_staged(staged.action_id, moves=())

    # Dismissing a suggestion prevents it from reappearing
    engine.dismiss_suggestion(spec.metadata["habit_signature"])
    assert engine.suggest_pipelines(records, min_occurrences=3) == []
