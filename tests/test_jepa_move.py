"""Tests for tool_system/loop_moves/jepa_move.py."""
from __future__ import annotations

import pathlib

import torch

from organ.graph.big_loop import State
from organ.graph.jepa_organs import LOOP_MOVES, SharedJEPAOrgans
from organ.graph.jepa_writer import project_turn_graph
from organ.graph.user_profile import UserProfileStore
from tool_system.loop_moves.jepa_move import build_jepa_move, record_user_correction


def test_jepa_move_injects_profile_and_scores_graph(tmp_path: pathlib.Path) -> None:
    store = UserProfileStore(tmp_path / "profile.jsonl")
    store.remember("tone", "concise")
    store.remember("format", "bullet_points")

    organs = SharedJEPAOrgans()
    move = build_jepa_move(organs=organs, profile_store=store, ready_threshold=0.5)
    state = State(request="summarize notes", parts=["summarize notes"])
    state.graph.add("request", {"surface": "summarize notes"}, move="user")

    obs = move.run("summarize notes", state)

    assert obs.status in ("done", "missing")
    assert obs.data["jepa_move"] in LOOP_MOVES
    assert isinstance(obs.data["jepa_ready"], bool)
    assert obs.data["jepa_ready"] is (obs.status == "done")
    # Profile nodes were injected into state.graph
    profile_nodes = [
        n for n in state.graph.nodes().values()
        if n.get("data", {}).get("subtype") == "profile"
    ]
    assert len(profile_nodes) == 2


def test_jepa_move_ready_threshold_controls_status() -> None:
    organs = SharedJEPAOrgans()
    state = State(request="check status", parts=["check status"])
    state.graph.add("request", {"surface": "check status"}, move="user")

    obs_done = build_jepa_move(organs=organs, ready_threshold=-1e6).run("check status", state)
    assert obs_done.status == "done"
    assert obs_done.data["jepa_ready"] is True

    obs_missing = build_jepa_move(organs=organs, ready_threshold=1e6).run("check status", state)
    assert obs_missing.status == "missing"
    assert obs_missing.data["jepa_ready"] is False


def test_record_user_correction_adapts_head_and_saves_delta(tmp_path: pathlib.Path) -> None:
    organs = SharedJEPAOrgans()
    state = State(request="find docs", parts=["find docs"])
    state.graph.add("request", {"surface": "find docs"}, move="user")
    delta_path = tmp_path / "user_head_delta.pt"

    encoder_before = [p.detach().clone() for p in organs.encoder.parameters()]
    elapsed_ms = record_user_correction(
        organs=organs,
        graph=state.known,
        correct_move="docs",
        head_delta_path=delta_path,
        lr=0.2,
        steps=20,
    )

    assert elapsed_ms >= 0.0
    assert delta_path.exists()
    assert delta_path.stat().st_size < 30_000

    # Backbone remains frozen
    for before, after in zip(encoder_before, organs.encoder.parameters()):
        assert torch.equal(before, after)

    # Adapted head predicts the corrected move
    with torch.no_grad():
        logits = organs.score_loop(project_turn_graph(state.known))["move_logits"]
    assert LOOP_MOVES[int(torch.argmax(logits).item())] == "docs"
