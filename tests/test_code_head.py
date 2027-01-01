"""Tests for organ.graph.code_head."""
from __future__ import annotations

import time

import torch

from organ.graph.code_head import CODE_ACTIONS, CodeHead, NON_LIVE_MASK_VALUE
from organ.graph.jepa_organs import SharedJEPAOrgans
from organ.graph.jepa_writer import project_turn_graph
from organ.graph.turn_graph import TurnGraph


def test_code_head_param_count():
    head = CodeHead()
    n_params = sum(p.numel() for p in head.parameters())
    assert n_params < 200_000
    assert n_params < 500_000


def test_code_head_cpu_latency():
    head = CodeHead().eval()
    z = torch.randn(32, 384)
    mask = torch.ones(32, dtype=torch.bool)
    with torch.no_grad():
        head(z, mask)  # warmup
        t0 = time.perf_counter()
        for _ in range(20):
            action_logits, symbol_logits = head(z, mask)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    assert action_logits.shape == (len(CODE_ACTIONS),)
    assert symbol_logits.shape == (32,)
    assert elapsed_ms < 10.0


def test_code_head_reverted_node_masking():
    graph = TurnGraph()
    req = graph.request("fix bug in parser", move="input")
    live_ev = graph.add("evidence", {"subtype": "symbol", "surface": "parse_expr"}, move="code", for_=req)
    reverted_ev = graph.add("evidence", {"subtype": "symbol", "surface": "old_helper"}, move="code", for_=req)
    graph.revert(reverted_ev, reason="obsolete symbol")

    pg = project_turn_graph(graph, device="cpu")
    reverted_idx = pg.node_ids.index(reverted_ev)
    live_idx = pg.node_ids.index(live_ev)
    assert not bool(pg.live_mask[reverted_idx])
    assert bool(pg.live_mask[live_idx])

    organs = SharedJEPAOrgans().eval()
    head = CodeHead().eval()
    with torch.no_grad():
        z = organs.encoder(pg)
        _, symbol_logits = head(z, pg.live_mask)

    assert symbol_logits[reverted_idx].item() == NON_LIVE_MASK_VALUE
    assert symbol_logits[live_idx].item() != NON_LIVE_MASK_VALUE


def test_predict_code_step_commits_to_turn_graph():
    graph = TurnGraph()
    req = graph.request("add unit test for router", move="input")
    graph.add("evidence", {"subtype": "symbol", "surface": "route_request"}, move="code", for_=req)

    organs = SharedJEPAOrgans().eval()
    head = CodeHead().eval()
    result = head.predict_code_step(organs, graph, for_=req, move="code_head")

    assert result["action"] in CODE_ACTIONS
    assert 0 <= result["target_node_idx"] < len(graph.nodes(live_only=False))
    assert isinstance(result["confidence_margin"], float)

    nodes = graph.nodes(live_only=True)
    assert result["node_id"] in nodes
    committed = nodes[result["node_id"]]
    assert committed["kind"] == "evidence"
    assert committed["for"] == req
    assert committed["data"]["subtype"] == "code_head_plan"
    assert committed["data"]["action"] == result["action"]
