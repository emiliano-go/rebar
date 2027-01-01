"""Tests for auditable CodeEngram, long-spec decomposition, and persistence."""

from __future__ import annotations

import json
import pathlib

from organ.graph.code_engram import CodeEngram, EngramEntry, decompose_project_spec
from organ.graph.turn_graph import TurnGraph


def _seed_fastapi_tree(root: pathlib.Path) -> None:
    (root / "fastapi").mkdir(parents=True, exist_ok=True)
    (root / "fastapi" / "routing.py").write_text(
        '''
def APIRouter(prefix: str = "", tags=None):
    """Create a modular FastAPI router for grouping endpoints."""
    pass

def get(path: str, response_model=None):
    """Register a GET endpoint on the FastAPI app or router."""
    pass

def post(path: str, status_code: int = 201):
    """Register a POST endpoint to create a resource."""
    pass

def HTTPException(status_code: int, detail: str):
    """Raise an HTTP error response such as 404 Not Found."""
    pass

def Depends(dependency):
    """Inject a dependency such as auth or database session."""
    pass
'''
    )
    (root / "pydantic").mkdir(parents=True, exist_ok=True)
    (root / "pydantic" / "main.py").write_text(
        '''
def BaseModel(title: str, author: str, price: float):
    """Define a validated request or response schema."""
    pass
'''
    )


def test_code_engram_bookstore_and_long_spec(tmp_path: pathlib.Path):
    lib_dir = tmp_path / "site-packages"
    _seed_fastapi_tree(lib_dir)
    audit_file = tmp_path / "engram_audit.jsonl"

    engram = CodeEngram(audit_path=audit_file)
    stats = engram.index_directory(lib_dir)
    assert stats["files_scanned"] == 2
    assert stats["symbols_added"] >= 6
    assert stats["peak_mem_mb"] >= 0.0

    # Short prompt: "Make me a fastapi backend for a bookstore"
    g1 = TurnGraph()
    req1 = g1.add("request", {"text": "Make me a fastapi backend for a bookstore"}, move="user")
    res1 = engram.inject_for_spec("Make me a fastapi backend for a bookstore", g1, req_id=req1)
    assert len(res1["units"]) == 1
    assert len(res1["injected_node_ids"]) >= 1

    # Long multi-section spec
    long_spec = "\n\n".join(
        [
            "# Books API\nBuild GET and POST endpoints using APIRouter for listing and creating bookstore items.",
            "# Validation\nUse BaseModel schemas for title, author, and price validation.",
            "# Auth & Errors\nUse Depends for auth session injection and raise HTTPException 404 when a book is missing.",
        ]
    )
    units = decompose_project_spec(long_spec)
    assert len(units) == 3

    g2 = TurnGraph()
    req2 = g2.add("request", {"text": long_spec}, move="user")
    res2 = engram.inject_for_spec(long_spec, g2, req_id=req2)
    assert len(res2["units"]) == 3
    assert len(res2["injected_node_ids"]) >= 4

    # Audit log + JSONL trace verification
    assert len(engram.audit_log) >= 5
    audit_rows = [json.loads(line) for line in audit_file.read_text().splitlines() if line.strip()]
    events = [r["event"] for r in audit_rows]
    assert "index_directory" in events
    assert "query" in events
    assert "inject_for_spec" in events

    # Save and reload persistence
    engram_file = tmp_path / "code_engram.jsonl"
    size_bytes = engram.save(engram_file)
    assert size_bytes > 0
    reloaded = CodeEngram.load(engram_file)
    assert len(reloaded.entries) == len(engram.entries)
    hits = reloaded.query("HTTPException 404 missing book", top_k=3)
    assert hits and hits[0][0].name == "HTTPException"


def test_code_engram_call_graph_1hop_and_2hop():
    engram = CodeEngram()
    source = """
def handle_request(req):
    return validate_order(req)

def validate_order(req):
    return charge_card(req)

def charge_card(req):
    return audit_log(req)

def audit_log(req):
    return req
"""
    added = engram.index_source(source, filename="orders.py")
    assert added == 4

    assert "validate_order" in engram.calls["handle_request"]
    assert "handle_request" in engram.called_by["validate_order"]
    assert "charge_card" in engram.calls["validate_order"]
    assert "validate_order" in engram.called_by["charge_card"]

    # 1-hop from validate_order
    nbr1 = engram.call_graph_neighbors("validate_order", hops=1)
    assert nbr1["calls"] == ["charge_card"]
    assert nbr1["called_by"] == ["handle_request"]

    # 2-hop from handle_request reaches validate_order and charge_card, not audit_log
    nbr2_fwd = engram.call_graph_neighbors("handle_request", hops=2)
    assert nbr2_fwd["calls"] == ["validate_order", "charge_card"]
    assert nbr2_fwd["called_by"] == []

    # 2-hop reverse from audit_log reaches charge_card and validate_order, not handle_request
    nbr2_rev = engram.call_graph_neighbors("audit_log", hops=2)
    assert nbr2_rev["calls"] == []
    assert nbr2_rev["called_by"] == ["charge_card", "validate_order"]


def test_code_engram_call_graph_cycles_and_call_sites():
    engram = CodeEngram()
    cycle_src = """
def ping(n):
    if n > 0:
        return pong(n - 1)
    return 0

def pong(n):
    return ping(n)
"""
    engram.index_source(cycle_src, filename="cycle.py")
    nbr = engram.call_graph_neighbors("ping", hops=2)
    assert nbr["calls"] == ["pong"]
    assert nbr["called_by"] == ["pong"]

    # Also verify _add_entry extracts callees from entry.call_sites
    engram._add_entry(
        EngramEntry(
            entry_id="custom000001",
            language="python",
            kind="fn",
            name="dispatcher",
            signature="dispatcher(x)",
            docstring="",
            file="dispatch.py",
            lineno=1,
            call_sites=("worker_a(x)", "worker_b(x)"),
        )
    )
    assert {"worker_a", "worker_b"} <= engram.calls["dispatcher"]
    assert "dispatcher" in engram.called_by["worker_a"]
    assert "dispatcher" in engram.called_by["worker_b"]


def test_code_engram_inject_call_neighborhood():
    engram = CodeEngram()
    source = """
def entry_point(x):
    return mid_layer(x)

def mid_layer(x):
    return leaf_op(x)

def leaf_op(x):
    return x + 1
"""
    engram.index_source(source, filename="pipeline.py")

    g = TurnGraph()
    req_id = g.add("request", {"text": "inspect mid_layer"}, move="user")
    res = engram.inject_call_neighborhood("mid_layer", g, hops=2, for_=req_id, move="code_engram")

    assert res["symbol"] == "mid_layer"
    assert res["neighbors"] == {"calls": ["leaf_op"], "called_by": ["entry_point"]}
    assert len(res["injected_node_ids"]) == 2

    nodes = g.nodes()
    injected = [nodes[nid] for nid in res["injected_node_ids"]]
    by_name = {n["data"]["name"]: n for n in injected}
    assert set(by_name.keys()) == {"leaf_op", "entry_point"}
    assert by_name["leaf_op"]["kind"] == "evidence"
    assert by_name["leaf_op"]["data"]["subtype"] == "code_engram_call_graph"
    assert by_name["leaf_op"]["data"]["relation"] == "calls"
    assert by_name["leaf_op"]["data"]["anchor_symbol"] == "mid_layer"
    assert by_name["leaf_op"]["for"] == req_id
    assert by_name["entry_point"]["data"]["relation"] == "called_by"
    assert any(ev.event == "inject_call_neighborhood" for ev in engram.audit_log)
