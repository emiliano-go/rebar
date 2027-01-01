"""Tests for auditable CodeEngram, long-spec decomposition, and persistence."""

from __future__ import annotations

import json
import pathlib

from organ.graph.code_engram import CodeEngram, decompose_project_spec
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
