from training.mt_synthesis import (
    APIGenMT,
    FunReasonMT,
    build_api_graph,
    generate_tool_chains,
    verify_row,
)


def functions():
    return [
        {"name": "search", "description": "Find a document",
         "parameters": {"type": "dict",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"]},
         "returns": {"file_name": {"type": "string"}}},
        {"name": "read_file", "description": "Read a file",
         "parameters": {"type": "dict",
                        "properties": {"file_name": {"type": "string"}},
                        "required": ["file_name"]},
         "returns": {"text": {"type": "string"}}},
    ]


def test_api_graph_and_chains_follow_outputs_to_inputs():
    graph = build_api_graph(functions())
    assert graph["search"] == ["read_file"]
    assert ("search", "read_file") in generate_tool_chains(functions())


def test_apigen_generates_verified_interplay_rows():
    rows = APIGenMT(functions(), seed=3).synthesize(count=2, depth=2)
    assert rows and len(rows) == 4
    assert all(verify_row(row)[0] for row in rows)
    assert any("Previous tool result:" in row["query"] for row in rows[1::2])
    assert any(row["calls"] for row in rows)


def test_funreason_generates_dependency_chain_and_verifies():
    rows = FunReasonMT(functions(), seed=5).synthesize(count=2)
    assert rows and len(rows) == 4
    assert all(verify_row(row)[0] for row in rows)
    assert rows[1]["query"].startswith("Previous tool result:")
    names = [row["calls"][0]["name"] for row in rows[:2]]
    assert names == ["search", "read_file"]


def test_rows_carry_state_transition_fields():
    rows = FunReasonMT(functions(), seed=5).synthesize(count=1)
    assert rows and all("state_before" in r and "state_after" in r for r in rows)
    assert all(r["success"] for r in rows)


def test_contrastive_rows_cover_failure_modes():
    from training.mt_synthesis import contrastive_rows

    row = FunReasonMT(functions(), seed=5).synthesize(count=1)[0]
    negs = contrastive_rows(row, functions())
    kinds = {n["negative_kind"] for n in negs}
    assert "wrong_method" in kinds
    assert "missing_argument" in kinds
    assert "extra_call" in kinds
    assert all(n["success"] is False for n in negs)
