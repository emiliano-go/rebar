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
