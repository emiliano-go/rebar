"""End-to-end tests for CodeOrgan, Python Sandbox Tool, and Safe-Bash TurnGraph Projector."""
from __future__ import annotations

from organ.graph.bash_projector import project_safe_bash
from organ.graph.code_organ import CodeOrgan
from organ.graph.python_sandbox import run_python_sandbox
from organ.graph.turn_graph import TurnGraph


def test_code_organ_ast_8gram_and_vector_search() -> None:
    graph = TurnGraph()
    req_id = graph.request("index python functions")
    organ = CodeOrgan()
    src = '''
def compute_invoice_total(unit_price, quantity, tax_rate):
    """Calculate total invoice amount including tax."""
    return unit_price * quantity * (1 + tax_rate)

def format_greeting(user_name):
    """Return a friendly greeting for the user."""
    return f"Hello, {user_name}"
'''
    nids = organ.project_source(src, graph, filename="billing.py", for_=req_id)
    assert len(nids) == 2

    nodes = graph.nodes()
    inv_node = nodes[nids[0]]
    assert inv_node["kind"] == "evidence"
    assert inv_node["data"]["name"] == "compute_invoice_total"
    assert inv_node["data"]["params"][0]["takes"] == "takes(pos=0)"
    assert inv_node["data"]["params"][2]["takes"] == "takes(pos=2)"
    assert "takes(pos=1)" in inv_node["data"]["role_tokens"]

    # 8-gram symbol index lookup
    ngram_hits = organ.search_8grams("compute_invoice_total")
    assert nids[0] in ngram_hits

    # Docstring/signature vector search
    vec_hits = organ.search_vectors("invoice tax amount")
    assert vec_hits and vec_hits[0][0] == nids[0]


def test_python_sandbox_success_no_network_and_timeout() -> None:
    graph = TurnGraph()
    req_id = graph.request("run python snippet")

    # 1. Successful execution -> evidence/value
    nid_ok, res_ok = run_python_sandbox("print(2 + 3)", graph, for_=req_id, as_value=True)
    assert res_ok["status"] == "done"
    assert res_ok["stdout"].strip() == "5"
    assert graph.nodes()[nid_ok]["kind"] == "value"

    # 2. Network blocked -> miss/error
    nid_net, res_net = run_python_sandbox(
        "import socket; socket.socket()", graph, for_=req_id
    )
    assert res_net["status"] == "error"
    assert "network_disabled" in res_net["error"]
    assert graph.nodes()[nid_net]["kind"] == "miss"

    # 3. Time-capped (2s default, tested with 0.2s) -> miss/error
    nid_to, res_to = run_python_sandbox(
        "import time; time.sleep(2.0)", graph, timeout=0.2, for_=req_id
    )
    assert res_to["status"] == "error"
    assert "timeout_after_0.2s" in res_to["error"]
    assert graph.nodes()[nid_to]["kind"] == "miss"


def test_safe_bash_projector_whitelisted_and_rejected() -> None:
    graph = TurnGraph()
    req_id = graph.request("inspect workspace files")

    nid_ok, res_ok = project_safe_bash(
        "rg -n TurnGraph organ/graph/turn_graph.py", graph, for_=req_id
    )
    assert res_ok["status"] == "done"
    assert res_ok["mode"] == "BASH"
    assert res_ok["command"] == "rg"
    assert res_ok["flags"] == ["-n"]
    assert "organ/graph/turn_graph.py" in res_ok["paths"]
    assert graph.nodes()[nid_ok]["kind"] == "call"

    nid_bad, res_bad = project_safe_bash("rm -rf /", graph, for_=req_id)
    assert res_bad["status"] == "error"
    assert res_bad["error"] == "command_not_whitelisted"
    assert graph.nodes()[nid_bad]["kind"] == "miss"
