"""Tests for organ/graph/browser_mcp.py."""
from __future__ import annotations

from organ.graph.browser_mcp import BrowserMCPAdapter, discover_browser_tools
from organ.graph.turn_graph import TurnGraph


def _sample_schemas() -> list[dict]:
    return [
        {"name": "playwright_navigate", "description": "Navigate to URL", "inputSchema": {"type": "object"}},
        {"name": "browser_click", "description": "Click element", "inputSchema": {"type": "object"}},
        {"name": "browser_fill", "description": "Fill input", "inputSchema": {"type": "object"}},
        {"name": "read_dom", "description": "Read DOM", "inputSchema": {"type": "object"}},
        {"name": "take_screenshot", "description": "Capture screenshot", "inputSchema": {"type": "object"}},
        {"name": "unrelated_tool", "description": "Not a browser tool", "inputSchema": {"type": "object"}},
    ]


def test_discover_browser_tools_from_arbitrary_mcp_schemas() -> None:
    discovered = discover_browser_tools(_sample_schemas())
    assert set(discovered.keys()) == {"navigate", "click", "fill", "read_dom", "screenshot"}
    assert discovered["navigate"]["name"] == "playwright_navigate"
    assert discovered["screenshot"]["name"] == "take_screenshot"


def test_invoke_projects_dom_links_and_forms_with_url_provenance() -> None:
    def fake_call(tool_name: str, args: dict) -> dict:
        assert tool_name == "read_dom"
        return {
            "url": "https://example.com/login",
            "title": "Login",
            "text": "Welcome, please sign in.",
            "links": [{"text": "Forgot password", "href": "/reset"}],
            "form_elements": [{"name": "email", "type": "email"}],
        }

    adapter = BrowserMCPAdapter(_sample_schemas(), call_tool=fake_call)
    graph = TurnGraph()
    req_id = graph.request("Inspect login page")

    node_ids = adapter.invoke("read_dom", {"url": "https://example.com/login"}, graph, for_=req_id)
    assert len(node_ids) == 4  # call + evidence(dom_text) + value(links) + value(form_elements)

    live = adapter.live_browser_nodes(graph)
    assert set(live.keys()) == set(node_ids)
    ev_node = live[node_ids[1]]
    assert ev_node["kind"] == "evidence"
    assert ev_node["data"]["url"] == "https://example.com/login"
    assert ev_node["data"]["text"] == "Welcome, please sign in."

    links_node = live[node_ids[2]]
    assert links_node["kind"] == "value"
    assert links_node["data"]["kind"] == "links"
    assert links_node["data"]["url"] == "https://example.com/login"

    forms_node = live[node_ids[3]]
    assert forms_node["kind"] == "value"
    assert forms_node["data"]["kind"] == "form_elements"
    assert forms_node["data"]["url"] == "https://example.com/login"


def test_respects_turn_graph_revert() -> None:
    def fake_call(tool_name: str, args: dict) -> dict:
        return {
            "url": "https://example.com",
            "text": "Hello",
            "links": [{"text": "Home", "href": "/"}],
        }

    adapter = BrowserMCPAdapter(_sample_schemas(), call_tool=fake_call)
    graph = TurnGraph()
    req_id = graph.request("Read page")
    node_ids = adapter.invoke("read_dom", {}, graph, for_=req_id)

    # Revert the DOM evidence node; its child value node must also disappear from live nodes.
    ev_id = node_ids[1]
    graph.revert(ev_id, reason="stale DOM")

    live = adapter.live_browser_nodes(graph)
    assert ev_id not in live
    assert node_ids[2] not in live
    assert node_ids[0] in live  # call node itself was not reverted
