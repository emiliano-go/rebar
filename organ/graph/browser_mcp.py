"""MCP-only Browser Interface: discovers browser tools from any connected MCP tool schema list
and projects returned DOM text, links, and form elements into `TurnGraph` as live `evidence`/`value`
nodes with URL provenance.

Aligned with the append-only commit and live-node scope invariants in `proofs/RebarWriter.lean`:
reverted nodes (and their descendants) are never returned as live browser evidence/values.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from organ.graph.turn_graph import TurnGraph

BROWSER_ACTIONS: tuple[str, ...] = ("navigate", "click", "fill", "read_dom", "screenshot")

_ACTION_ALIASES: dict[str, tuple[str, ...]] = {
    "navigate": ("navigate", "goto", "open_url", "visit"),
    "click": ("click", "click_element"),
    "fill": ("fill", "type", "input", "set_value"),
    "read_dom": ("read_dom", "get_dom", "dom", "snapshot", "get_page_content", "read_page"),
    "screenshot": ("screenshot", "take_screenshot", "capture_screenshot"),
}


def discover_browser_tools(tool_schemas: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Discover canonical browser actions from an arbitrary MCP tool schema list."""
    discovered: dict[str, dict[str, Any]] = {}
    for schema in tool_schemas:
        name = str(schema.get("name", "")).strip()
        if not name:
            continue
        lower = name.lower()
        for action, aliases in _ACTION_ALIASES.items():
            if action in discovered:
                continue
            if lower in aliases or any(lower.endswith(f"_{alias}") or lower.endswith(f"-{alias}") for alias in aliases):
                discovered[action] = schema
                break
    return discovered


def project_dom_result(
    result: dict[str, Any],
    graph: TurnGraph,
    *,
    url: str = "",
    for_: str = "",
    parents: tuple[str, ...] = (),
    move: str = "browser_mcp",
) -> list[str]:
    """Project a browser MCP tool result (DOM text, links, form elements, screenshot) into `TurnGraph`.

    Returns the list of created node IDs in append order.
    """
    resolved_url = str(result.get("url") or url or "")
    created: list[str] = []

    text = result.get("text") or result.get("dom_text") or result.get("content")
    if text:
        ev_id = graph.add(
            "evidence",
            {
                "source": "browser_mcp",
                "kind": "dom_text",
                "url": resolved_url,
                "title": str(result.get("title", "")),
                "text": str(text),
            },
            move=move,
            for_=for_,
            parents=parents,
        )
        created.append(ev_id)

    links = result.get("links")
    if links:
        link_parents = (created[0],) if created else parents
        val_id = graph.add(
            "value",
            {
                "source": "browser_mcp",
                "kind": "links",
                "url": resolved_url,
                "links": list(links),
            },
            move=move,
            for_=for_,
            parents=link_parents,
        )
        created.append(val_id)

    form_elements = result.get("form_elements") or result.get("forms")
    if form_elements:
        form_parents = (created[0],) if created else parents
        val_id = graph.add(
            "value",
            {
                "source": "browser_mcp",
                "kind": "form_elements",
                "url": resolved_url,
                "form_elements": list(form_elements),
            },
            move=move,
            for_=for_,
            parents=form_parents,
        )
        created.append(val_id)

    screenshot = result.get("screenshot") or result.get("image")
    if screenshot:
        ev_id = graph.add(
            "evidence",
            {
                "source": "browser_mcp",
                "kind": "screenshot",
                "url": resolved_url,
                "screenshot": screenshot,
            },
            move=move,
            for_=for_,
            parents=parents,
        )
        created.append(ev_id)

    return created


class BrowserMCPAdapter:
    """MCP-only browser adapter that discovers tools from connected MCP schemas and projects
    results into `TurnGraph` while respecting `TurnGraph.revert()`.
    """

    def __init__(
        self,
        tool_schemas: list[dict[str, Any]],
        call_tool: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self._tools = discover_browser_tools(tool_schemas)
        self._call_tool = call_tool

    @property
    def available_actions(self) -> tuple[str, ...]:
        return tuple(a for a in BROWSER_ACTIONS if a in self._tools)

    def tool_name(self, action: str) -> str | None:
        schema = self._tools.get(action)
        return str(schema["name"]) if schema else None

    def invoke(
        self,
        action: str,
        arguments: dict[str, Any],
        graph: TurnGraph,
        *,
        for_: str = "",
        move: str = "browser_mcp",
    ) -> list[str]:
        """Invoke a discovered browser MCP tool and project its output into `TurnGraph`."""
        tool_name = self.tool_name(action)
        if tool_name is None:
            miss_id = graph.add(
                "miss",
                {"source": "browser_mcp", "action": action, "error": "tool_not_discovered"},
                move=move,
                for_=for_,
            )
            return [miss_id]
        if self._call_tool is None:
            raise RuntimeError("No MCP call_tool handler configured")

        call_id = graph.add(
            "call",
            {"source": "browser_mcp", "action": action, "tool": tool_name, "arguments": dict(arguments)},
            move=move,
            for_=for_,
        )
        result = self._call_tool(tool_name, arguments)
        projected = project_dom_result(
            result,
            graph,
            url=str(arguments.get("url", "")),
            for_=for_,
            parents=(call_id,),
            move=move,
        )
        return [call_id, *projected]

    @staticmethod
    def live_browser_nodes(graph: TurnGraph) -> dict[str, dict[str, Any]]:
        """Return only live `TurnGraph` nodes projected by `browser_mcp` (reverted nodes excluded)."""
        return {
            nid: node
            for nid, node in graph.nodes(live_only=True).items()
            if node.get("data", {}).get("source") == "browser_mcp"
        }
