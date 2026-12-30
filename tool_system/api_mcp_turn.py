"""Whether this user's settings configure MCP servers of their own, and the tool client itself."""
import os

import mcp_client  # noqa: F401  (re-exported: the HTTP routes read the profiles from here)

MCP_TOOLS = os.environ.get("REBAR_MCP_TOOLS", "").strip().lower() in (
    "1", "true", "on", "yes")


def mcp_host_configured(controller):
    """True when this user's settings configure MCP host servers."""
    servers = (controller._settings_load() or {}).get("mcp_servers")
    return isinstance(servers, list) and bool(servers)


def mcp_can_own_turn(controller):
    """True when the user's own MCP servers have tools to offer."""
    return bool(MCP_TOOLS and mcp_host_configured(controller))
