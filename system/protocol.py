"""The engine contract external surfaces depend on.

The API, the MCP server and benches talk to a ToolCtl through this
shape; everything else on the composed class (gates, repair internals,
docs/databases state) is deployment-internal. A different usecase
composes system/ with its own tools/ mixins and must provide the same
shape - mixins_test gates that ToolCtl satisfies it.
"""
from typing import Protocol, runtime_checkable


@runtime_checkable
class ToolEngine(Protocol):
    """One composed deployment: system core x tools mixins."""

    registry: dict   # {"tools": [spec, ...]} loaded/validated specs
    tools: dict      # name -> spec
    user: str
    data: str        # this user's archive directory

    def handle(self, text, files=None, on_event=None):
        """One user turn -> the doorman's result dict."""
        ...

    def register_tool(self, spec):
        """Validate and add a tool spec at runtime."""
        ...

    def unregister_tool(self, name):
        """Remove a runtime-registered tool."""
        ...
