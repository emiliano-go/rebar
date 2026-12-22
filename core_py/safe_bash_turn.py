"""ToolCtl mixin for the safe bash/file DSL (see core_py/safe_bash/).

The mixin stays thin and imports the bridge lazily: a process that never sees
a file request never pays for the engine, and the engine's module names
(``engine``, ``dsl``, ``plan``) never leak into the top-level import space.
"""


class SafeBashMixin:
    def _safe_bash_turn(self, text, low=None):
        """Handle a safe file/workspace request, or return None to pass."""
        from core_py.safe_bash import bridge
        return bridge.handle(self, text)

    def _safe_bash_host_turn(self, text):
        """Explicit read-only host inspection, or None to pass."""
        from core_py.safe_bash import bridge
        return bridge.handle_host(self, text)

    def _safe_bash_execute(self, pending):
        """Run a bash plan the person just confirmed."""
        from core_py.safe_bash import bridge
        return bridge.execute_pending(self, pending)
