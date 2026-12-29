"""ToolCtl mixin for the safe bash/file DSL (see core_py/safe_bash/).

The mixin stays thin and imports the bridge lazily: a process that never sees
a file request never pays for the engine, and the engine's module names
(``engine``, ``dsl``, ``plan``) never leak into the top-level import space.
"""
import re


class SafeBashMixin:
    def _safe_bash_request(self, text, low=None):
        """A safe-bash/file request, with the same lane guard the engine used."""
        from core_py.handle_core import _shell_shaped, _store_could_hold
        low = (low if low is not None else text).lower().strip()
        fs_cue = bool(re.search(
            r"[/\\]|\b[\w-]+\.[a-z0-9]{1,6}\b|\b(?:file|files|dir|directory|folder|workspace|repo|git|disk|bytes|lines|grep|find|ls|cat|head|tail|wc|pwd|chmod|mkdir|rm|mv|cp|bash|shell)\b",
            low,
        ))
        tool_leads = (not _shell_shaped(text, self.tools.values())
                      and self._declared_shortlist_leader(text))
        if (fs_cue or not _store_could_hold(text, self.tools)) and not tool_leads:
            return self._safe_bash_turn(text, low)
        return None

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
