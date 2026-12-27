"""Typed errors for the graph layer."""


class GraphError(ValueError):
    """Base error. `reason` is a short snake_case code, `message` is for people."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


class ContractError(GraphError):
    """A plan, node or observation violates its contract."""


class SchemaError(GraphError):
    """A tool schema is unsupported or a value does not match it."""


class StoreError(GraphError):
    """An evidence store operation was rejected."""


class ReplayMiss(GraphError):
    """A replay has no recorded answer. The one error an organ call may let escape."""
