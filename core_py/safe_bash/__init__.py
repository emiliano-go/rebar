"""The restricted file/workspace DSL, wired into the product path.

``engine``/``dsl``/``plan`` are the verified implementation from
``research/testing/security/bash-engine``; ``bridge`` is the product glue
that resolves a workspace, applies the two-tier policy and renders results.
"""
from core_py.safe_bash.bridge import execute_pending, handle
from core_py.safe_bash.policy import enabled

__all__ = ["enabled", "execute_pending", "handle"]
