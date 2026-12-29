"""Versioned runtime policy with explicit provenance, on the loader in `core_py.policy_config`.

Modules in ``organ`` read benchmark-fitted thresholds/weights from
``configs/runtime_policy.json`` (or ``REBAR_RUNTIME_POLICY``) instead of
embedding unexplained constants in code.
"""
from __future__ import annotations

from core_py.policy_config import section, value  # noqa: F401


def provenance(name: str) -> dict:
    return dict(section(name).get("provenance") or {})
