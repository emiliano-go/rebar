"""Load versioned runtime policy with explicit provenance.

Modules in ``organ`` read benchmark-fitted thresholds/weights from
``configs/runtime_policy.json`` (or ``REBAR_RUNTIME_POLICY``) instead of
embedding unexplained constants in code.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT = _ROOT / "configs" / "runtime_policy.json"
_CACHE = {}


def _load(path: str | None = None):
    target = Path(os.environ.get("REBAR_RUNTIME_POLICY") or path or _DEFAULT)
    key = str(target)
    if key not in _CACHE:
        try:
            _CACHE[key] = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _CACHE[key] = {"entries": {}}
    return _CACHE[key]


def section(name: str) -> dict:
    return dict((_load().get("entries") or {}).get(name) or {})


def value(name: str, key: str, default=None):
    return section(name).get(key, default)


def provenance(name: str) -> dict:
    return dict(section(name).get("provenance") or {})
