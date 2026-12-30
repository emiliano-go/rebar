"""Core-layer loader for versioned runtime policy."""
from __future__ import annotations

import json
import os
import copy
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT = _ROOT / "configs" / "runtime_policy.json"
_CACHE = {}
PROFILE_ENV = "REBAR_POLICY_PROFILE"
NEUTRAL_PROFILES = frozenset({"", "0", "off", "none", "neutral", "default"})


def _load(path: str | None = None):
    target = Path(os.environ.get("REBAR_RUNTIME_POLICY") or path or _DEFAULT)
    key = str(target)
    if key not in _CACHE:
        try:
            _CACHE[key] = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _CACHE[key] = {"entries": {}}
    return _CACHE[key]


def active_profile() -> str | None:
    raw = str(os.environ.get(PROFILE_ENV) or "").strip().lower()
    return None if raw in NEUTRAL_PROFILES else raw


def _merge(target: dict, override: dict) -> None:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def section(name: str) -> dict:
    data = _load()
    out = copy.deepcopy((data.get("entries") or {}).get(name) or {})
    profile = active_profile()
    if profile:
        profiles = data.get("profiles") or {}
        if profile not in profiles:
            raise ValueError(
                f"unknown {PROFILE_ENV}={profile!r}; available profiles: "
                + ", ".join(sorted(profiles)))
        override = ((profiles[profile].get("entries") or {}).get(name) or {})
        _merge(out, override)
    return out


def provenance(name: str) -> dict:
    return dict(section(name).get("provenance") or {})


def value(name: str, key: str, default=None):
    return section(name).get(key, default)
