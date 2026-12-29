"""Central gateway for serving-side organ access (no package side effects)."""
from __future__ import annotations

import importlib


def resolve(module: str, name: str | None = None):
    mod = importlib.import_module(module)
    if name is None:
        return mod
    try:
        return getattr(mod, name)
    except AttributeError:
        return importlib.import_module(module + "." + name)
