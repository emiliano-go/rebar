"""Episode isolation for BFCL mock APIs.

The official mock classes are long-lived module singletons.  Some official
methods use mutable Python defaults (for example a default list argument),
and a stored tweet object can keep a reference to that default.  Mutating the
stored object then mutates the shared default for later episodes in the same
process.  This module snapshots mutable defaults once, before any episode,
and restores fresh copies before each episode.  It is generic: it walks the
mock API package instead of naming a benchmark method or episode.
"""
from __future__ import annotations

import copy
import importlib
import inspect
import pkgutil
import threading

_LOCK = threading.Lock()
_SNAPSHOT = None


def _iter_mock_functions():
    try:
        pkg = importlib.import_module(
            "bfcl_eval.eval_checker.multi_turn_eval.func_source_code")
    except Exception:
        return
    mods = [pkg]
    for info in pkgutil.iter_modules(getattr(pkg, "__path__", [])):
        try:
            mods.append(importlib.import_module(pkg.__name__ + "." + info.name))
        except Exception:
            continue
    seen = set()
    for mod in mods:
        for _name, obj in vars(mod).items():
            if inspect.isclass(obj):
                members = [obj] + list(vars(obj).values())
            else:
                members = [obj]
            for member in members:
                if inspect.isfunction(member) and id(member) not in seen:
                    seen.add(id(member))
                    yield member


def snapshot_mock_defaults():
    """Record mutable default objects before any episode mutates them."""
    global _SNAPSHOT
    with _LOCK:
        if _SNAPSHOT is not None:
            return _SNAPSHOT
        snap = {}
        for func in _iter_mock_functions():
            defaults = getattr(func, "__defaults__", None)
            if defaults:
                for idx, value in enumerate(defaults):
                    if isinstance(value, (list, dict, set)):
                        snap[(func, "defaults", idx)] = copy.deepcopy(value)
            kw = getattr(func, "__kwdefaults__", None)
            if kw:
                for key, value in kw.items():
                    if isinstance(value, (list, dict, set)):
                        snap[(func, "kw", key)] = copy.deepcopy(value)
        _SNAPSHOT = snap
        return snap


def reset_mock_defaults():
    """Restore every mutable default to a fresh copy of its pre-run value."""
    snap = snapshot_mock_defaults() or {}
    if not snap:
        return 0
    restored = 0
    touched = set()
    for (func, where, key), value in snap.items():
        if where == "defaults":
            defaults = list(func.__defaults__ or ())
            if key < len(defaults):
                defaults[key] = copy.deepcopy(value)
                func.__defaults__ = tuple(defaults)
                restored += 1
        elif where == "kw":
            kw = dict(func.__kwdefaults__ or {})
            if key in kw:
                kw[key] = copy.deepcopy(value)
                func.__kwdefaults__ = kw
                restored += 1
        touched.add(func)
    return restored
