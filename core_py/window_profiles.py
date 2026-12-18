"""Compatibility shim: the implementation lives in organ.window_profiles.

The serving organ owns the window profiles; the engine core imports this face
so existing callers and tests keep their ``core_py.window_profiles`` name.
"""
from organ import window_profiles as _impl

globals().update({k: v for k, v in vars(_impl).items()
                  if not k.startswith("__")})
