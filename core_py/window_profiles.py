"""Compatibility shim: the implementation lives in organ.window_profiles.

The serving organ owns the window profiles; the engine core imports this face
so existing callers and tests keep their ``core_py.window_profiles`` name.
"""
_impl = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'window_profiles')

globals().update({k: v for k, v in vars(_impl).items()
                  if not k.startswith("__")})
