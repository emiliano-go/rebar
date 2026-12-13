"""Compatibility alias: this module moved to the organ layer
(organ/). Importing this name returns the organ module object
itself, so patches and state stay single-sourced. New code
should import from organ directly.
"""
import os as _os
import sys as _sys
_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import organ.decoder as _real
from core_py.rebar_window import configured as _configured_window
_real.window_provider = lambda default: _configured_window(default=default)
_sys.modules[__name__] = _real
