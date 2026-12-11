"""Compatibility shim: this module moved to the organ layer
(organ/). Re-exported here so existing imports keep working;
new code should import from organ directly. Functions keep
their defining module globals, so state stays single-sourced
in the organ module.
"""
import os as _os
import sys as _sys
_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import organ.grammar as _real
globals().update(
    {k: v for k, v in _real.__dict__.items() if not k.startswith('__')})
from organ.decoder import battery_templates  # noqa: F401  (relocated with the decoder)
