"""Compatibility alias: this module moved to the system layer
(system.registry_api). Importing this name returns the system module object
itself, so patches and state stay single-sourced. New code
should import from system directly.
"""
import sys as _sys
from core_py import registry_api as _real
_sys.modules[__name__] = _real
