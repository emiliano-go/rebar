"""Compatibility alias: this module lives in the tools layer
(tools.currency_cmd). Importing this name returns the tools module object
itself, so patches and state stay single-sourced. New code
should import from tools directly.
"""
import sys as _sys
from tools import currency_cmd as _real
_sys.modules[__name__] = _real
