"""Compatibility alias: this module lives in the tools layer
(tools.calculator_cmd). Importing this name returns the tools module object
itself, so patches and state stay single-sourced. New code
should import from tools directly.
"""
import sys as _sys
from tools import calculator_cmd as _real
_sys.modules[__name__] = _real
