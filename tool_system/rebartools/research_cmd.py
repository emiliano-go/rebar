"""Compatibility alias: this module moved to the tools layer
(tools.research_cmd). Importing this name returns the tools module object
itself, so patches and state stay single-sourced. New code
should import from tools directly.
"""
import sys as _sys
from tools import research_cmd as _real
_sys.modules[__name__] = _real
