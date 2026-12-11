"""Compatibility alias: renamed to carry.py (the old name shadowed
the stdlib `compression` package on Python 3.14 whenever model/
led sys.path, breaking torch imports in one order and v6 in the
other). Importing this name returns the carry module object.
"""
import os as _os
import sys as _sys
_here = _os.path.dirname(_os.path.abspath(__file__))
if _here not in _sys.path:
    _sys.path.insert(0, _here)
import carry as _real
_sys.modules[__name__] = _real
