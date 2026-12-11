"""Document consumer organ: question classification, span answers and
ingest, composed over the base model and lexical index. Moved out of
model/ (it is application logic, not architecture); model/consumer_*.py
and model/ingest.py remain as re-export shims.
"""
import os as _os
import sys as _sys

_here = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.dirname(_os.path.dirname(_here))
for _p in (_here, _os.path.join(_root, "model")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from .consumer_extract import *  # noqa: F401,F403
from .consumer_extract import answer  # noqa: F401
