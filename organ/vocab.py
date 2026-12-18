"""Byte-vocabulary anchors the organ shares with the model.

The model owns the vocabulary (`model/constants.py`): 256 raw bytes plus one
end-of-text symbol. The organ reads it from there rather than restating the
number, because a second copy is how the serving side silently desyncs from
the trained side when the vocabulary changes.

`TOOL_PREFIX` is the prompt suffix the organ appends after a request; it is
kept here beside EOT so a renderer and a router cannot disagree about it.
"""
import os
import sys

_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)

from arms import SHIPPED_INTENT_CKPT  # noqa: E402  (model/arms.py)
from constants import EOT  # noqa: E402  (model/constants.py, path set above)

TOOL_PREFIX = b"\ntool> "

__all__ = ["EOT", "SHIPPED_INTENT_CKPT", "TOOL_PREFIX"]
