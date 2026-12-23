"""Vocabulary anchors the organ shares with the model.

The vocabulary boundary is 256 raw bytes plus one end-of-text symbol. It is
defined here, once, because a second copy is how the serving side silently
desyncs from the trained side when the vocabulary changes.

`TOOL_PREFIX` is the prompt suffix the organ appends after a request; it is
kept here beside EOT so a renderer and a router cannot disagree about it.
"""

EOT = 256

TOOL_PREFIX = b"\ntool> "

__all__ = ["EOT", "TOOL_PREFIX"]
