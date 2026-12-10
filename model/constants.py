"""Vocabulary constants for the byte-level model, in one place.

The model speaks bytes 0..255 plus one end-of-text symbol. Every decoder,
trainer and probe that needs the boundary imports it from here instead of
restating 256 - a second copy is how a vocab change silently desyncs the
serving side from the trained side.
"""

EOT = 256
