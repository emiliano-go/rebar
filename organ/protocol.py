"""Composition contracts between layers (structural, not enforced by
registration): a model the organ can decode with, and a grammar the picker
can step. Implementations: the 150M core and pointer-copy head, and
organ.grammar.Grammar. Anything satisfying these shapes composes with the
decode helpers without modification.
"""
from typing import Protocol, runtime_checkable


@runtime_checkable
class ByteModel(Protocol):
    """One forward over ids -> (logits, bank_reads); optionally a
    stepper with chunk()/byte() for constant-cost decode."""

    def __call__(self, ids, **kw):
        ...


@runtime_checkable
class GrammarLike(Protocol):
    """Byte-level decode constraint: allowed() -> (bytes, termination
    legal), step(byte) -> still alive, accepts() -> a complete proposal
    sits at the current state."""

    def allowed(self):
        ...

    def step(self, b):
        ...

    def accepts(self):
        ...
