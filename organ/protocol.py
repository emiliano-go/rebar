"""Composition contracts between layers (structural, not enforced by
registration): a byte model the organ can decode with, and a grammar
the picker can step. Implementations: model.v6.Rebar6 (forward path),
organ.kvcache.SlowStepper (stepped path), organ.grammar.Grammar and
BenchGrammar (pick-time masking). Anything satisfying these shapes
composes with organ.decoder without modification.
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
