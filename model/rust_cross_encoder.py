"""BERT cross-encoder with one output (pooler, tanh, classifier) on the Rust encoder."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from model.rust_encoder import Encoder


class CrossEncoder(Encoder):
    """logits(first, seconds): one logit per second text, paired with `first`.

    `strategy` is the tokenizer truncation the torch call used: "longest_first" for
    tokenizer(a, b, truncation=True), "only_second" for ms-marco rankers.
    """

    def __init__(self, folder: Path, max_length: int = 384, strategy: str = "only_second") -> None:
        super().__init__(folder, max_length)
        self.tokenizer.enable_truncation(max_length, strategy=strategy)

    def logits(self, first: str, seconds: list[str]) -> list[float]:
        encoded = [self.tokenizer.encode(first, t) for t in seconds]
        return [float(self.layer("classifier", np.tanh(self.layer("pooler", state[0])))[0])
                for state in self.states(encoded)]
