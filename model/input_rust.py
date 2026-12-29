"""The input head on the Rust encoder: the same `scores` and `spans` as the torch model."""
from __future__ import annotations

import numpy as np

from model.rust_encoder import MODELS, Encoder
from organ.graph.understand import MAX_LEN

FOLDER = MODELS / "input_a"


class RustInput(Encoder):
    def __init__(self, folder=FOLDER) -> None:
        super().__init__(folder, MAX_LEN)
        self.tokenizer.enable_truncation(MAX_LEN, strategy="longest_first")

    def _pairs(self, first: list[str], second: list[str]):
        encoded = [self.tokenizer.encode(a, b) for a, b in zip(first, second)]
        return encoded, list(self.states(encoded))

    def scores(self, requests: list[str], options: list[str]) -> np.ndarray:
        _, states = self._pairs(requests, options)
        return np.array([self.layer("match", s.mean(axis=0))[0] for s in states])

    def spans(self, questions: list[str], requests: list[str]):
        """start/end logits over the request's tokens and position 0 ("not said")."""
        encoded, states = self._pairs(questions, requests)
        longest = max(len(e.ids) for e in encoded)
        start = np.full((len(encoded), longest), -1e4, np.float32)
        end = start.copy()
        offsets, sides = [], []
        for row, (enc, state) in enumerate(zip(encoded, states)):
            logits = self.layer("span", state)
            inside = np.array([s == 1 for s in enc.sequence_ids])
            inside[0] = True
            n = len(enc.ids)
            start[row, :n] = np.where(inside, logits[:, 0], -1e4)
            end[row, :n] = np.where(inside, logits[:, 1], -1e4)
            offsets.append(list(enc.offsets) + [(0, 0)] * (longest - n))
            sides.append(enc.sequence_ids)
        return start, end, offsets, sides
