"""Tests for model.shared_e5.SharedE5Backbone."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from model.shared_e5 import DEFAULT_HEADS, SharedE5Backbone, get_shared_e5


class _FakeTokenizer:
    def __init__(self) -> None:
        self.truncation: int | None = None

    def enable_truncation(self, max_length: int) -> None:
        self.truncation = max_length

    def encode(self, text: str):
        tokens = text.split() or ["<empty>"]
        return type("Enc", (), {"ids": [i + 1 for i in range(len(tokens))]})()


class _FakeEncoder:
    created_count = 0

    def __init__(self, folder: Path, max_length: int = 256) -> None:
        type(self).created_count += 1
        self.folder = Path(folder)
        self.max_length = max_length
        self.width = 8
        self.tokenizer = _FakeTokenizer()
        self.states_calls = 0

    def states(self, encoded):
        self.states_calls += 1
        out = []
        for enc in encoded:
            n = len(enc.ids)
            rng = np.random.default_rng(sum(enc.ids))
            out.append(rng.standard_normal((n, self.width), dtype=np.float32))
        return out


@pytest.fixture(autouse=True)
def _reset_singleton():
    SharedE5Backbone.reset()
    _FakeEncoder.created_count = 0
    yield
    SharedE5Backbone.reset()


def test_single_encoder_instance_across_all_heads():
    with patch("model.shared_e5.Encoder", _FakeEncoder):
        backbone = SharedE5Backbone.instance(cache_size=16)
        assert get_shared_e5() is backbone

        for idx, name in enumerate(DEFAULT_HEADS):
            w = np.full((2, 8), float(idx + 1), dtype=np.float32)
            b = np.zeros(2, dtype=np.float32)
            backbone.register_head(name, {"weight": w, "bias": b})

        for name in DEFAULT_HEADS:
            out = backbone.run_head(name, "book a flight tomorrow")
            assert out.shape == (2,)

        assert _FakeEncoder.created_count == 1
        assert backbone.encoder.states_calls == 1
        assert backbone.cache_info()["hits"] == len(DEFAULT_HEADS) - 1
        assert backbone.cache_info()["misses"] == 1


def test_cached_hidden_states_match_uncached():
    with patch("model.shared_e5.Encoder", _FakeEncoder):
        backbone = SharedE5Backbone.instance(cache_size=4)
        text = "transfer 50 dollars to alice"

        uncached = backbone.hidden_states(text, use_cache=False)
        cached_first = backbone.hidden_states(text, use_cache=True)
        cached_second = backbone.hidden_states(text, use_cache=True)

        np.testing.assert_array_equal(cached_first, uncached)
        np.testing.assert_array_equal(cached_second, uncached)
        assert backbone.encoder.states_calls == 2
        assert backbone.cache_info()["hits"] == 1
        assert backbone.cache_info()["misses"] == 1


def test_lru_eviction_and_mlp_head():
    with patch("model.shared_e5.Encoder", _FakeEncoder):
        backbone = SharedE5Backbone.instance(cache_size=2)
        backbone.hidden_states("turn one")
        backbone.hidden_states("turn two")
        backbone.hidden_states("turn three")

        info = backbone.cache_info()
        assert info["size"] == 2
        assert info["maxsize"] == 2

        w1 = np.ones((4, 8), dtype=np.float32)
        b1 = np.zeros(4, dtype=np.float32)
        w2 = np.ones((3, 4), dtype=np.float32)
        b2 = np.full(3, 0.5, dtype=np.float32)
        backbone.register_head("operations", {"w1": w1, "b1": b1, "w2": w2, "b2": b2})

        res = backbone.run_head("operations", "turn three")
        assert res.shape == (3,)
