"""Shared E5-small backbone registry.

Consolidates the 6 separate 33.4M E5-small encoder copies (~650 MB RAM saved)
into a single `SharedE5Backbone` singleton that loads `models/rust/embedder`
once via `model.rust_encoder.Encoder`, caches per-turn hidden states (LRU),
and lets any head (`assistant_intent`, `call`, `input_a`, `operations`,
`next_step`, `memory_gate`, etc.) register and run its linear/MLP head over
the single shared backbone without loading a second ONNX session.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import threading
from typing import Any, Callable

import numpy as np

from model.rust_encoder import MODELS, Encoder

DEFAULT_HEADS: tuple[str, ...] = (
    "assistant_intent",
    "call",
    "input_a",
    "operations",
    "next_step",
    "memory_gate",
)


def _apply_linear_or_mlp(x: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Run a linear or 2-layer MLP head in numpy over pooled or token hidden states."""
    if "weight" in weights:
        out = x @ weights["weight"].T
        if "bias" in weights:
            out = out + weights["bias"]
        return out
    if "w1" in weights and "w2" in weights:
        h = x @ weights["w1"].T
        if "b1" in weights:
            h = h + weights["b1"]
        h = np.maximum(h, 0.0)
        out = h @ weights["w2"].T
        if "b2" in weights:
            out = out + weights["b2"]
        return out
    raise ValueError(f"Unsupported head weight keys: {sorted(weights.keys())}")


class SharedE5Backbone:
    """Process-wide singleton holding one E5-small Encoder and an LRU hidden-state cache."""

    _instance: SharedE5Backbone | None = None
    _instance_lock = threading.Lock()

    def __init__(
        self,
        folder: Path | None = None,
        max_length: int = 256,
        cache_size: int = 256,
        encoder: Encoder | None = None,
    ) -> None:
        self._folder = Path(folder) if folder is not None else MODELS / "embedder"
        self._max_length = max_length
        self._cache_size = max(1, int(cache_size))
        self._lock = threading.Lock()
        self._encoder: Encoder | None = encoder
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._heads: dict[str, Callable[[np.ndarray], Any]] = {}
        self._hits = 0
        self._misses = 0

    @classmethod
    def instance(
        cls,
        folder: Path | None = None,
        max_length: int = 256,
        cache_size: int = 256,
        encoder: Encoder | None = None,
    ) -> SharedE5Backbone:
        """Return the process-wide SharedE5Backbone singleton."""
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls(
                    folder=folder,
                    max_length=max_length,
                    cache_size=cache_size,
                    encoder=encoder,
                )
            return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton (intended for tests)."""
        with cls._instance_lock:
            cls._instance = None

    @property
    def encoder(self) -> Encoder:
        """Lazily load the single Encoder instance for `models/rust/embedder`."""
        with self._lock:
            if self._encoder is None:
                enc = Encoder(self._folder, max_length=self._max_length)
                enc.tokenizer.enable_truncation(self._max_length)
                self._encoder = enc
            return self._encoder

    def hidden_states(self, text: str, *, use_cache: bool = True) -> np.ndarray:
        """Return `[tokens, width]` float32 hidden states for `text`, using the LRU cache."""
        if use_cache:
            with self._lock:
                cached = self._cache.get(text)
                if cached is not None:
                    self._cache.move_to_end(text)
                    self._hits += 1
                    return cached

        enc = self.encoder
        encoded = enc.tokenizer.encode(text)
        state = enc.states([encoded])[0]

        if use_cache:
            with self._lock:
                self._misses += 1
                self._cache[text] = state
                self._cache.move_to_end(text)
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return state

    def register_head(
        self,
        name: str,
        head: Callable[[np.ndarray], Any] | dict[str, np.ndarray],
    ) -> None:
        """Register a linear/MLP head (callable or weight dict) under `name`."""
        if callable(head):
            fn = head
        elif isinstance(head, dict):
            weights = head
            fn = lambda states, w=weights: _apply_linear_or_mlp(states.mean(axis=0), w)
        else:
            raise TypeError(f"head must be callable or dict of numpy arrays, got {type(head)!r}")
        with self._lock:
            self._heads[name] = fn

    def registered_heads(self) -> tuple[str, ...]:
        """Return the names of all currently registered heads."""
        with self._lock:
            return tuple(self._heads.keys())

    def run_head(self, name: str, text: str, *, use_cache: bool = True) -> Any:
        """Run registered head `name` on `text` over the shared backbone."""
        with self._lock:
            fn = self._heads.get(name)
        if fn is None:
            raise KeyError(f"Head {name!r} is not registered")
        states = self.hidden_states(text, use_cache=use_cache)
        return fn(states)

    def clear_cache(self) -> None:
        """Clear the LRU hidden-state cache and reset hit/miss counters."""
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0

    def cache_info(self) -> dict[str, int]:
        """Return cache statistics: hits, misses, size, maxsize."""
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "size": len(self._cache),
                "maxsize": self._cache_size,
            }


def get_shared_e5() -> SharedE5Backbone:
    """Convenience accessor for the SharedE5Backbone singleton."""
    return SharedE5Backbone.instance()
