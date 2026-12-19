"""Adapters: the seam where fused organ fields become decoder memory rows.

A :class:`FusedContext` says *what* the organ computed. An adapter says *how*
that becomes residual vectors the decoder can add at the field's position
(``decoder-rs/src/fusion.rs``). The interface is deliberately the learned
seam: the deterministic adapters below need no weights, and a checkpoint-backed
one registers under a name and is selected by environment, so training a
projection later does not change the decode path or the Rust ABI.

    register(adapter)              add an adapter by name
    get(name=None)                 REBAR_FUSION_ADAPTER, else "hash"
    rows_for(ctx, dim, name=None)   (rows, adapter name) or (None, reason)

The hash adapter is deterministic across processes (BLAKE2b, never Python's
salted ``hash``): the same fields and width produce the same rows on every
run, which is what makes the fused arm reproducible and the zero-gain arm
exactly the baseline. Row scale is ``REBAR_FUSION_GAIN`` (default 0.5) divided
by ``sqrt(dim)``, so a wider residual does not make the injection louder.
"""
from __future__ import annotations

import hashlib
import math
import os

ENV = "REBAR_FUSION_ADAPTER"
CKPT_ENV = "REBAR_FUSION_ADAPTER_CKPT"
GAIN_ENV = "REBAR_FUSION_GAIN"
DEFAULT_GAIN = 0.5
#: Width of the hashed feature vector a learned projection consumes.
FEATURES = 64


def gain():
    raw = os.environ.get(GAIN_ENV)
    try:
        value = float(raw) if raw not in (None, "") else DEFAULT_GAIN
    except (TypeError, ValueError):
        return DEFAULT_GAIN
    return value if math.isfinite(value) else DEFAULT_GAIN


def identity():
    """What a fused decode's cache entry depends on besides the fields.

    The adapter name, the row gain and - for a checkpoint-backed adapter -
    the checkpoint file's identity (path, mtime, size). Without this a decode
    cached under one gain or one trained projection is served after either
    changed, which is a stale answer, not a cache hit.
    """
    adapter = get()
    parts = [adapter.name, "%.6g" % gain()]
    path = str(getattr(adapter, "path", "") or "")
    if path:
        try:
            stat = os.stat(path)
            parts.extend([os.path.abspath(path), str(stat.st_mtime_ns),
                          str(stat.st_size)])
        except OSError:
            parts.append(os.path.abspath(path))
    return tuple(parts)


def _seed(field):
    """One stable 64-bit seed for a field's identity and content."""
    raw = "\x00".join((str(field.kind), str(field.name), str(field.value),
                      str(field.source_id))).encode("utf-8", "replace")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(),
                          "little")


def _unit(seed, index):
    """A deterministic value in [-1, 1) for one (field, coordinate)."""
    raw = hashlib.blake2b(("%d:%d" % (seed, index)).encode("ascii"),
                         digest_size=8).digest()
    return (int.from_bytes(raw, "little") / float(1 << 64)) * 2.0 - 1.0


class FusionAdapter:
    """Encode fused fields as one residual row per field.

    Subclasses implement :meth:`encode`; the default is the learned seam's
    no-op, so an adapter that cannot produce rows never pretends it did.
    """

    name = "base"

    def encode(self, ctx, dim, decoder=None):
        """Return one ``dim``-float row per field, or None to fall back."""
        return None


class ZeroAdapter(FusionAdapter):
    """Rows of zeros: the injection is a no-op, kept for measurement."""

    name = "zero"

    def encode(self, ctx, dim, decoder=None):
        return [[0.0] * int(dim) for _ in (ctx.fields if ctx else ())]


class HashAdapter(FusionAdapter):
    """Signed-hash projection of every field: deterministic, weightless."""

    name = "hash"

    def encode(self, ctx, dim, decoder=None):
        dim = int(dim)
        if not ctx or not ctx.fields or dim <= 0:
            return None
        scale = gain() / math.sqrt(dim)
        rows = []
        for f in ctx.fields:
            seed = _seed(f)
            rows.append([_unit(seed, j) * scale for j in range(dim)])
        return rows


class LearnedAdapter(FusionAdapter):
    """A learned ``(FEATURES, dim)`` projection over hashed field features.

    The checkpoint is an ``.npz`` with a ``proj`` matrix (numpy only, never
    torch: serving stays Rust-only). Without the checkpoint the adapter
    reports no rows and the caller falls back to the baseline decode.
    """

    name = "learned"

    def __init__(self, path=None):
        self.path = path or os.environ.get(CKPT_ENV, "")
        self._proj = None

    def _load(self):
        if self._proj is not None:
            return self._proj
        if not self.path or not os.path.exists(self.path):
            return None
        import numpy as np
        with np.load(self.path) as data:
            proj = data.get("proj")
        if proj is None or proj.ndim != 2 or proj.shape[0] != FEATURES:
            return None
        self._proj = proj.astype("float32")
        return self._proj

    def features(self, field):
        """A fixed-width hashed feature vector for one field (numpy-free)."""
        seed = _seed(field)
        out = [0.0] * FEATURES
        for j in range(FEATURES):
            out[j] = _unit(seed, j)
        return out

    def encode(self, ctx, dim, decoder=None):
        proj = self._load()
        dim = int(dim)
        if proj is None or not ctx or dim <= 0 or proj.shape[1] != dim:
            return None
        scale = gain()
        rows = []
        for f in ctx.fields:
            feat = self.features(f)
            row = [0.0] * dim
            for j in range(dim):
                acc = 0.0
                for k in range(FEATURES):
                    acc += feat[k] * float(proj[k][j])
                row[j] = acc * scale
            rows.append(row)
        return rows


class EmbeddingAdapter(FusionAdapter):
    """Mean embedding of each field's bytes, in the decoder's own space.

    Reads the model's input embedding through the Rust handle (``rb_embed``),
    so a memory row has the scale and the geometry the blocks were trained
    on instead of an invented one. A library without the entry point, or a
    field whose bytes the vocabulary cannot embed, produces no rows and the
    caller falls back to the baseline decode.
    """

    name = "embedding"

    def encode(self, ctx, dim, decoder=None):
        dim = int(dim)
        embed = getattr(decoder, "embed", None)
        if embed is None or not ctx or not ctx.fields or dim <= 0:
            return None
        rows = []
        for f in ctx.fields:
            raw = ("%s=%s" % (f.name, f.value)).encode("utf-8", "replace")
            acc, n = [0.0] * dim, 0
            for byte in raw:
                row = embed(byte)
                if row is None or len(row) != dim:
                    return None
                for j in range(dim):
                    acc[j] += row[j]
                n += 1
            if not n:
                return None
            scale = gain() / n
            rows.append([v * scale for v in acc])
        return rows


_REGISTRY = {}


def register(adapter):
    """Add (or replace) an adapter by its ``name``."""
    _REGISTRY[str(adapter.name)] = adapter
    return adapter


def names():
    return tuple(sorted(_REGISTRY))


def get(name=None):
    """The adapter this process uses: env choice, else the deterministic one."""
    want = (name or os.environ.get(ENV) or "hash").strip().lower()
    adapter = _REGISTRY.get(want)
    if adapter is None:
        return _REGISTRY["hash"]
    return adapter


def rows_for(ctx, dim, name=None, decoder=None):
    """(rows, adapter name) for ``ctx``, or (None, reason) when it cannot.

    A failure is never an exception: the fused path treats it as the signal
    to run the baseline decode, so an adapter bug cannot fail a turn.
    """
    want = (name or os.environ.get(ENV) or "hash").strip().lower()
    adapter = _REGISTRY.get(want)
    if adapter is None:
        # A typo must not quietly run a different adapter: the measurement
        # would be labelled with the name that was never used.
        return None, "unknown adapter %r" % want
    try:
        rows = adapter.encode(ctx, dim, decoder=decoder)
    except Exception as exc:                        # noqa: BLE001 - degrade
        return None, "%s failed: %s" % (adapter.name, exc)
    if not rows:
        return None, "%s produced no rows" % adapter.name
    width = int(dim)
    clean = []
    for row in rows:
        if len(row) != width:
            return None, "%s produced width %d, want %d" % (
                adapter.name, len(row), width)
        values = [float(v) for v in row]
        if not all(math.isfinite(v) for v in values):
            return None, "%s produced a non-finite row" % adapter.name
        clean.append(values)
    return clean, adapter.name


register(ZeroAdapter())
register(HashAdapter())
register(LearnedAdapter())
register(EmbeddingAdapter())
