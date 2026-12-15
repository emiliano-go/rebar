"""Deterministic short-stream mixing for train_intent.

The intent trainer builds three kinds of short streams that need different
supervision:

  full    every position is scored (the original short-pair objective);
  value   slot-value bytes plus [10, EOT], prompt and template unscored;
  target  the whole target body plus [10, EOT], prompt unscored.

This module only sizes and draws the pools. Streams, masks and pointer-aux
lists are built by the caller with the same policy and stay aligned because
every pool contributes complete streams. The base pool is kept whole; the
requested shares are target fractions of the final stream count and are
apportioned by largest remainder (order-independent, unlike "last pool takes
the rest"). Counts are exact integers; the achieved base fraction can differ
from its target by rounding.
"""

import math
import random

POLICIES = ("full", "value", "target")


def _share_value(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("share %r must be a number, got %r" % (name, value))
    number = float(value)
    if not math.isfinite(number) or number < 0.0 or number >= 1.0:
        raise ValueError(
            "share %r must be finite and in [0, 1), got %r" % (name, value))
    return number


def share_counts(n_base, shares):
    """How many extra streams each shared pool contributes beside the base.

    The base pool contributes all `n_base` streams. The remaining pools take
    target fractions of the final total: their extra count is
    round(n_base * S / (1 - S)) where S is their summed share, apportioned by
    largest remainder with a name tie-break. The result is independent of the
    order of `shares`; a tiny base can round a positive share to zero.
    """
    n_base = int(n_base)
    if n_base < 0:
        raise ValueError("n_base must be >= 0, got %r" % n_base)
    values = {}
    for name, value in shares.items():
        if str(name) == "base":
            raise ValueError("'base' is implicit and must not be a share")
        values[str(name)] = _share_value(name, value)
    total_share = sum(values.values())
    if total_share >= 1.0:
        raise ValueError(
            "shares %r leave no room for the base pool (sum %.3f)"
            % (shares, total_share))
    if not values or total_share == 0.0:
        result = {name: 0 for name in sorted(values)}
        result["base"] = n_base
        return result
    extra_total = int(round(n_base * total_share / (1.0 - total_share)))
    names = sorted(values)
    quotas = {name: extra_total * values[name] / total_share
              for name in names}
    counts = {name: int(math.floor(quotas[name])) for name in names}
    remainder = extra_total - sum(counts.values())
    for name in sorted(names, key=lambda n: (-(quotas[n] - counts[n]), n)):
        if remainder <= 0:
            break
        counts[name] += 1
        remainder -= 1
    counts["base"] = n_base
    return counts


def draw_pool(n_pool, n_want, seed):
    """Indices drawn from one pool, without replacement when possible."""
    n_pool = int(n_pool)
    n_want = int(n_want)
    if n_want <= 0 or n_pool <= 0:
        return []
    rng = random.Random(str(seed))
    if n_want <= n_pool:
        return rng.sample(range(n_pool), n_want)
    return [rng.randrange(n_pool) for _ in range(n_want)]


def mix_pools(pools, shares, seed):
    """Return (order, counts) for a mixed pool set.

    `pools` maps pool name to its list of streams; "base" is required and
    every other supplied pool must appear in `shares` (no silent drops).
    `order` is a list of (pool_name, index) entries; the caller looks up each
    stream's mask and aux from the same indexed pool. A pool's draw depends on
    its own (seed, name) and its requested count; adding a pool can change
    another pool's count because all shares compete for one total. Requesting
    more streams than a pool holds repeats indices deterministically.
    """
    if "base" not in pools:
        raise ValueError("mix_pools requires a 'base' pool")
    base = list(pools.get("base") or [])
    if not base:
        raise ValueError("the base pool is empty")
    clean_shares = {}
    for name, value in shares.items():
        name = str(name)
        if name == "base":
            raise ValueError("'base' is implicit and must not be a share")
        if name not in pools:
            raise ValueError("share %r names a missing pool" % name)
        clean_shares[name] = _share_value(name, value)
    for name in pools:
        if name != "base" and name not in clean_shares:
            raise ValueError(
                "pool %r is supplied but has no share; refusing to drop it"
                % name)
    counts = share_counts(len(base), clean_shares)
    order = [("base", i) for i in range(len(base))]
    for name in sorted(clean_shares):
        want = counts.get(name, 0)
        pool = pools.get(name) or []
        if want <= 0:
            continue
        if not pool:
            raise ValueError(
                "pool %r was asked for %d streams and is empty"
                % (name, want))
        for index in draw_pool(len(pool), want, "%s:%s" % (seed, name)):
            order.append((name, index))
    return order, counts
