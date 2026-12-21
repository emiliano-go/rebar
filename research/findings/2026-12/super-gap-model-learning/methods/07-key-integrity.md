# 07 - Hash-key integrity: a proved collision that does not change the loss

**Confidence:** high for the mathematics (machine-checked), high for the measured null
(one seed, difference inside the seed spread).
**Promise for Rebar:** medium as an audit result - the engram gain is capacity, not
collision removal - and it flags an int64 invariant in the product's key folding.

## Claim

The hashed n-gram memory folds a byte n-gram into an integer with
`k = k * base + (byte + 1)`. For this polynomial key to be injective the base must exceed
every digit, i.e. `base > 256` for bytes. The prototype used base 131, so distinct n-grams
collide. The questions are how many, whether fixing it improves the loss, and whether the
product's base-261 fold fits in signed int64.

## Measured collisions (`experiments/probe_hash.py`, exit 0)

| Order | Base 131 collisions | Base 257 collisions |
|---|---|---|
| 2 (exhaustive, 65,536 pairs) | 31,875 (48.6%) | 0 |
| 3 (200k samples) | 4,628 (2.31%) | 1,189 (sampling birthday only) |
| 4 (200k samples) | 37 (0.0185%) | 6 (sampling birthday only) |

At the read order used by the memory (4) collisions are rare, which predicts that fixing
the base cannot matter much - and the prediction is what the training run tests.

## Machine-checked claims (`lean/engram_keys.lean`, `lean` exit 0)

- `[132, 0]` and `[1, 1]` collide at base 131; so do `[132, 1]` and `[1, 2]`.
- The general pattern: `(b+1) + d*b = 1 + (d+1)*b` for every base `b` and digit `d`
  (proved by `rw [Nat.add_mul]; simp; omega`).
- Base 257 separates the pair.
- The order-8 key at base 131 fits in signed int64:
  `256 * (131^8 - 1) / 130 < 2^63`.
- The order-8 key at base 261 does **not** fit: `261^8 - 1 > 2^63 - 1`.

## Measured training effect (byte corpus, d96/3L, 1,200 steps, seed 0)

| Engram key base | val BPB |
|---|---|
| 131 (original) | 1.8080 |
| 257 (injective) | **1.8254** |

Pre-registered kill: `|delta| < 0.02` means collisions at the read order are not the
mechanism. Measured `delta = +0.017` (base 257 is slightly *worse*), inside the seed
spread of 0.055 - **killed**. The engram gain is extra capacity, not collision removal.

## Modeled vs open

- **Modeled (proved):** the product's `pack_keys` fold at base 261 and order 8 exceeds
  signed int64; the source comment already acknowledges wraparound and relies on the
  stored fingerprint to reject collisions.
- **Open:** whether any real 8-gram pair wraps to the same int64 key *and* passes the
  fingerprint - a collision audit would need the fingerprint function, not just the fold.
- **Open:** a product-key (learned) variant may beat both hashed variants; not tested.

## Commands / exits

```
python experiments/probe_hash.py            # exit 0
~/.elan/bin/lean lean/engram_keys.lean       # exit 0, no output
python run.py engram --steps 1200 --seeds 0 --d 96 --layers 3 --configs engram-base257  # exit 0
```

## Residual

- One seed for the base-257 arm; the null is within spread but the spread is large.
- Collision counts for orders 3-4 are sampled (200k), not exhaustive.
