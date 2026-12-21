# 08 - Product-key addressing does not substitute for stored capacity

**Confidence:** medium-high - one seed for the PKM arm, but the gap to the hashed arm
(0.22 BPB) is four times the dense seed spread, and the direction matches the base-257 null.
**Promise for Rebar:** medium as a closure; it is the last cheap alternative addressing
scheme for the memory candidate.

## Claim

If the n-gram memory's gain came from *addressing* (combinatorial key structure rather than
raw storage), then a product-key memory with the same 65,536 addressable cells but 128x fewer
stored values per layer should recover much of the gain at a fraction of the parameters.
It does not: PKM lands at dense quality while the hashed table is 0.22 BPB better. The
engram gain is stored capacity.

## Mechanism

Product-key read per layer:
`w1 = softmax(x C1^T / sqrt(d))`, `w2 = softmax(x C2^T / sqrt(d))`,
`mem = (w1 C1) * (w2 C2)`, gated into the residual exactly like the hashed read.
With `S` slots per codebook and width `d` the table addresses `S^2` cells from `2 S d`
stored values: at `S=256, d=96` that is 65,536 cells from 49,152 values, versus the hashed
table's 65,536 rows from 6.29M values (2 x 32,768 x 96).

## Machine-checked capacity invariant (`lean/engram_keys.lean`, `lean` exit 0)

```
theorem slots_gt_values (S d : Nat) (h : 2 * d < S) : 2 * S * d < S ^ 2
example : 2 * 256 * 96 < 256 ^ 2     -- the prototype: more cells than values
example : ¬ (2 * 128 * 96 < 128 ^ 2) -- below the boundary the advantage is gone
```

So a product-key table is only capacity-efficient when `S > 2d`; the prototype is in that
regime, which makes the null a fair test of addressing rather than a mis-sized table.

## Prototype (byte corpus, d96/3L, 1,200 steps, seed 0, heldout `val.bin` BPB)

| Arm | memory | stored values/layer | val BPB |
|---|---|---|---|
| dense | none | - | 2.0340 / 1.9620 (2 seeds) |
| hashed n-gram | 2 x 32,768 rows | 6,291,456 | **1.8080 / 1.7529** |
| product-key | 2 x 256 slots | 49,152 | 2.0286 |
| dense-big (d192, 3.5x FLOPs) | none | - | 1.7253 / 1.6575 |

Pre-registered: positive if PKM `<=` hashed + 0.05 BPB; killed if PKM `>=` dense mean - 0.01.
Measured: PKM 2.0286 vs dense mean 1.9975 and hashed mean 1.7805 - **killed**. The
combinatorial addressing adds nothing at this scale; the stored values are what pay.

## Falsifiable predictions

1. Increasing PKM slots to `S=512` (262,144 cells from 98,304 values) moves BPB by less than
   0.03 - addressing more cells is still not capacity. If it moves by more, the null was a
   sizing artifact.
2. A hashed table truncated to the same 49,152 stored values performs like PKM, not like
   the full hashed table - the direct capacity control.
3. The engram gain scales with stored values across 1M, 6M and 19M-value tables.

## Modeled vs open

- **Modeled (proved):** the `S > 2d` condition for a product-key table to address more cells
  than it stores.
- **Open:** whether a learned-address table with *equal stored values* to the hashed one
  (S=512, d=96 gives 98k values) behaves like hashing; not run.
- **Open:** PKM with sparse hard reads (top-1 per codebook) instead of soft mixtures - the
  soft read costs `2 S d` MACs per byte, so the comparison is also not FLOP-matched.

## Commands / exits

```
python run.py engram --steps 1200 --seeds 0 --d 96 --layers 3 --configs engram-pkm   # exit 0
~/.elan/bin/lean lean/engram_keys.lean                                             # exit 0
```

## Residual

- One PKM seed; soft addressing makes the read `2 S d` MACs per byte versus O(1) for hashing,
  so PKM is not compute-matched (it is compute-worse).
- One corpus and one shape; `S` was not swept.
