# 11 - Cosine LR decay transfers (small effect), unlike MTP and ternary

**Confidence:** medium - 2 constant-LR seeds against 5 cosine seeds, 2,400 steps.
**Promise for Rebar:** medium as a cheap, zero-risk default confirmation.

## Claim

The relay reports cosine decay as the strongest single axis on an MLP toy (7 seeds,
3.5496 -> 3.2912 at 2,400 steps, and a larger gap at 4,800). On the realistic d96/3L byte
transformer the same direction appears, but the effect is an order of magnitude smaller:
constant LR is 0.050 BPB worse than cosine at 2,400 steps.

## Prototype (byte corpus, d96/3L, 2,400 steps, doc-level heldout BPB)

| Arm | seeds | val BPB | spread |
|---|---|---|---|
| dense, cosine decay | 5 | 1.7238 | 0.0246 |
| dense, constant LR 1e-3 | 2 | 1.7739 | 0.0002 |

Delta +0.0501 for constant LR. The direction transfers; the magnitude does not.

## Falsifiable predictions

1. At 4,800 steps the cosine advantage grows (the relay sees growth from 2,400 to 4,800).
2. Warmup matters more than the decay shape at this scale: a 100-step linear warmup is
   already in both arms, so the comparison isolates the decay.
3. The constant-LR arm's tiny spread (0.0002) is because it never anneals into a
   low-noise basin; its final loss is a plateau, not a lucky draw.

## Modeled vs open

- **Measured:** cosine 1.7238 (5 seeds) vs constant 1.7739 (2 seeds) at 2,400 steps.
- **Open:** the 4,800-step gap; whether the LR axis stacks with memory (the engram arms all
  use cosine).

## Residual

- Two constant-LR seeds; no 4,800-step run; the relay's MLP setting differs in scale.
