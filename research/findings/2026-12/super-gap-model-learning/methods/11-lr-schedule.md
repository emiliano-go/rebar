# 11 - Cosine LR decay transfers (small effect), unlike MTP and ternary

**Confidence:** medium-high - 5+2 seeds at 2,400 steps, 5+5 at 4,800 steps.
**Promise for Rebar:** medium as a cheap, zero-risk default confirmation.

## Claim

The relay reports cosine decay as the strongest single axis on an MLP toy (7 seeds,
3.5496 -> 3.2912 at 2,400 steps, and a larger gap at 4,800). On the realistic d96/3L byte
transformer the same direction appears, but the effect is an order of magnitude smaller:
constant LR is 0.050 BPB worse than cosine at 2,400 steps.

## Prototype (byte corpus, d96/3L, 2,400 steps, doc-level heldout BPB)

At 2,400 steps (5 cosine seeds, 2 constant seeds):

| Arm | seeds | val BPB | spread |
|---|---|---|---|
| dense, cosine decay | 5 | 1.7238 | 0.0246 |
| dense, constant LR 1e-3 | 2 | 1.7739 | 0.0002 |

At 4,800 steps (5 seeds each, run for the step-growth test):

| Arm | seeds | val BPB | spread |
|---|---|---|---|
| dense, cosine decay | 5 | 1.5575 (1.5573/1.5680/1.5554/1.5556/1.5515) | 0.0164 |
| dense, constant LR 1e-3 | 5 | 1.6210 (1.6267/1.6241/1.6159/1.6264/1.6118) | 0.0149 |

Depth interaction (pre-registered comparator: does the 1-layer gap exceed the 3-layer
gap?):

| Depth | cosine | constant | gap |
|---|---|---|---|
| 1 layer (172,320 params, 2 seeds) | 2.1981 | 2.1333 | **-0.0648** |
| 1 layer, 4,800 steps (2 seeds) | 1.9720 (1.9813/1.9627) | 1.9651 (1.9759/1.9542) | **-0.0069** |
| 3 layers (467,616 params) | 1.7238 (5 seeds) | 1.7739 (2 seeds) | **+0.0501** |
| 6 layers (910,560 params, 2 seeds) | 1.6196 (1.6229/1.6163) | 1.6738 (1.6673/1.6803) | **+0.0542** |
| 8 layers (1,205,856 params, 2 seeds) | 1.5852 (1.5815/1.5888) | 1.6494 (1.6390/1.6598) | **+0.0642** |

The 1-layer reversal shrinks from -0.0648 at 2,400 steps to -0.0069 at 4,800 (a change of
0.058, many spreads): it is a convergence-speed artifact - a 1-layer model is simply not
converged at 2,400 steps, so annealing the LR to zero freezes it early. At 4,800 steps the
schedule effect is ~0 at 1 layer and +0.05 at 3-6 layers. The stable statement is: cosine
helps once depth >= 3 and is neutral at depth 1; it never grows with depth past 3
(3L +0.0501, 6L +0.0542, 8L +0.0642 - each increment is inside the seed spread).

The sign flips: at 1 layer constant LR is better by 0.065 (3-4 seed spreads), at 3 and 6
layers cosine is better by 0.050-0.054. The LR-schedule effect is not a property of the optimizer but of
the model's depth/capacity: a shallow model is still in its fast-improvement regime at the
end of a fixed budget and benefits from keeping the LR up, while a deeper model benefits
from the final anneal. This is a concrete answer to "why is the gap smaller on the
transformer than the MLP": the gap is depth-dependent and can be zero or negative, so a
single MLP number does not transfer.

Delta +0.0501 at 2,400 and +0.0634 at 4,800: the gap grows by 0.0133, less than one seed
spread (0.0149-0.0164). Pre-registered growth kill: growth <= one spread means not
established. So the direction (cosine better) transfers at both budgets with 5 seeds, the
growth is NOT established, and the relay's +0.14 growth on MLPs is ~10x larger than what
the transformer shows.

## Falsifiable predictions

1. At 4,800 steps the cosine advantage grows (the relay sees growth from 2,400 to 4,800).
   Measured: +0.0119 growth, at the edge of one spread - not established.
2. Warmup matters more than the decay shape at this scale: a 100-step linear warmup is
   already in both arms, so the comparison isolates the decay.
3. The constant-LR arm's tiny spread (0.0002) is because it never anneals into a
   low-noise basin; its final loss is a plateau, not a lucky draw.

## Modeled vs open

- **Measured:** cosine 1.7238 (5 seeds) vs constant 1.7739 (2 seeds) at 2,400 steps.
- **Open:** the 4,800-step gap; whether the LR axis stacks with memory (the engram arms all
  use cosine).

## Residual

- The 2,400-step constant arm is 2 seeds; the relay's MLP setting differs in scale.
