# 04 - FFN-Profile: non-uniform FFN width by depth

**Status:** candidate, not trained. **Evidence:** local PCA measurement on the shipped arm plus a 58-LLM
intrinsic-dimensionality study. **Promise:** medium-high. **Confidence:** medium.

## Claim

FFN capacity demand is not uniform across depth. Measured on the shipped arm, the intrinsic dimensionality
of the SwiGLU product entering each down-projection is strongly middle-heavy, so at a fixed parameter
budget the edges should be narrower and the middle wider.

## Measurement (this scan)

Smallest k whose PCA reconstruction reaches 90% / 99% variance, per layer, on repo docs + code text:

| Layer | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---|---|---|---|---|---|
| k90 / 512 | 35 | 82 | 167 | 218 | 242 | 247 | 224 | 84 |
| k99 / 512 | 87 | 300 | 404 | 439 | 451 | 453 | 442 | 338 |
| top-1 share | .09 | .05 | .04 | .04 | .06 | .07 | .16 | .36 |

Middle layers need 2.5-7x the rank of L0 and ~3x that of L7. The same probe on the FFN *output* shows the
same shape (k90: 20, 34, 54, 63, 63, 59, 33, 3), so the last layer's update is nearly rank-3.

## Mechanism

Set per-layer widths `ffn_l` proportional to a smoothed `k90_l` under a fixed total budget, e.g.
`[192, 320, 448, 512, 576, 576, 512, 288]` (sum 3424 vs the current 4096), and spend the freed 672 x 128
params on the middle layers or on the pool. Mirror the profile in the pool's hidden width.

## Novelty versus prior work

- The intrinsic-dimensionality paper (2611.32782) documents the middle-heavy profile across 58 LLMs and
  shows it is calibration-robust and post-training-stable, but does not allocate a budget from it.
- Minitron-style pruning scores per-neuron importance on calibration data; this is a per-layer width
  allocation driven by a measured rank profile, not per-neuron selection.
- The repo already found "depth is functional" (memory low, reasoning high) and "compression removes the
  readout first"; this is the FFN-width corollary, measured on Rebar itself rather than borrowed.

## Expected effect

| Metric | Expected | Why |
|---|---|---|
| perplexity | -1% to -3% at equal params | capacity follows measured demand |
| LME/BFCL | neutral to +1pp | indirect, through perplexity |
| speed | +0% to +5% | narrower edge layers are not the critical path, but total FLOPs fall if the budget is not fully reinvested |
| parameters | 0 net (reallocation) | fixed budget |

## Falsifiable predictions

1. The measured profile replicates on a second corpus (sampled in-distribution text vs repo docs) with
   rank correlation >=0.8.
2. A matched-parameter profiled arm beats the uniform arm by >=1% held-out BPB at 3 seeds; at 1 seed the
   22.6% shape spread seen at 60K parameters makes the comparison unidentifiable.
3. Cutting L0 and L7 to their k90 costs <0.5% BPB, while cutting L4/L5 to k90 costs >2%.

## Implementation sketch

- Python: `ffn_hidden` becomes a per-layer list in the arm config; the Rust decoder's weight loader
  already reads per-layer shapes from the sidecar geometry, so a list is a config change plus a loop.
- Keep widths multiples of 32 for the SIMD path.

## Risks

- Tiny-scale seed noise dominates (see the 60K-parameter shape study): needs >=3 seeds and matched training
  budgets.
- The profile may be an artifact of the current weights rather than a property of the task; a retrained
  model could want a different profile. Treat the profile as an initialization prior, not a law.
