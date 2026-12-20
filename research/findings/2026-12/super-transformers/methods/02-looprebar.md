# 02 - LoopReBar: shared-depth recurrence with a latent workspace

**Status:** candidate, not trained. **Evidence:** paper-grounded (Causal Latent Workspaces, UT Need Memory,
Dory, LoopMax) crossed with local parameter-budget measurements. **Promise:** high. **Confidence:** medium.

## Claim

The 8 blocks hold 2.14M of the 3.08M parameters (69.5%). Applying a smaller stack more than once buys
effective depth without new parameters, but only if the loop has (a) a persistent latent state it can read
and write between applications and (b) an anchor to the original byte embedding. Both conditions are
paper-supported.

## Mechanism

- Keep a shared core of `L_core = 4` blocks (or all 8) and apply it `R = 2` times.
- Between loops, add a *workspace*: `W = 4-8` latent slots (128-d each) that the sequence writes into with a
  gated cross-attention (`write_g = sigmoid(...)`) and reads back before the next loop with a learned query
  (content-addressed read, per Causal Latent Workspaces).
- Add a loop embedding `e_r` (128-d, added to the residual stream) so the two applications are not
  literally the same function.
- Anchor: re-add the byte embedding `E[x_t]` at every loop (the "anchor" of the 0.918M control that beat
  the anchored-loop baseline in 5 of 6 settings).
- Elastic depth: at inference run `R=1` for latency or `R=2` for quality from one checkpoint.

Parameter accounting at fixed 3.08M: 4 blocks (1.07M) instead of 8 (2.14M) frees ~1.07M parameters for
the workspace, a wider FFN profile (finding 04) and the pool (finding 03). At matched params the loop arm
is `4 blocks x 2 loops + workspace + wider FFN`.

## Novelty versus prior work

- Universal Transformer (Dehghani et al.) shares weights with a step embedding and ACT; Causal Latent
  Workspaces (2610.22796) adds gated prefix-specific slot writes to an anchored loop and tests byte-level
  corpora at 0.918M and 101.7M parameters, beating anchored-loop controls in 5 of 6 settings.
- UT Need Memory (2604.21999) shows memory tokens are *necessary*: no single-block UT configuration
  without them reaches non-trivial Sudoku performance, and memory and ponder depth substitute.
- Dory (2611.03998) is a 4B looped nGPT with elastic depth and a difficulty-aware loop curriculum;
  LoopMax (2612.11533) makes looped decoding cheap by drafting at shallow depth.
- Rebar-specific: the workspace is typed as byte-level state (goal slot, entity slots, window summary) and
  read through the existing slow-path gates, and the loop shares Rebar's carry-window attention rather
  than full attention.
- Already in the repo: "loops refine not reason" (07-loops-refine-not-reason) warns that loops mostly
  raise the top-1 token rather than add reasoning steps. This candidate is designed around that warning:
  the workspace, not the extra loop, is the claimed source of the gain.

## Expected effect

| Metric | Expected | Why |
|---|---|---|
| perplexity | -3% to -8% at matched params | depth without parameters, plus workspace |
| LME EM/F1 | +1 to +3pp | multi-hop/state tasks benefit from an extra write-read cycle |
| BFCL | +1 to +2pp | multi-turn state is what the workspace is for |
| decode speed | -30% to -40% at R=2 | two applications per byte; R=1 is free |
| prefill | -30% to -40% at R=2 | same |
| parameters | 0 net | reallocation, not addition |

## Falsifiable predictions

1. A 2-loop, 4-block arm beats an 8-block arm at matched parameters on held-out byte BPB by >=2%.
2. Removing the workspace slots removes the gain (following the UT memory-token necessity result);
   the loop-only arm ties the 8-block baseline within noise.
3. R=3 does not improve over R=2 (loops refine), and the workspace gain concentrates on multi-hop/tool
   state items, not on single-token syntax.
4. The R=2 checkpoint at R=1 loses <=2pp LME but decodes >=1.3x faster: elastic depth is usable.

## Implementation sketch

- Python: `Rebar6` gains a `loops` parameter and a `Workspace` module (write/read with gates); the block
  list is trimmed; the loss is unchanged.
- Rust: the stepper repeats the block stack; the workspace is part of the decoder state and must be
  carried in the prefix cache (it is small: 4-8 x 128 floats). No new kernel shape.

## Risks

- Loop collapse: both applications learn the same function and the loop adds nothing. Mitigate with the
  loop embedding, per-loop layer-norm scales and a per-loop loss probe.
- Latency is real: at 5.6k bytes/s decode, a second application costs ~40% unless R=1 is used at serving.
- The prior Rebar finding on loops is a strong prior against pure loops; the workspace has to carry the
  claim.
