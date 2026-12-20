# Experiments for 06-depth-split-memory

## Goal
Locate Rebar's write/commit/read depths and test whether a shared low-rank state with per-layer read maps matches per-layer state.

## Design
- Factor: state layout `L in {per_layer_dense, shared_sink_plus_lowrank, shared_state_per_layer_readmap}`.
- Factor: organ-read placement `P in {bottom, boundary, bottom+top, every_layer}`.
- Fixed: parameter budget, training bytes, seeds (>=3).
- Primary: LME EM (official), BFCL v3 overall.
- Secondary: validation BPB, state bytes, decode tokens/s.

## Procedure
1. Instrument a trained Rebar checkpoint: for each layer, measure the KL between the next-token distribution with and without that layer's memory contribution (the SEED emitter test).
2. Rank layers by that KL; compare with depth.
3. Train the three state layouts at matched parameters, 3 seeds, with the organ placement that the instrumentation suggests.
4. Evaluate with the official harnesses and report seed spread.

## Controls and leakage checks
- Same data order and optimizer for all layouts.
- Parameter-match the layouts (read maps count as parameters).
- Random-anchor control: emit from a random layer and confirm the KL is much larger.
- No evaluation text in training.

## Cheap CPU pre-check (run now)
A numpy model of a matrix-valued state built from 600 writes, d=64, decay 0.995, where every write
shares a fixed bias direction plus random content:

- top singular energy share: 0.657 (range 0.593-0.710 across 12 prompts)
- |cos(top left singular vector, shared bias direction)|: 0.995
- without the shared bias: top share 0.075

This is the "state sink" in miniature: a rank-one term aligned with a consistent direction carries about
two thirds of the energy, while the prompt-specific content is a small remainder. It supports storing the
state as sink + low-rank factors rather than dense, and it predicts that dropping the sink would cost
little for content but much for numerics.

## Expected outcome
If the depth split transfers, boundary/bottom placement should match every-layer placement on LME at
lower state size, and the shared sink+low-rank layout should match dense per-layer state within seed noise.
A null would mean 3M has no depth specialization and all layers should share one state.
