# Experiments for 01-depth-split-memory

## Goal
Measure where memory-read organs and shared-state writes pay off in Rebar's 3.08M byte-level transformer,
at fixed parameter and compute budget.

## Design
- Factor: organ placement `P in {bottom_only, boundary, bottom+top, every_second, all}`.
- Factor: state sharing `S in {per_layer, shared_state_per_layer_readmap}`.
- Fixed: total parameters, training tokens, byte context length, seed count (>=3).
- Primary metric: LME EM (official), BFCL v3 overall.
- Secondary: validation BPB, state bytes/token at decode, tokens/s CPU.

## Procedure
1. Build 5 placement variants x 2 sharing variants = 10 runs, 3 seeds each.
2. Train each with the same data order and optimizer recipe.
3. Evaluate LME and BFCL with the official harness; report mean and per-seed spread.
4. Ablate one organ at a time at its assigned depth (leave-one-layer-out) to reproduce Anchor's
   Figure 2 style map: delta-CE by query-target distance.

## Controls and leakage checks
- Same tokenizer, same eval prompts, no eval data in training.
- Compare against a parameter-matched no-memory control (organs replaced by an equal-parameter MLP).
- Report per-seed spread; do not trust a difference below 2 sigma (see finding 09).
- Ensure LME/BFCL question text is never visible during training or memory writes.

## Cheap CPU pre-check (feasible now)
A numpy analogue of PRECOG's injection-depth ablation: a toy sequence task where a fixed-size state is
injected at k of L layers. Because there is no trained backbone, this only checks the *bookkeeping*
(storage vs depth) not the quality claim; prefer the real ablation above.

## Expected outcome
If the depth split transfers, `bottom_only` or `boundary` should match `all` within noise at a fraction
of the state, and `shared_state_per_layer_readmap` should match `per_layer` at lower parameter count.
A null (all placements equal) would mean Rebar's 3.08M model has no spare depth to specialize and organs
should instead be shared across all layers.
