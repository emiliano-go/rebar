# Experiments for 02-attention-store-recurrence-computer

## Goal
Test on Rebar whether exact recall lives in the mounted evidence (organ/attention) rather than the slow
state, using causal interventions rather than correlations.

## Design
- Factor: memory available at query time `M in {full, organ_only, state_only, none}`.
- Fixed: prompt, weights, decoding.
- Primary: LME EM (official) and BFCL tool-call exact match on the same items.
- Secondary: answer-margin change (logit of gold answer minus best competitor).

## Procedure
1. Run a paired set of prompts that differ only in the evidence value (A/B), so the correct answer differs.
2. Swap the recurrent/slow state between the A and B runs at the query point; measure answer flips.
3. Re-run with the organ spans swapped instead; measure flips.
4. Mask the organ spans while keeping the state; measure accuracy.
5. Repeat with a 8k-token document to check the effect survives context length.

## Controls and leakage checks
- Same prompt tokens up to the query; only the memory is swapped.
- No-op control: swap a state with itself (must give zero margin change).
- Random-direction control: add equal-norm noise to the state (must not produce gold answers).
- Evaluate with the official LME and BFCL harness, not a local judge.

## Cheap CPU pre-check (feasible now)
If Rebar's slow state is exposed as a fixed-size array, a one-off script can run steps 1-3 on 20 LME items
and report the flip matrix (state-swap flips vs organ-swap flips). This needs no training and no GPU; it
is a read-only inference experiment. (It is not run here because it needs the model checkpoint and
harness, which are outside this research task.)

## Expected outcome
If the hybrid literature transfers, organ/evidence swaps should flip most answers and state swaps few.
A null (state swaps flip as many as organ swaps) would mean Rebar's slow path is doing real memory work
and the depth/state budget should be revisited. A reversal (state flips more) would say Rebar differs
from the large hybrids and is worth reporting on its own.
