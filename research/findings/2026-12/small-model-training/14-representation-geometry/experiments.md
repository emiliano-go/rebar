# Experiments for 14-representation-geometry

## Goal
Use probes to locate Rebar's bottlenecks (representation vs readout) and test performance-component alignment for any domain adaptation.

## Design
- Probe target: tool intent, argument value source span, answerability.
- Factor: `state in {full model, pruned/quantized, early-exit at layer k}`.
- Fixed: probe train/test split (by item), model checkpoint.
- Primary: probe balanced accuracy vs end-task accuracy.
- Secondary: shuffled-label control, probe on raw byte embeddings.

## Procedure
1. Collect hidden states at each layer for a labeled set of tool-call items.
2. Train linear probes per layer, per target, with shuffled-label controls.
3. Compare probe accuracy to the model's own accuracy per layer.
4. If probe >> behavior at some layer, test a constrained-decoding or format fix at that layer before adding parameters.
5. For adaptation, estimate the performance component (e.g., by regressing task success on representation differences) and steer along it; compare with full-difference steering.

## Controls and leakage checks
- Split by item, not by token; no probe on the test items.
- Report the shuffled-label floor and a TF-IDF/surface baseline.
- Probe accuracy is not causality: confirm any finding with an intervention (ablate the direction, measure task accuracy).
- Use official harnesses for end-task numbers.

## Cheap CPU pre-check (feasible now)
Probes on saved activations are cheap and CPU-only. The required input is a matrix of hidden states plus labels; a logistic regression takes seconds. The smallest useful version is one layer, one target, with a shuffled-label control. (Not run here: needs saved Rebar activations.)

## Expected outcome
If Rebar's behavior is readout-limited, probes should recover intents that the decoder misses, and a grammar/verifier fix should close the gap without new parameters. If probes are at chance, the representation is the bottleneck and the organ/context should be improved instead. Either result is actionable and cheap.
