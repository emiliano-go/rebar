# Experiments for 09-tool-reasoning-before-and-after

## Goal

Attribute Rebar's BFCL losses to pre-call reasoning, argument binding, observation use or loop policy, and test the cheapest fix for each.

## Design

Arguments first (the largest funnel loss):

- Arm A0: current call generation.
- Arm A1: per-argument provenance ledger - each value tagged user-span, record, observation, or unknown; unknown => ask/decline.
- Arm A2: A1 + pre-call reasoning line in the trace ("need X from Y") in SFT data.
- Arm A3: A2 + a required-field completeness check before execution.

Loop:

- Arm L0: single call.
- Arm L1: multi-turn loop with the checked done criterion.
- Arm L2: L1 + recovery curriculum (timeout, malformed, empty, inconsistent observation).
- Arm L3: L2 + irrelevance gate (no tool when none fits).

Metrics: official BFCL v3 overall and per category; the local funnel (route, action, args, irrelevance); tool calls per task; recovery rate and cost; abstention and battery suites.

## Procedure

1. Classify 200 local failures by hand into missing / wrong / hallucinated argument, wrong tool, missing call, extra call, loop exhaustion.
2. Implement A1 as a rules validator first (no training), measure.
3. Add the pre-call reasoning traces and the recovery perturbations as data, one factor at a time.
4. Run the official checker on the 400-case subset with >=3 seeds for any sampled arm; paired tests.

## Controls and leakage

- BFCL questions never enter the SFT mix; practice tasks are built from tool documentation.
- Same tool budget across arms; report calls.
- Recovery perturbations are generated from a seed and held out from training by task.
- Irrelevance cases scored separately from answerable ones.
- The argument ledger cannot read the gold call; it only records where a value came from.

## Cheap CPU pre-check

Run the argument ledger as a pure rules validator on existing BFCL predictions: for each predicted argument, check whether its value appears verbatim in the prompt or in a prior observation. The fraction of unsupported arguments is a label-free estimate of the binding error rate and takes minutes on the saved predictions.

## Expected outcome

A1 should reduce hallucinated arguments with no training. A2 should improve the argument category further if pre-call reasoning is the missing signal. L2 should improve multi-turn recovery but may not move the official single-turn categories. A null on L2 would mean the official multi-turn split is failing for state reasons, not interruption reasons.
