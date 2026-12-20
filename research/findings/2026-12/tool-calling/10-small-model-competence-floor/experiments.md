# Experiments - 10 small-model competence floor

## E1 (CPU-only, run now): where does Rebar's accuracy actually come from?
From the local BFCL official subset provenance:

```
route:  doorman 581 (90.8%), rules 59 (9.2%)
action: declared 260 (40.6%), rules 380 (59.4%)
fields: extractor 640 (100%)
gate:   none 640 (100%)
```

Implication: routing is already almost entirely deterministic, argument fields are extracted but **never gated**, and action selection is split. This is direct support for allocating new work to an argument gate and multi-call completeness rather than to model capacity.

## E2 (CPU-only, feasible now): capacity-normalized comparison
Compute a simple "capability per parameter" table for the cited models (0.8B, 1.5B, 2B, 3B, 3.08M) on BFCL-style metrics where reported. Use it only as a sanity check that Rebar is 2-3 orders of magnitude smaller; do not extrapolate scaling laws from 5 points. Deliverable: one table with explicit "no extrapolation" caveat.

## E3 (harness, needs Rebar model): in-context notes vs rules on multi-turn
Mirror 2612.28037 at Rebar's scale: give the model (a) nothing, (b) 3 retrieved worked examples, (c) self-written notes from failures, (d) a deterministic ledger+gate. Metric: BFCL multi-turn. Prediction: (d) is the only arm with a real effect; (b)/(c) may even hurt by crowding the 128-2,048 byte window.

## E4 (analysis): decide train vs externalize
Write a one-page decision record: for each planned capability (registry routing, argument binding, multi-turn state, parallel calls, irrelevance), state whether the evidence supports a rule/organ or a trained component, and the expected cost. This is the deliverable that should precede any adapter training.
