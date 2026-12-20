# Experiments - 04 error delivery and verification

## E1 (CPU-only, run now): expected wasted calls per tool error under delivery policies

Goal: turn the delivery findings into a cost estimate that a Rebar organ can implement.

Model: after one tool error, the agent's next action repeats the failed call with probability `p_repeat`; a verification step catches the bad state with probability `q` (mandatory checks are always run; optional checks are under-invoked). Expected wasted calls before the error is caught is `p_repeat / q`. Parameters are taken from the reported results: raw failed call in context p=0.54 (2611.11581), classified fault p=0.13 (76% reduction), removed exchange p=0.65 (the "repeats most often" condition, conservative value), optional verification q=0.10-0.20 (2610.08097's optional arm recovers only part of the loss), mandatory q=1.00.

```
python3 - <<'PY'
pol={'removed (clean context)':(0.65,0.10),'retained raw':(0.54,0.10),'retained + fault kind':(0.13,0.10),
     'fault kind + optional verify':(0.13,0.20),'fault kind + mandatory verify':(0.13,1.00)}
for k,(p,q) in pol.items():
    print(f'{k:32s} expected wasted calls before catch = {p/q:5.2f}')
PY
```

Observed output:

```
removed (clean context)          expected wasted calls before catch =  6.50
retained raw                     expected wasted calls before catch =  5.40
retained + fault kind            expected wasted calls before catch =  1.30
fault kind + optional verify     expected wasted calls before catch =  0.65
fault kind + mandatory verify    expected wasted calls before catch =  0.13
```

Reading: classification is worth ~4 wasted calls, mandatory verification another ~0.5; deleting the failure is the worst policy. The model is deliberately simple, but the ordering matches all four papers.

## E2 (harness, needs Rebar model): delivery-policy ablation on BFCL multi-turn

Data: BFCL v3 multi-turn cases (local 400 first).

Arms:
- A0: raw error text, failed call retained (current).
- A1: failed call removed, hint appended.
- A2: failed call retained + typed `ToolError` record (kind, retryable, expected/observed, hint).
- A3: A2 + mandatory postcondition check before the next model call.
- A4: A3 + external progress state (pre/post predicates) that can veto a `done` claim.

Metrics: official TGC/SGC/ATVS, overall BFCL v3; calls/case; repeated-call rate (same tool + same args after an error); false `done` rate; tokens/case.

Predictions: A2 < A0 in repeated calls; A3 improves multi-turn TGC; A4 reduces false `done` most. A1 should be worse than A0 for at least one model family (the Llama stopping result), which is a useful negative control.

## E3 (analysis, CPU-only): error-kind coverage audit

Collect the error kinds emitted by Rebar's organs and map them onto the union of taxonomies in this cluster (transient, schema/format, auth/permission, missing resource, wrong argument, silent corruption, policy violation). Report the fraction of real errors that (a) have a deterministic repair, (b) need the model, (c) have no admissible repair and should escalate. This decides the size of the dispatch table and whether `escalate` is needed at all.

## E4 (harness): silent-corruption test

Inject a plausible wrong tool result (correct schema, wrong value) into a multi-step task and measure whether the agent detects it. This is the case where delivery mechanisms showed no gain. Compare: (a) no check, (b) postcondition check against a deterministic organ, (c) cross-check with a second independent organ. Prediction: only (c) catches most silent corruptions; (b) catches only those with a checkable postcondition.
