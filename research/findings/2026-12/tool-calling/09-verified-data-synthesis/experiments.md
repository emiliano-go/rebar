# Experiments - 09 verified data synthesis

## E1 (CPU-only, run now): refusal-template linter validation
Script (`/tmp/tcscan/exp_lint.py`): 100 examples with injected refusal templates, 50 hard negatives with legitimate trouble-reporting ("I can't find that record ... did you mean ...?"), 50 clean tool requests. Regex-based linter.

```
python3 /tmp/tcscan/exp_lint.py
```

Result (2026-12-19):

```
n=200 tp=100 fp=0 fn=0 tn=100
precision=1.000 recall=1.000
```

No false positive on the hard negatives. This is a synthetic sanity check of the linter, not evidence about any real corpus; the real audit is E2.

## E2 (CPU-only, feasible now): audit the actual corpus before training
Run the linter over every JSONL used for a future adapter or distillation, plus a benchmark-overlap check (tool names/descriptions vs BFCL) and an unbound-argument check (argument values must appear in the user turn or an earlier tool result). Report: refusal hits per 10k examples, overlapping tool names, unbound-argument share. Pass criteria: 0 refusal hits, 0 overlapping names under the Isolate control, <1% unbound arguments.

## E3 (CPU-only, feasible now): provenance completeness of runtime-learned entries
For each stored routine/repair in a Rebar runtime store, check that it carries (a) the verifying tool result or state diff, (b) the argument sources, (c) a timestamp and a supersede link. Metric: share of entries with complete provenance. This is the same invariant as SAP applied to runtime learning rather than training data.

## E4 (harness, needs training): synthesis arm ablation
Arms: (a) generate-then-filter, (b) backward-from-outcome, (c) b + state grounding, (d) c + Isolate control. Train the same small adapter with the same budget. Metrics: BFCL overall and per category, tau2 pass^1, plus a contamination report. Prediction from Firefly/ToolLoop: (b) > (a), and (d) will be lower than (c) - the honest number.
