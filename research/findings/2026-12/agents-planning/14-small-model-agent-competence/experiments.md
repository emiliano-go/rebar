# Experiments - 14 small-model agent competence

## E1 (CPU-only, run now): success per model call and repair-search efficiency

Goal: quantify the procedure-first advantage from the reported numbers, so the local target is explicit.

```
python3 - <<'PY'
pin_succ, pin_calls = 118, 4.8          # 200 ScienceWorld tasks, PinPatch + Qwen2.5-7B
prompt = [(129,24),(116,54)]            # best/worst prompting baseline success and calls
print('procedure-first success per call', round(pin_succ/pin_calls,2))
for s,c in prompt:
    print(f'prompting {s} succ / {c} calls = {s/c:.2f} per call')
print('speedup range', round((pin_succ/pin_calls)/(129/24),1), '-', round((pin_succ/pin_calls)/(116/54),1))
print('repair tries saved vs LLM diagnosis', round(4.43-3.57,2), 'vs random', round(4.37-3.57,2), 'vs most-recent', round(6.53-3.57,2))
PY
```

Observed output:

```
procedure-first success per call 24.58
prompting 129 succ / 24 calls = 5.38 per call
prompting 116 succ / 54 calls = 2.15 per call
speedup range 4.6 - 11.4
repair tries saved vs LLM diagnosis 0.86 vs random 0.8 vs most-recent 2.96
```

Reading: the same backbone gets 4.6-11.4x more successes per model call when procedures carry the acting, and outcome-supervised repair ordering saves ~0.8-3.0 attempts per failure versus model diagnosis. These are derived from one paper's reported table, not a Rebar measurement.

## E2 (harness, needs Rebar model): procedure-first vs model-first

Data: BFCL v3 multi-turn + a small Rebar task suite.

Arms:
- A0: current model-first loop.
- A1: procedure-first: the organ selects an executable procedure, the model chooses the next step/fills args, the organ validates.
- A2: A1 + masked failure-aware examples in any fine-tuning.
- A3: A2 + code-as-action for the tool layer.

Metrics: official BFCL, LME, calls/case, success after error, steps to completion.

Predictions: A1 improves calls/case strongly and multi-turn moderately; A2 improves recovery; A3 improves verifiability. If A1 loses accuracy, the procedure library is too narrow and needs a fallback path.

## E3 (analysis, CPU-only): self-diagnosis vs outcome credit

Take failed trajectories with a known responsible step. Compare three orderings of candidate repairs: the model's diagnosis, a random order, and an outcome-supervised score. Report tries-to-first-repair. PinPatch predicts diagnosis ~ random. If Rebar's 3.08M model replicates that, remove verbalised diagnosis from the loop and use the outcome signal.

## E4 (analysis): procedure coverage audit

List the tasks in the eval suites and mark which are covered by an existing organ/procedure, which need composition, and which need the model alone. The coverage fraction is the ceiling of the procedure-first design; if it is below ~60%, invest in composition before procedures.

## E5 (analysis): masked-SFT data audit

Count, in any available trajectory data, the turns that are erroneous actions, recovery actions, and neutral. If recovery turns are rare, masking erroneous turns loses little and keeps the recovery signal; if recovery turns are also rare, the data cannot teach recovery and should not be used for that purpose.
