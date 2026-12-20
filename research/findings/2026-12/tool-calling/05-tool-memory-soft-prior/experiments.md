# Experiments - 05 tool memory as a soft prior

## E1 (CPU-only, run now): break-even accounting from the reported cost
At 2.72x calls, memory gets 1/2.72 of the attempts per unit budget. With repeated independent attempts, memory's per-attempt success s' must satisfy `(1-s')^(1/2.72) <= (1-s)`, i.e. `s' >= 1-(1-s)^2.72`, just to match the baseline.

```
python3 - <<'PY'
for s in (0.2,0.3,0.5):
    print(f'base {s:.0%} -> break-even {1-(1-s)**2.72:.1%} success at 2.72x calls')
PY
```

Result: `base 20% -> break-even 45.5%`, `base 30% -> break-even 62.1%`, `base 50% -> break-even 84.8%`.

This quantifies why "memory helps a bit" is not enough: at a 30% base, graph memory must nearly double success just to pay for its calls.

## E2 (CPU-only, feasible now): insight retrieval precision on synthetic episodes
Build 100 synthetic episodes over Rebar's 33 tools: each has a task, a wrong first tool, a correction, and an insight sentence. Index insights with BM25. For 50 held-out tasks, retrieve top-1/top-3 and check whether the retrieved insight names the tool that the correction actually used.
Metrics: precision@1, precision@3, bytes retrieved. Pass criterion: >=70% precision@3 with <=200 bytes retrieved. This tests the memory *retrieval* component without a model.

## E3 (harness, needs Rebar model): four-arm memory ablation at matched calls
Arms: (a) no memory, (b) next-tool graph prescription, (c) textual insight prior (top-3), (d) probeable environment facts + read-only probe.
Datasets: BFCL v3 multi-turn, plus a scripted 30-task ToolSandbox-style set.
Metrics: official multi-turn accuracy, success per 1k tokens, calls/task, and an error taxonomy (selection, dependency, argument, call necessity).
Controls: cap total calls per arm at the baseline's mean + 20%; include a random-guidance arm to reproduce the "extra computation" explanation; same model and decoding.
Prediction from 2610.21571: (b) fails to beat (a) once cost is matched; (c) and (d) gain at low cost. If (b) only wins when calls are uncapped, do not ship it.
