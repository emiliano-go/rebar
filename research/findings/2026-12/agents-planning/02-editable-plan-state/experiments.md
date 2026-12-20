# Experiments - 02 editable plan state

## E1 (CPU-only, run now): how often does an append-only context still show the *current* version?

Goal: quantify the regime where editable state beats a transcript, before building a ledger.

Model: 40 plan facts of 25 tokens each; 10 of them are revised later (45-token note); 8 filler observations of 60 tokens are interleaved; the append-only agent keeps the most recent tokens up to a cap (standard truncation). The editable ledger keeps one current value per fact (25 tokens each) and evicts the oldest facts only when the cap is smaller than the ledger. A fact counts as current if its latest version is visible.

```
python3 - <<'PY'
import random
random.seed(2)
N=40; item=25; note=45; revised=10; runs=2000
for cap in (600,800,1000,1200,1600):
    app=0; edit=0
    for _ in range(runs):
        slots=[('orig',i,item) for i in range(N)]
        rev=random.sample(range(N),revised)
        for i in rev:
            slots.insert(random.randint(i+1,len(slots)),('rev',i,note))
        for _ in range(8):
            slots.insert(random.randint(0,len(slots)),('fill',-1,60))
        kept=[]; tok=0
        for x in reversed(slots):
            if tok+x[2]<=cap: kept.append(x); tok+=x[2]
            else: break
        for i in rev:
            latest=max((idx,k) for idx,(k,j,_) in enumerate(slots) if j==i)[1]
            app += any((k,j)==(latest,i) for k,j,_ in kept)
        fit=min(N,cap//item)
        edit += sum(1 for i in rev if i<fit)
    print(cap,'append',round(app/runs/revised,3),'editable',round(edit/runs/revised,3))
PY
```

Observed output:

```
600 append 0.55 editable 0.596
800 append 0.68 editable 0.795
1000 append 0.784 editable 1.0
1200 append 0.871 editable 1.0
1600 append 0.972 editable 1.0
```

Reading: under a tight budget the transcript shows the current version of only 55-78% of revised facts; the ledger shows all of them once the cap exceeds the state size. At 1600 tokens the transcript nearly catches up, which is the honest boundary of the claim: editable state matters when revisions are frequent relative to the budget. Re-run with `revised=2` to see the gap shrink.

## E2 (harness, needs Rebar model): ledger read-only vs editable vs append-only

Data: BFCL v3 multi-turn cases from `tool_system/bfcl_official.py` (local 400 first, then full).

Arms:
- A0: append-only transcript (current behaviour).
- A1: ledger rendered read-only (the model sees current values but cannot revise).
- A2: A1 + the model can emit a typed `revise(node, value)` action.
- A3: A2 + automatic revision when a tool result contradicts a node (organ does the diff, model only confirms).

Metrics: TGC/SGC/ATVS, official overall, tokens/case, calls/case, stale-value reads (a downstream call uses a superseded value), unnecessary revisions.

Predictions: A1 gives most of the benefit if the model mainly needs current values; A2 adds little and may add spurious revisions; A3 should be best if the contradiction detector is reliable. The stale-value count is the mechanism check: if it does not fall, the ledger is not being used.

## E3 (analysis, CPU-only): measure revision frequency in real traces

From existing multi-turn runs, for each trajectory find every observation that contradicts an earlier plan value or argument (schema mismatch, missing entity, changed ID, failed precondition). Report revisions per trajectory and their position in the trajectory. If revisions cluster late (as DiffuPlan's replanning result predicts), the value of editable state is concentrated in the last third of long runs; if they are early, a plan-time verifier is the better investment.

Annotation: two passes over ~50 traces, Cohen's kappa, adjudication. No model needed.

## E4 (harness, needs Rebar model): summary over-reliance check

RE-TRAC's reported failure is that the agent locks onto its own summary. Test: run A2 with a summary that is (a) correct, (b) deliberately missing one established fact, (c) containing one false fact. Measure whether the agent re-explores the raw log when the summary is wrong (escape rate) and whether it accepts the false fact (contamination rate). A ledger that cannot be challenged is worse than a transcript.
