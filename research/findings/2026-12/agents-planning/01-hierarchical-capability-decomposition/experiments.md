# Experiments - 01 hierarchical capability decomposition

## E1 (CPU-only, run now): context cost and error containment of a plan tree

Goal: check the two claimed mechanisms (bounded context, bounded blast radius) on a toy with Rebar-like step counts, before building a plan ledger.

Model: a 40-step task, 50 tokens per step decision, 80 tokens per observation, tree depth 3, 120-token summary per active node, last 3 raw steps kept locally. Errors are injected with probability 5% per step; a contaminated step stays active until a boundary check catches it (flat: one check at the end, 90% catch; hierarchical: a check every 40/3 steps, 80% catch).

```
python3 - <<'PY'
N=40; step=50; obs=80; depth=3; summary=120; local_window=3
flat=sum(step+obs*t for t in range(1,N+1))
hier=sum(step*depth + summary*depth + obs*min(t,local_window) for t in range(1,N+1))
print('flat tokens',flat,'hier tokens',hier,'ratio',round(hier/flat,3))
import random
random.seed(0)
def contaminated(steps, boundary, p):
    bad=0; runs=500
    for _ in range(runs):
        c=0; active=False
        for t in range(steps):
            if active and (t % boundary == 0) and random.random()<p: active=False
            if active: c+=1
            if random.random()<0.05: active=True
        bad+=c
    return bad/runs
print('flat contaminated', round(contaminated(N, N, 0.9),2))
print('hier contaminated', round(contaminated(N, N//depth, 0.8),2))
PY
```

Observed output:

```
flat tokens 67600 hier tokens 29760 ratio 0.44
flat contaminated 22.67
hier contaminated 11.86
```

Reading: at these parameters the tree keeps 44% of the tokens and roughly halves the number of steps spent downstream of an undetected error. Both effects come from *checking at boundaries*, not from the tree shape per se. Re-run with `depth=1` to see the containment effect disappear while the token effect stays.

## E2 (harness, needs Rebar model): plan-ledger ablation on BFCL multi-turn

Data: the BFCL v3 multi-turn categories as wired in `tool_system/bfcl_official.py` (the local 400-case subset first, then the full split).

Arms (identical decoder settings and cases):
- A0: current flat ReAct loop.
- A1: typed plan ledger rendered into context, no decomposition (nodes are created one at a time, depth 1).
- A2: A1 + capability-aligned decomposition (split a node only when its postcondition needs a tool from a different capability group), depth cap 2.
- A3: A2 + rebuild from verified contradictions only.

Metrics: official TGC/SGC/ATVS per category, overall BFCL v3, tokens/case, model calls/case, and a ledger audit (nodes opened / completed / rebuilt / blocked).

Predictions: A1 helps mostly by reducing repeated tool calls; A2 adds the multi-turn gain; A3 should reduce long-trajectory failures but may add calls. Success criterion for A2 vs A1: TGC +5 pp or more at no more than 1.3x calls.

## E3 (analysis, CPU-only): replay failures against the ledger taxonomy

Take existing failed multi-turn runs and label each first error as (a) wrong decomposition (subtask not needed / needed subtask missing), (b) wrong owner (right subtask, wrong tool), (c) wrong arguments, (d) missed verification (postcondition false but marked done), (e) search/exploration (no progress but not wrong). TaReD's blocking-omission result predicts (a) will be a large share; ReAcTree's failure analysis predicts search and execution dominate instead. The label distribution decides whether the next organ should be a planner or a verifier.

Annotation: two independent passes over ~50 traces, Cohen's kappa reported, disagreements adjudicated. No model needed.

## E4 (analysis): decomposition depth vs task length

For each BFCL multi-turn case, count required dependent calls and estimate the minimal tree depth. Plot success vs required depth for the current agent. If success collapses beyond depth 2, cap the tree at 2 and invest in verification instead of deeper planning.
