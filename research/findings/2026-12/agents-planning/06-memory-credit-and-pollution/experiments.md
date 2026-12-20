# Experiments - 06 memory credit and pollution

## E1 (CPU-only, run now): how far a wrong abstraction spreads

Goal: compare three write policies by the *reach* of a bad abstraction, not by how much they store.

Model: 200 tasks. A task succeeds with base probability 0.8 unless it consults an active wrong rule (each active wrong rule is consulted with probability 0.1). On failure, a wrong abstraction is stored with probability `p_store`; it stays active for `life` tasks. Policies: store-everything (`p_store=0.6`, life 20), verify-before-store (`p_store=0.12`, life 20; a verifier catches 80% of wrong rules), anti-persistence (`p_store=0.6`, life 1; the rule is only used for the current task). Averaged over 300 seeds.

```
python3 - <<'PY'
import random
random.seed(4)
T=200; seeds=300
def run(policy):
    succ=0
    for _ in range(seeds):
        active=[]
        for t in range(T):
            bad=any(random.random()<0.1 for life in active if life>0)
            success=(random.random()<0.8) and not bad
            succ+=success
            active=[life-1 for life in active if life-1>0]
            if not success:
                if policy=='all': p_store=0.6; life=20
                elif policy=='verify': p_store=0.12; life=20
                else: p_store=0.6; life=1
                if random.random()<p_store: active.append(life)
    return succ/seeds/T
for p in ('all','verify','anti'):
    print(p, round(run(p),3))
PY
```

Observed output:

```
all 0.437
verify 0.753
anti 0.788
```

Reading: the ordering matches the published one (anti-persistence > verified persistent > store-everything), and the mechanism is the `life` parameter, i.e. how long a bad abstraction can be reused. Verification helps but does not remove the need to expire abstractions. The absolute values are toy; do not quote them as effect sizes.

## E2 (harness, needs Rebar model): memory-write ablation on LME

Data: LME, plus a multi-session subset if available.

Arms:
- A0: no long-term memory (context only).
- A1: store every successful trajectory.
- A2: store only organ-verified facts with provenance.
- A3: A2 + task-scoped strategy notes that expire at task end.
- A4: A3 + plan/execution attribution before write.

Metrics: LME EM/F1, BFCL official, memory size, retrieval precision (fraction of retrieved items that were used), and a contamination check (does a task's memory contain items from a different task with conflicting facts?).

Predictions: A2 > A1; A3 >= A2 at smaller effective memory; A4 improves planning-heavy tasks but not single-shot QA. If A1 is not worse than A0, this benchmark is too easy to show pollution and the multi-session subset is required.

## E3 (analysis, CPU-only): audit an existing memory store

Export Totem memories, tag each by (type, task scope, verified?, provenance present?). Report:
- the fraction of stored items that are task-scoped but persisted;
- the fraction without evidence;
- duplicate/conflicting facts about the same entity;
- retrieval precision on a sample of 50 queries (was the top-k relevant?).

This is read-only and directly checks the "abstractions persist" failure.

## E4 (analysis): does the memory metric predict the task?

Take any proposed memory score (recall@k, answer accuracy of a memory QA probe, compression ratio) and correlate it with downstream LME/BFCL across memory configurations. Epistemics' negative result predicts a weak or negative correlation. If so, stop using the memory score as a gate.
