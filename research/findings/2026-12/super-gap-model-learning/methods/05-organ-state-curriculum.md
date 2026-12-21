# 05 - Organ-state curriculum: let the deterministic organ generate the training distribution

**Confidence:** medium-low for the local effect (single seed, knife-edge metric);
high for the direction (coverage-guided curricula beat difficulty-guided ones in the papers).
**Promise for Rebar:** high - it is the only candidate where the organ *manufactures* data,
which is what a 3M model needs most.

## Claim

Self-play curricula are usually guided by the model (its confidence, its loss, its
samples), so a small model's blind spots are exactly what it cannot propose. A
deterministic organ knows its own state space exactly: the grammar can enumerate reachable
stacks and nonterminals, the schema binder can enumerate slot configurations, the index
can enumerate address patterns. The radical move is to treat the organ as a *task
generator* and select training data by uniform coverage of its state signature - the same
principle as coverage-guided fuzzing - instead of by difficulty or by model sampling.

This directly challenges the difficulty-scaling prior (2604.06298): hard samples do not
help a capacity-saturated model, and easy in-distribution data matches a full curriculum.
The claim here is that the useful axis is neither difficulty nor volume, but *state
coverage*: what the model has never seen the organ do.

## Mechanism

1. Enumerate or sample a large candidate pool with the organ.
2. Compute a state signature per item: `(max stack depth, number of operations, result
   magnitude bin)` in the prototype; in the product `(nonterminal, slot type, arity)`.
3. Bucket the pool by signature, take an equal quota per bucket, train on the balanced set.
4. Optionally iterate: after training, re-bucket by *errors* per signature and up-weight the
   buckets where the model fails - a diagnosis-guided loop driven by organ state, not by
   model confidence.

## Evidence from the literature

- **Limits of difficulty scaling (2604.06298)** - GRPO plateaus as difficulty rises; easy
  L1-L3 matches the full L1-L5 dataset using ~45% of the steps, and a size-matched random
  subset does worse. Useful data is not the hardest data.
- **Diagnosis-guided self-evolution (2609.00768)** - unguided self-play plateaus or
  declines; targeting the solver's diagnosed weakness is what keeps rounds useful.
- **Preserving task principles in recursive self-play (2612.14114)** - the objective, not
  just the score, must preserve the task's principles.
- **Verifier diversity (2612.29096)** - the curriculum a verifier can teach is bounded by
  the distinctions its checks draw; enumerating states is the systematic way to draw them.
- **Self-play pretraining with zero data (2609.30063)** - generated, verifiable pretraining
  data is viable when generation is grounded.
- **Data-efficient scaling-law discovery (2611.05643)** and the pruning/data-selection
  cluster in the harvest - data *selection* changes effective capacity more than data
  volume at fixed compute.

## Prototype

`experiments/run.py stack-cov` on the RPN stack task, d128/4L, 1000 steps, one seed.
The candidate pool is 24,000 programmes at depth <= 4, bucketed by
`(max depth, min(ops,6), |result|//5)`; the state-covered arm takes an equal quota per
bucket (12,000 items), the uniform arm takes the first 12,000 items of the same pool.
Evaluated on held-out depth-4 (in-distribution) and depth-7 (OOD) programmes with exact
match and teacher-forced byte accuracy.

Command:
```
TORCH_THREADS=1 python run.py stack-cov --steps 1000 --seeds 0
```

| Arm | pool | signatures | in-dist EM | OOD EM | in-dist TF | OOD TF |
|---|---|---|---|---|---|---|
| uniform | 8,822 | 94 | 5.0% | 1.0% | 35.46% | 32.61% |
| state-covered | 8,822 | 94 | 7.5% | 2.0% | 34.63% | 29.38% |

## Falsifiable predictions

1. State-covered training raises OOD-depth teacher-forced accuracy more than it raises
   in-distribution accuracy (the point is transfer, not fit).
2. The effect is larger than the seed spread of the dense baseline on the same task
   (the baseline's exact match moved from 16.5% to 1.3% across runs at fixed config
   because of numerics - so exact match alone is not a usable metric; TF accuracy is).
3. Balancing on state coverage beats balancing on difficulty (programmes with the same
   max depth but different operator counts) at equal data.
4. Iterating the curriculum on per-signature errors beats one-shot coverage.

## Expected gain / risk

- Gain if it works: the same or better OOD accuracy from a fraction of the data, plus a
  generator that scales with the organ rather than with human annotation.
- Risk: at 3M the bottleneck may be optimization, not data coverage, so a better
  distribution changes nothing (the RPN task is already far from solved).
- Risk: over-covering rare states can *reduce* the frequency of common patterns the model
  needs for baseline fluency; mix rather than replace.

## Residual

- One seed, one task, 3-layer/4-layer toy models; the signature is hand-chosen.
- No product-data version: the grammar's nonterminal state would be the real signature.
