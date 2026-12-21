# 03 - Verifier-grounded expert iteration: the only self-improvement that is safe at 3M

**Confidence:** medium - strong paper evidence at larger scale, weak local prototype
(the 1M model is barely above chance on the task).
**Promise for Rebar:** high if the verifier is exact, because Rebar already ships verifiers
(grammar, schema, index) and a 3M model cannot learn a task from a handful of human labels.

## Claim

At 3.08M parameters, RLVR is not a reliable capability lever (sibling `small-model-training/13`:
52-point seed spread, formatting explains most gains), but *expert iteration* is a different
algorithm: sample solutions, keep only those an exact verifier accepts, and retrain with
supervised loss on the kept set plus the original data. It has no reward model, no policy
gradient and no advantage estimate, so the variance comes only from the sampler and the
kept-set composition. The verifier is the product's own deterministic organ, so the
"reward hacking" surface is the organ's specification, not a learned judge.

The radical part is the direction of the loop: instead of asking a 3M model to *learn*
from more parameters, ask it to *manufacture* its own curriculum one verified step beyond
what it can already do, which is exactly what the STaR/expert-iteration family does.

## Mechanism

```
round 0: train on D0 with CE
round k: sample N solutions at temperature T from the current model
         keep {s : verifier(s)}  (exact, deterministic)
         D_k = D_{k-1} + kept
         retrain from scratch (or continue) on D_k
```

Two design choices that matter at small scale: sampling temperature (too high: nothing
verifies; too low: no diversity), and whether to train from scratch or continue (from scratch
avoids overfitting the kept set's style; continuing is cheaper).

## Evidence from the literature

- **Self-Play Pretraining with Zero Data (2609.30063)** - a model can generate its own
  pretraining data when the generated tasks are verifiable.
- **Diagnosis-guided self-evolution (2609.00768)** - unguided self-play plateaus or
  declines; selecting tasks by the solver's diagnosed weakness is what keeps it improving.
- **Preserving task principles in recursive self-play (2612.14114)** - the learning
  objective, not only performance, must preserve the task's principles or the loop drifts.
- **Sample-efficient self-training and self-play (2612.10086)** - the scarce resource is
  capability gain per generated token, not rollout volume: pruning and dense credit
  assignment dominate.
- **On-policy self-distillation collapses thinking (2612.17319)** - when the student's
  own errors become the teacher signal, reasoning collapses; a verifier is the guard
  against this.
- **Verifier diversity (2612.29096)** - what a verifier can teach is bounded by the
  distinctions its checks draw; a test suite with 20 equivalent tests is one constraint.
- **APEX offline RLVR (2612.28864)** - cached verifier labels can only justify a
  reference-supported policy: without new samples, RLVR is rejection-sampling SFT.

## Prototype

`experiments/run.py stack-ei` on the RPN stack task, d128/4L/4H, 1000 steps per round,
one seed, two expert-iteration rounds. Round 0 trains on 12,000 generated programmes;
each round samples 1,500 sequences at temperature 0.9, keeps those the interpreter
verifies, and retrains on the union. In-distribution and OOD-depth exact match are
measured after every round.

Command:
```
TORCH_THREADS=1 python run.py stack-ei --steps 1000 --seeds 0
```

| Round | kept / sampled | in-dist EM | OOD-depth EM |
|---|---|---|---|
| 0 | - | 5.5% | 2.5% |
| 1 | 176 / 1500 | 5.0% | 2.0% |
| 2 | 193 / 1500 | 1.0% | 0.0% |

## Falsifiable predictions

1. Round 1 improves in-distribution exact match by at least 2x over round 0; if it does not,
   the 1M model cannot generate anything the verifier accepts (the "nothing to learn from"
   failure), which is itself the decisive result for Rebar.
2. OOD-depth exact match improves only when the verified set contains deeper programmes
   than the training pool; measure the depth histogram of the kept set to test it.
3. Gains saturate by round 2-3 (the kept set becomes redundant), so the value is in the
   first round.
4. A format-only control (train on all sampled sequences regardless of verification)
   does not match the verified arm - otherwise the gain is just more data.

## Expected gain / risk

- Gain if it works: +5-15 points on held-out task families with no new parameters and no
  human labels, using the organ as the only oracle.
- Risk: at 3M the sampler may never produce a correct solution for hard items, so the
  curriculum can only reinforce easy ones (the plateau in the difficulty-scaling study,
  2604.06298). The kept-set depth histogram is the diagnostic.
- Risk: training from scratch each round costs 3x the compute of one run; continuing from
  the previous checkpoint is cheaper but drifts.

## Residual

- One seed and one task; the exact-match metric is knife-edge at this scale (see
  `01-organ-state-supervision.md`), so the teacher-forced accuracy is the more reliable
  readout.
- No tool-call verifier prototype yet; the schema checker is the natural second test.
