# Simulations - super-memory findings

CPU-only, numpy, deterministic seed 20261220. These are generative toys that test the
shape of a claim (a crossover, an ordering, an information loss), not Rebar effect sizes.
Code: `research/prototypes/super-memory/sim_memory.py`. Raw numbers:
`simulation-results.json`.

## A. Evidence admission gates

Gold record plus nine distractors per query; a quarter of queries contain a
high-relevance but inadmissible/stale distractor. Label noise flips authority,
admissibility and validity fields. `fallback` answers from the best remaining record
when every gate rejects; `abstain` returns nothing instead.

| label noise | relevance acc | admissibility acc | all gates + fallback acc | all gates + abstain acc | abstain coverage | gold retained |
|---|---|---|---|---|---|---|
| 0.00 | 0.273 | 0.755 | 0.442 | 0.895 | 0.494 | 0.459 |
| 0.05 | 0.273 | 0.703 | 0.396 | 0.869 | 0.455 | 0.413 |
| 0.10 | 0.273 | 0.656 | 0.354 | 0.840 | 0.421 | 0.371 |
| 0.20 | 0.273 | 0.562 | 0.277 | 0.773 | 0.359 | 0.294 |
| 0.30 | 0.273 | 0.475 | 0.212 | 0.689 | 0.307 | 0.228 |

- Relevance-only is the worst policy at every noise level (.273). Admissibility alone
  reaches .755 because the tempting distractor is usually inadmissible.
- The full gate set with fallback is *worse* than admissibility alone (.442): a gate
  that cannot abstain is forced to answer from a bad pool.
- Abstention converts precision into selective accuracy (.895) but covers only .494 and
  retains .459 of gold. At 30% label noise coverage falls to .308 and selective accuracy
  to .689. The gate's value is bounded by eligibility precision and by the coverage the
  benchmark will tolerate.
- Authority-only is weak here (.30): when most records have medium/high authority, the
  authority gate does not separate them. This is why admissibility and currency are
  separate predicates rather than one authority score.

## B. Clock/aspect preservation

Same event stream to every writer; every reader sees the same 5% dropped records and 3%
corrupted values. `flat` keeps arrival order and the latest value only; `no aspect`
keeps event time and intervals; `clock` keeps event time, intervals and aspect.
Queries: current value, duration, distinct count, value before a time.

| temporary events | out of order | flat acc | no-aspect acc | clock acc |
|---|---|---|---|---|
| 0.1 | 0.0 | 0.465 | 0.682 | 0.909 |
| 0.1 | 0.1 | 0.460 | 0.682 | 0.908 |
| 0.1 | 0.3 | 0.467 | 0.675 | 0.907 |
| 0.3 | 0.0 | 0.374 | 0.688 | 0.887 |
| 0.3 | 0.1 | 0.370 | 0.691 | 0.886 |
| 0.3 | 0.3 | 0.374 | 0.683 | 0.885 |
| 0.5 | 0.0 | 0.340 | 0.703 | 0.870 |
| 0.5 | 0.1 | 0.334 | 0.705 | 0.868 |
| 0.5 | 0.3 | 0.340 | 0.697 | 0.866 |

- Keeping event time and intervals is worth ~25-34 points over arrival-order storage.
- Keeping aspect on top is worth another 18-22 points, and the gap grows with the share
  of temporary events (no-aspect stays ~.69 while clock falls from .91 to .87; flat falls
  from .46 to .34).
- Out-of-order ingestion had no measurable effect in this design. That is a negative
  result: the manipulated variable that matters is aspect, not arrival order.

## C. Plan-compiled execution vs direct reading

A question needs `k` conditions. The direct reader recalls each condition with p=.85 and
when it misses one, guesses a plausible wrong answer 70% of the time. The plan compiler
extracts each condition with accuracy q; validation rejects invalid plans (abstain).
`plan no validation` executes the same plan without the rejection check.

| conditions | extract acc | direct acc | direct wrong | plan acc | plan abstain | plan-no-validation wrong |
|---|---|---|---|---|---|---|
| 1 | 0.75 | 0.851 | 0.105 | 0.750 | 0.250 | 0.074 |
| 1 | 0.90 | 0.851 | 0.105 | 0.899 | 0.101 | 0.030 |
| 1 | 0.97 | 0.851 | 0.105 | 0.969 | 0.031 | 0.009 |
| 2 | 0.75 | 0.723 | 0.195 | 0.561 | 0.439 | 0.131 |
| 2 | 0.90 | 0.723 | 0.195 | 0.809 | 0.191 | 0.057 |
| 2 | 0.97 | 0.723 | 0.195 | 0.940 | 0.060 | 0.018 |
| 3 | 0.75 | 0.613 | 0.269 | 0.421 | 0.579 | 0.173 |
| 3 | 0.90 | 0.613 | 0.269 | 0.729 | 0.272 | 0.081 |
| 3 | 0.97 | 0.613 | 0.269 | 0.913 | 0.087 | 0.027 |
| 4 | 0.75 | 0.521 | 0.335 | 0.316 | 0.684 | 0.205 |
| 4 | 0.90 | 0.521 | 0.335 | 0.657 | 0.343 | 0.104 |
| 4 | 0.97 | 0.521 | 0.335 | 0.886 | 0.114 | 0.034 |
| 6 | 0.75 | 0.378 | 0.437 | 0.178 | 0.822 | 0.247 |
| 6 | 0.90 | 0.378 | 0.437 | 0.532 | 0.468 | 0.140 |
| 6 | 0.97 | 0.378 | 0.437 | 0.832 | 0.168 | 0.051 |

- At q=.90 and q=.97 the plan wins accuracy at every condition count (at q=.90: .90
  vs .85 at k=1, .53 vs .38 at k=6). At q=.75 it loses at every count and becomes an
  abstention machine (.25-.82 abstention).
- Validation is what buys the zero wrong-answer rate; without it the plan's wrong rate is
  still below the direct reader's at high q, but no longer zero.
- The crossover is the falsifiable part: measure condition-extraction accuracy on Rebar
  before building the executor.

## D. Answer-act policy

Cases are answerable, conflicted (no unique answer) or unanswerable. Forced answering
always emits the top candidate; threshold abstains below confidence .45; the four-act
policy answers, updates, clarifies or abstains by preconditions. Utility: correct +1,
wrong -1, abstain 0; a lenient judge adds .2 for clarify and .5 for clarifying a true
conflict.

| conflict rate | judge | force util | threshold util | four-act util | force wrong | four-act wrong |
|---|---|---|---|---|---|---|
| 0.05 | strict | 0.312 | 0.311 | 0.426 | 0.344 | 0.184 |
| 0.05 | lenient | 0.312 | 0.311 | 0.448 | 0.344 | 0.184 |
| 0.20 | strict | 0.160 | 0.166 | 0.346 | 0.420 | 0.157 |
| 0.20 | lenient | 0.160 | 0.166 | 0.434 | 0.420 | 0.157 |
| 0.40 | strict | -0.043 | -0.028 | 0.239 | 0.521 | 0.121 |
| 0.40 | lenient | -0.043 | -0.028 | 0.415 | 0.521 | 0.121 |

- With genuinely unresolved conflicts, four-act wins on utility (.24-.45 vs -.04-.31 for
  forced answering) and cuts the wrong-answer rate to .12-.18 from .34-.52.
- The first version of this simulation, where conflicted cases were still usually
  answerable by one value, had forced answering winning at every conflict rate. The
  boundary condition is conflict solvability: the action policy helps only when forcing a
  single answer is usually wrong. That must be measured on Rebar's rows, not assumed.
- Under exact match the clarification credit disappears; the policy's advantage shrinks
  or reverses. This is why C4/C10 predictions are judge-dependent.

## What the simulations do not show

- No Rebar model, reader, retrieval index or LongMemEval row was used.
- Noise models and utility weights are assumed, not estimated from Rebar.
- The admission labels are synthetic; the plan executor is idealized; the clock readers
  are rules. The results transfer as orderings and crossovers, not as effect sizes.
