# Parallel calls are an exact-count multiset problem, and Rebar never emits the set

**Claim.** Every BFCL parallel item requires at least two calls (mean 2.69,
max 8), and the AST checker rejects the whole item on a count mismatch before
checking any argument. A model that emits one perfect call scores zero. The
current 4-5% is consistent with roughly 30% joint per-call accuracy compounded
over 2.7 calls, so the fix is not "better tool choice" - it is planning the
required call multiset and binding each instance separately.

## Mechanism

- `ast_checker` routes any category containing "parallel" to
  `parallel_function_checker_no_order`, which first enforces
  `len(model_output) == len(possible_answer)` (`wrong_count`), then matches
  every gold call. There is no partial credit per instance.
- In `parallel`, one function is offered and every gold call uses it: the
  multiset is the same function repeated k times with different arguments.
- In `parallel_multiple`, 2.6 functions are offered on average and the calls
  mix them.

## Evidence

Measured from the official data (`/tmp/bfcl_scan/par.py`):

| Category | k mean | median | max | k=1 | duplicate function names | shared arg values across calls |
|---|---|---|---|---|---|---|
| parallel | 2.69 | 2 | 8 | 0% | 100% | 60.5% |
| parallel_multiple | 3.04 | 3 | 5 | 0% | 36.5% | 44.5% |
| multiple | 1.00 | 1 | 1 | 100% | 0% | 0.5% |
| simple | 1.00 | 1 | 1 | 100% | 0% | 0.2% |

Distribution in `parallel`: k=2 110, k=3 52, k=4 35, k=6 1, k=8 2. In
`parallel_multiple`: k=2 64, k=3 66, k=4 69, k=5 1.

A naive count of "and" / commas / "respectively" plus one equals k in only
15.0% (`parallel`) and 15.5% (`parallel_multiple`) of items - the count needs
semantic decomposition, not surface counting.

Paper evidence:

- W&D [2602.07359]: scaling width via intrinsic parallel tool calling improves
  deep-research accuracy and reduces turns; width/depth trade-off matters.
- ParaVT [2605.20342]: the "tool prior paradox" - inherited tool-use priors
  compete with the SFT output format during parallel RL; format reward and
  exploration need anchoring.
- ParaRecover [2609.12345]: 14 error types and 10,626 instances for parallel
  multi-turn recovery; error propagation across branches is the hard part.
- Looped LMs [2608.18171]: recurrent depth helps compositional, dependency-aware
  tool use more than isolated single calls.

## Why it matters for Rebar

Parallel is 2 of 5 non-live aggregates (0.67 overall points per +10 in each) and
currently near zero. The sequence that can work with rules:

1. Decompose the utterance into k sub-requests (entities, verbs, "respectively"
   pairing, one verb per conjunct).
2. Build a multiset plan keyed by `(function, bound_entity)`, not by function
   name - in `parallel` all calls share one name.
3. Bind arguments per instance from the entity pair, then check completeness
   (emitted count equals planned count, every planned instance covered).
4. Only then let the model fill residual slots.

Even at today's per-call accuracy, exact count calibration turns some
`parallel` items from 0 into passes; it also stops the failure mode where one
missing call wastes three correct ones.

## What transfers to 3M Rebar+rules, what does not

- Transfers: deterministic decomposition, multiset planning, completeness
  checking, per-instance binding.
- Transfers: a "count first" invariant - never emit a set unless the plan
  accounts for every call.
- Does not transfer: RL for parallel dispatch, multi-agent width scaling, video
  tool calling. At 3M the plan must be rules.

**Confidence:** high for the structure and checker; medium for the exact
accuracy decomposition. **Effort:** M.
