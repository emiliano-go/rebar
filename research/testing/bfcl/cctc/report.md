# CCTC on official BFCL v3: simple, parallel and live categories

Date 2026-12-21. Worktree `/data/agent-work/wt-test-bfcl-cctc`, branch
`research/bfcl-cctc`, based on `master` `2625118d`. CPU only (16-core x86_64),
no model server, no GPU, no BFCL data in training, no scorer edits, no push.

Follow-up to [candidate 2 of the super-gap hybrid findings](../../findings/2026-12/super-gap-hybrid-systems/02-contract-carrying-tool-calls.md)
(prior hand-binder measurement: 54/400 = 13.5% exact args, 448/1156 = 38.8%
argument recall, 38.3% text-grounded oracle, 24/400 provenance FSM).

## What was tested

A clean general implementation of contract-carrying tool calls:

1. **Contract compiler** - JSON-style function schema to typed fields (base
   type, enum, bounds, default, units, nested object paths) plus cross-field
   invariants (`ordered:start:end`, bounds, enum closure).
2. **Derivation ledger** - every argument value is a typed derivation: source
   span, unit conversion, enum closure, range, boolean polarity, date grammar,
   number word, symbolic copy, entity span, anchor text, declared default,
   ordered residual or type default.
3. **Learned slot binder** - a 34-feature ranker over
   (field, derivation, context), a 24-hidden-unit tanh MLP, trained only on
   synthetic utterances generated from synthetic schemas.
4. **Repair planner** - required slots are always emitted (nearest compatible
   residual, then type default); optional slots are omitted unless certified.
5. **Certificate** - per-argument derivation chain with level, kind, checker,
   source offsets and value, emitted with every call.
6. **Call planner** - lexical function selection, clause segmentation,
   parallel-instance expansion (conjoined competing values, `respectively`
   zipping, continuation/repeat overrides).

Code: `research/prototypes/bfcl-cctc/`
([cctc.py](../../prototypes/bfcl-cctc/cctc.py),
[synth.py](../../prototypes/bfcl-cctc/synth.py),
[train.py](../../prototypes/bfcl-cctc/train.py),
[run_official.py](../../prototypes/bfcl-cctc/run_official.py),
[diag_coverage.py](../../prototypes/bfcl-cctc/diag_coverage.py),
[test_cctc.py](../../prototypes/bfcl-cctc/test_cctc.py)).

## Official score

Harness: `bfcl_eval` 2025.6.11 (the last v3 evaluator), bundled official data
and possible-answer files, the unmodified official `ast_checker` driven through
the official `ast_file_runner`; only the model-output decoding step is ours
(CCTC already emits the decoded AST). Categories: `simple`, `parallel`,
`live_simple`, `live_multiple`, `live_parallel`, `live_parallel_multiple`.
Multi-turn was not run, so the official *overall* is not computed; the
aggregates below are the official formulas restricted to the categories run.

| category | hand binder | learned binder |
|---|---|---|
| simple (400) | **82 = 20.50%** | **83 = 20.75%** |
| parallel (200) | **14 = 7.00%** | **10 = 5.00%** |
| live_simple (258) | **21 = 8.14%** | **19 = 7.36%** |
| live_multiple (1053) | **102 = 9.69%** | **64 = 6.08%** |
| live_parallel (16) | **0 = 0.00%** | **0 = 0.00%** |
| live_parallel_multiple (24) | **0 = 0.00%** | **1 = 4.17%** |

Official-formula aggregates restricted to these categories:

| aggregate | hand | learned |
|---|---|---|
| non-live subset (mean of simple, parallel) | 13.75% | 12.88% |
| live subset (count-weighted) | 9.10% | 6.22% |
| mean(non-live, live) | **11.43%** | **9.55%** |

Reference (not rerun here): the Rebar model harness on the same official rows
scored simple 59.00%, parallel 7.50%, live_simple 18.22%, live_multiple 18.33%,
live_parallel 0.00%, live_parallel_multiple 4.17% in
[the BFCL args/live findings](../../findings/2026-12/super-gap-bfcl-args-live/README.md).
CCTC is a deterministic binder without the model, so only the parallel rows are
comparable; it is far below Rebar on the categories that need open-vocabulary
argument extraction.

## Argument accuracy

Gold arguments matched by at least one emitted argument with an acceptable
value, and precision over emitted arguments:

| arm | gold args hit | emitted args | emitted precision |
|---|---|---|---|
| hand | 2180/7626 = **28.6%** | 7026 | 31.0% |
| learned | 2032/7626 = **26.6%** | 6877 | 29.5% |

Per category (hand): simple 425/1159 = 36.7%, parallel 754/1480 = 50.9%,
live_simple 154/712 = 21.6%, live_multiple 809/4019 = 20.1%, live_parallel
17/111 = 15.3%, live_parallel_multiple 21/145 = 14.5%.

The gap between 28.6% argument recall and 7-20% exact-call score is the
conjunction: one wrong or extra argument invalidates the call, and the checker
also rejects unexpected parameters.

## Certificates

Calibration of emitted arguments against gold (hand binder):

| level | fields | hit | rate |
|---|---|---|---|
| C0 anchored | 3131 | 746 | **23.8%** |
| C1 typed derivation | 1698 | 930 | **54.8%** |
| C2 ordered residual | 214 | 90 | **42.1%** |
| C3 type default | 1977 | 12 | **0.6%** |

The assumed order C0 > C1 > C2 > C3 is **wrong again**: a typed derivation (C1)
is twice as accurate as an explicit anchor (C0), and a positional residual (C2)
beats C0. By kind:

| certificate kind | fields | hit rate |
|---|---|---|
| C1 enum closure | 658 | **77.4%** |
| C1 boolean polarity | 198 | 66.7% |
| C1 unit conversion | 346 | 56.7% |
| C0 source span | 997 | 50.7% |
| C2 ordered residual | 210 | 42.4% |
| C1 entity span | 332 | 17.8% |
| C0 entity span | 1572 | 13.6% |
| C1 date grammar | 72 | 8.3% |
| C0 anchor free text | 562 | **5.0%** |
| C1 list | 39 | 2.6% |
| C3 type default | 1977 | 0.6% |

So the certificate must be keyed by *how* the value was derived, not by a
single trust level: enum/boolean/unit derivations are trustworthy, entity
spans and anchor free text are not. The learned binder changes the mix
(C0 27.5%, C1 46.5%, C2 44.8%, C3 0.7%) but not the conclusion.

## Derivation coverage (prediction P1)

For each gold argument, does the ledger contain at least one derivation whose
value the checker would accept? (Diagnostic only; gold is read to measure, not
to select.)

| category | coverage |
|---|---|
| simple | 698/1159 = 60.2% |
| parallel | 1026/1480 = 69.3% |
| live_simple | 394/712 = 55.3% |
| live_multiple | 2392/4019 = 59.5% |
| live_parallel | 48/111 = 43.2% |
| live_parallel_multiple | 97/145 = 66.9% |
| **all six** | **4655/7626 = 61.0%** |

By schema type: boolean 85.2%, integer 67.8%, string 58.9%, number 52.2%,
array 19.1%, object 2.8%. P1 predicted >=90% admissible gold arguments and was
falsified (threshold: below 80% falsifies). Arrays and nested objects are the
largest derivation holes; strings are next.

## Runtime

Single process, CPU, including contract compilation, ledger, scoring and
planning per instance:

| arm | total | mean | p50 | p95 |
|---|---|---|---|---|
| hand | 10.98 s for 1951 instances | 5.63 ms | 3.61 ms | 16.81 ms |
| learned | 15.08 s for 1951 instances | 7.73 ms | 5.46 ms | 21.09 ms |

The MLP roughly doubles binder latency; both are far below any model-based
harness.

## Failures

Official error types (hand binder): `value_error:string` 733,
`multiple_function_checker:wrong_count` 336,
`parallel_function_checker_no_order:wrong_count` 165,
`simple_function_checker:wrong_func_name` 127,
`simple_function_checker:wrong_count` 124, `value_error:others` 102,
`parallel_function_checker_no_order:cannot_find_match` 61,
`simple_function_checker:missing_optional` 41,
`value_error:list/tuple` 22, `simple_function_checker:missing_required` 7,
`type_error:nested` 5, `value_error:dict_key` 4, `type_error:simple` 2,
`value_error:list_dict_count` 2, `simple_function_checker:unexpected_param` 1.

The three dominant failure families are:

1. **Wrong argument value** (string 733 + others 102): entity slots, arrays,
   dates and nested objects. The value is usually a grounded span but the
   wrong one (C0 entity 13.6%).
2. **Wrong call structure** (336 + 165 + 124): too many or too few calls,
   mostly in `multiple`/`parallel`, where the exact count is required. Our
   parallel rows are almost all count failures (parallel 14/200, live_parallel
   0/16, live_parallel_multiple 0/24).
3. **Wrong function** (127): lexical function selection picks a sibling
   function in multi-function rows.

`missing_optional` is the learned binder's distinctive new failure (104 vs
41): it drops optional arguments the checker expected.

## Predictions

- **P1 (coverage) falsified**: 61.0%, not >=90% (threshold 80%).
- **P2 (binder) falsified**: the synthetic-trained ranker adds +0.25 pp on
  simple but loses 2.88 pp on the live subset and 1.88 pp on the restricted
  overall (predicted >=10 points). On its own synthetic dev set it does improve
  exact calls from 58.3% to 72.9%, so the failure is transfer, not fitting.
- **P3 (abstention) unmeasured**: irrelevance categories were not in scope.
- **P4 (certificate monotonicity) falsified**: C1 54.8% > C2 42.1% > C0 23.8%
  > C3 0.6%.

## Comparison with the earlier prototype

The earlier hand binder was measured at 54/400 = 13.5% on simple with a local
grader. The official checker now gives 82/400 = 20.5% for the generalised hand
binder, while argument recall is comparable (36.7% now vs 38.8% before). The
gain in exact calls with flat recall comes from emitting fewer uncertified
optional arguments (precision 31.0% vs the old always-emit policy), which the
strict checker rewards. The earlier 38.3% oracle was call-level literal
presence; the 61.0% coverage here is argument-level across six categories and
includes typed derivations, so the two are not directly comparable.

## Recommendation

Do not promote the synthetic-trained slot binder: it wins on its own
distribution and loses on the official live distribution. Keep the hand
binder as the CCTC arm.

The measured binding constraints are, in order: (1) derivation coverage
(61%, with arrays 19% and objects 3%), (2) call structure and function
selection (wrong count is the largest structural error), (3) entity-slot
precision. A learned ranker over the current candidate set cannot fix any of
these - the candidates are often not there, and the ranker is not the error
source. The next useful experiment is a call-count/function-selection planner
trained on synthetic multi-request utterances, plus array/object derivations;
both are general, both are measurable on this harness.

## Residual

- Only 6 of the 17 official v3 categories were run; multi-turn and relevance/
  irrelevance were not, so there is no official overall score.
- The subset aggregates are restricted reproductions of the official formulas,
  clearly labelled, not the leaderboard number.
- Function selection is lexical and hand-written, not the learned organ.
- Parallel expansion is a segmentation heuristic; exact call count remains the
  main parallel failure.
- The learned binder is a 24-hidden-unit MLP over 34 hand-designed features,
  not a Rebar-family transformer; it is a fair test of the synthetic-training
  hypothesis, not of the full proposed architecture.
- The synthetic dev set is generated by the same generator as training data;
  it measures fit and generalisation within that distribution, not transfer.

## Commands and exits

```
# worktree
git worktree add -b research/bfcl-cctc /data/agent-work/wt-test-bfcl-cctc HEAD   # exit 0

# tests
cd research/prototypes/bfcl-cctc
TMPDIR=/data/agent-work/tmp /data/agent-work/bfcl-venv/bin/python -m unittest test_cctc
# Ran 15 tests ... OK                                                            # exit 0

# synthetic-only training (no BFCL path in the program)
TMPDIR=/data/agent-work/tmp /data/agent-work/bfcl-venv/bin/python train.py --out weights.json
# train rows (8435, 34) pos 4203 neg 4232
# dev hand    call_exact 0.5825  field_acc 0.6927
# dev learned call_exact 0.7288 (blend 0.1)  field_acc 0.7925                # exit 0

# official measurement of both arms
TMPDIR=/data/agent-work/tmp /data/agent-work/bfcl-venv/bin/python \
  run_official.py \
  --categories "simple parallel live_simple live_multiple live_parallel live_parallel_multiple" \
  --arms hand,learned \
  --json research/testing/bfcl/cctc/results.json \
  --score-dir research/testing/bfcl/cctc/score
# hand    simple 20.50% ... overall_over_run_subset 0.1143
# learned simple 20.75% ... overall_over_run_subset 0.0955                 # exit 0

# coverage diagnostic
TMPDIR=/data/agent-work/tmp /data/agent-work/bfcl-venv/bin/python diag_coverage.py
# all six 4655/7626 = 61.0%                                                 # exit 0
```

Result files: [results.json](results.json), official per-category score files
under [score/](score/), coverage detail in
[coverage.json](../../prototypes/bfcl-cctc/coverage.json), binder weights in
[weights.json](../../prototypes/bfcl-cctc/weights.json).
