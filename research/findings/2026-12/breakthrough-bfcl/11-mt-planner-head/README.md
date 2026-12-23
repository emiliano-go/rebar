# Multi-turn planner head: can a learned organ beat the hand matcher?

Date: 2026-12-23. Branch `opt/bfcl-mt-model`, worktree
`/data/agent-work/wt-bfcl-mt-model`, based on master.

## Question

BFCL v3 multi-turn scores 52/800 (6.50%) with the symbolic agent
(`tool_system/bfcl_mt_agent.py`): base 20, miss_func 5, miss_param 8,
long_context 19. Most first failures are method mistakes, not missing
turns. Can a head trained on Savant multi-turn rows - the existing
`FunctionPlannerHead` plus the `MethodSelector` machinery, with the
previous tool result in its prompt - do better?

## What was built

- `organ/mt_plan.py`: `compose_query` (the one multi-turn prompt shape),
  `MTMethodSelector`, `MTPlanner` (selector shortlist + planner head).
- `training/mt_planner_data.py`: normalises the three Savant context
  spellings, shortlists the catalogue, keeps `eval_guard`.
- `training/train_mt_planner.py`: leave-one-source-out training of the
  selector and the head over the frozen ModernBERT encoder.
- `tool_system/bfcl_mt_agent.py`: `_mt_turn_plan`, an opt-in
  (`REBAR_MT_PLANNER=1`) fallback that only runs on a turn the symbolic
  planner left empty, only when no method-bearing request is pending, and
  only after an `Env.snapshot` replay of the proposal runs cleanly.

## Held-out source (Savant, leave-one-source-out, 6 epochs)

| held-out | selector top-1 | call EM | tool EM | args acc |
|---|---|---|---|---|
| multi_turn | 74.4% | 44.9% | 65.5% | 9.8% |
| multiturn_a | 73.7% | 37.8% | 63.2% | 15.5% |
| multiturn_b | 44.7% | 17.4% | 46.4% | 10.8% |

The selector alone is the stronger half; the pointer head binds only a
minority of arguments exactly.

## BFCL measurements (official checker, mpmath, all 800 rows)

| run | score | notes |
|---|---|---|
| baseline | 52/800 | 6.50% |
| learned fallback on | 52/800 | zero loss, zero gain; 28 accepted plans, 4 exact turns |
| selector picks method + agent args | 52/800 | 84 calls executed, no episode converted |
| oracle: gold fallback call, pending guard | 64/800 | +12 ceiling |
| oracle: gold fallback call, no pending guard | 88/800 | +36 ceiling |
| oracle: gold method, agent args | 73/800 | +21 ceiling |
| oracle: abstain on empty-gold turns | 47/800 | abstention is worse than acting |
| selector veto (top-1/2/3) | 4-15/800 | any broad selector override is destructive |

Offline at the fallback points (554 turns): selector any-gold@8 is 55%,
the head binds the right call exactly 9 times, and only 38% of gold calls
have every argument value literally present in turn text + last result +
state - the rest need computation or state the prompt does not carry.

## Why it does not beat the matcher

1. The intervention is too local. Even a perfect fallback call converts at
   most 36 episodes because most failing episodes fail on several turns;
   one corrected turn rarely makes the whole episode valid.
2. The head is shortlist- and copy-bound. The selector misses the gold
   method 45% of the time at these points and the pointer cannot compute a
   value that is not in the prompt.
3. Broad overrides do not work either. The selector's top-1 against the
   turn's gold names is 53% vs the matcher's 25%, but overriding always
   lowers the official score (52 -> 4-19): the hand matcher's choice is
   often a precondition or auxiliary call that the checker's state and
   response comparison accepts, and replacing it breaks the sequence.

## What would change the answer

- More multi-turn training rows (2,000 total, 1,561 after `eval_guard`),
  or sequence-level training rather than per-call exactness.
- A value source for arguments that are not literal copies: state lookup
  and arithmetic are where the pointer head loses the call.
- Improving the non-fallback turns: the hand matcher's first-turn method
  choice, not the empty turns, is where the 800-row score is lost.

## Second round: non-fallback turns

After the empty-turn result, the same selector/head was applied to the turns
the matcher *does* plan, with completeness and snapshot-replay gates:

| run | score |
|---|---|
| baseline | 52/800 |
| gated override when the matcher has no method | 19/800 |
| gated override when matcher score < 6 | 17-18/800 |
| rerank inside the matcher's top-6 | 21/800 |
| oracle: keep methods, force gold arguments | 74/800 (+22) |
| oracle: keep arguments, force gold methods | 73/800 (+21) |

The oracle rows are the important ones: perfecting *one* axis caps the score
at 9.1-9.3%, below 10%. The learned overrides do not even reach the baseline,
even when the replacement plan is complete and replays cleanly, because the
hand matcher's method choice is coupled with the expert planner that fills
its arguments - a "better" method from the selector loses those arguments.

State conditioning is a real but bounded lever: including the full mock-API
instance state in the copy context raises the share of gold calls whose every
argument value is literally present from 38% to 56% (per-value 49% -> 74%),
so the remaining values still need computation or inference the pointer
cannot do.

Honest bound for this data and encoder: a model that perfects only method or
only arguments tops out at ~9.2%; the empty-turn fallback tops out at 11.0%
(88/800) and is 8.0% with the pending guard. No measured learned policy beat
52/800, so there is no zero-loss gain to commit.

## Third round: sequence-level joint model

The head was retrained for whole turns instead of single calls: the 1,561
usable multi-turn rows plus 589 synthesised two-call turns (pairs of rows
sharing one catalogue) and 500 contextual no-call rows (Savant irrelevance
with a conversation context), with `max_calls=3` and the same shortlist.
`training/mt_planner_data.synthesise_multicall` / `context_nocall_rows`
build the extra rows; `training/train_mt_planner.py --multicall
--nocall-source` trains them.

| run | score | delta |
|---|---|---|
| baseline | 52/800 | - |
| joint sequence model at empty turns | 53/800 | +1 (miss_param 8 -> 9), zero lost |
| same, pending guard removed | 53/800 | no extra gain |

The model accepted 33 plans and produced 5 exact turns across the 800
episodes; one of them converted an episode. The oracle ceiling for this
intervention is 88/800, so reaching 10% would need roughly 140 exact turns
at the observed conversion rate - about 28x the measured exactness.

The trained checkpoint is a local artifact (`/data/agent-work/tmp/
mt_planner_seq.pt`, `*.pt` is not tracked); the selector is saved beside it
as `mt_planner_seq.selector.npz`.
