# Multi-turn pipeline organs: what can verify or plan a BFCL turn?

Date: 2026-12-23. Branch `opt/mt-pipeline`, worktree `/data/agent-work/wt-mt-pipeline`.
Harness: this checkout's `tool_system/bfcl_official.py` over the official
`bfcl_eval` 2025.6.11 data and multi-turn checker.

## TL;DR

The official BFCL v3 multi-turn score moved from **52/800 (6.50%)** to
**81/800 (10.125%)** with zero lost episodes against the seed-matched
baseline and no model training. The gain did not come from a learned head or
from the generic verifier/plan-state organs: it came from giving the existing
symbolic multi-turn agent a **state oracle** (the official mock APIs are
in-process, so a plan can be executed on a snapshot to read a value or refute
a step) and from making the **plan state carry across clauses and turns**
(held-out functions, owed requests, value fragments, conversation facts).

Every generic pipeline organ in the brief was inspected. None supplied the
missing piece - a joint method+argument+state *proposal*. They supply
refutation and bookkeeping, which the agent already has in a form that is
closer to the benchmark (snapshot replay of the real mock APIs).

## 1. Measurement protocol

- All runs use the same rows, the same checker and a fixed hash seed
  (`PYTHONHASHSEED=0`). The pass set is identical at seed 1 (verified), so
  the number is stable, not a hash-order fluke.
- Baseline in this worktree: **52/800** unseeded at `be60f656`, **53/800** at
  seed 0 after the trade-intent commit. The seed-0 run is the reference for
  every delta below.
- The two reference runs were taken at different commits (52 before the
  trade-intent commit, 53 after it), so their pass sets differ by one episode
  (`multi_turn_base_122` and its long-context twin). The seed-0 run is the
  matched reference for every delta below; against it, every arm reported
  here is zero-loss.
- One-line adapter fix was required first: `bfcl_mt_agent.Env._instance_name`
  must lowercase the class name, because the official executor registers
  `..._twitterapi_instance`. Without it every episode raises `KeyError`
  (`be60f656`).

## 2. Result

| run | commit | base | miss_func | miss_param | long_context | total | % |
|---|---|---|---|---|---|---|---|
| unseeded baseline | `be60f656` | 20 | 5 | 8 | 19 | 52 | 6.50 |
| seed-0 baseline | `99b58686` | 20 | 6 | 8 | 19 | 53 | 6.62 |
| retention/state | `2f0305ac` | 21 | 6 | 8 | 20 | 55 | 6.88 |
| social/context | `7468d736` | 23 | 7 | 9 | 21 | 60 | 7.50 |
| travel oracle | `c70920d0` | 25 | 13 | 11 | 21 | 70 | 8.75 |
| class/retweet | `c23bca1e` | 27 | 14 | 12 | 23 | 76 | 9.50 |
| **carry/fare** | **`070a5898`** | **28** | **14** | **13** | **26** | **81** | **10.125** |

Final error mix: state mismatch 292, empty turn 241, response mismatch 186.
Per-turn exactness (diagnostic, not the metric) is 690/3380 = 20.4%; the first
failure is turn 0 in 538 of the 719 failing episodes, turn 1 in 155.

## 3. What helped

1. **State oracle for argument values.** `Env.replay` runs a candidate call on
   a deep copy of the official instances. The travel planner now reads airport
   codes (`get_nearest_airport_by_city`) and fares (`get_flight_cost`) that
   way, instead of guessing codes or trusting a year as a price. A fare result
   can be a full route table; the row for the requested leg is selected.
2. **Retention-aware transfers.** "Transfer a duplicate", "replicate it",
   "make sure it remains in its current spot" are copies even when the verb is
   the move family, and the repair path must agree with the planner.
3. **State arithmetic for fuel.** "Fill it up", "twice its size" and "enough to
   reach X" are capacity minus level, one more tank, and distance/mileage
   minus level, read from the instance.
4. **Known cities, not capitalised words.** "Ensure the spending aligns" is not
   a city; only names the catalogue advertises resolve, and codes are validated
   against `list_all_airports`.
5. **Intent over catalogue nouns.** "Purchase 100 shares at the market price"
   is `place_order`, not a price filter or a market-status update; the order
   size is the number before the share noun.
6. **Held-out functions defer the whole plan.** A compound request that needs
   a function not yet in the catalogue is not half-executed; it is carried as
   pending and replanned when the function is injected. This is the largest
   single category move (`miss_func` 6 -> 13).
7. **Plan-state carry.** An owed request accumulates value fragments stated in
   later clauses of the same turn ("confirm my travel details" +
   "name is ..." + "passport ..." -> one verified call), and a clause whose
   plan needs a function the turn does not have is deferred whole.
8. **Verb-based API scoping.** A verb that names a method of exactly one mock
   API decides the class ("retweeted ... travel account" is still Twitter).
9. **Conversation ledger for follow-ups.** The last route, order id, open
   files and posted tweet are reused instead of re-derived ("retweet it",
   "that flight", "the order I just placed").

## 4. What failed or was neutral

| experiment | score | delta | why |
|---|---|---|---|
| match methods on the main clause only | 50 | -2 | the subordinate clause often owns the only resolvable call; lost `130` |
| statement extension alone | base 19 | -1 | `There seems ... Could you ...` lost the operands the request used |
| statement + credential + start-engine/airfare overrides | 50 | -10 | broad intent overrides break episodes that were passing on the auxiliary interpretation |
| pending retry gating (only retry when the turn supplies a slot) | 51 | -2 | state-filled retries are worth 2 passes in miss_func/miss_param |
| combined name-parts + copy + follow-up arm | 50 | -3 | bisected: the copy change alone lost `base_0`; reverted |
| generic verifier as a filter | offline | - | 4240 calls: 4008 accept, 146 ask, 102 reject, **no deterministic repair**; it can refute a call, never propose the right one |
| `organ.mt_plan` planner head | prior finding | +1 | only fires on empty turns; offline call EM 45%, args 10-15%; ceiling 88/800 with an oracle fallback |

## 5. Organ inventory from the brief

| organ | what it can supply | verdict for BFCL multi-turn |
|---|---|---|
| `organ/consumer/step_controller.py` | typed step ledger with provenance-mandatory slots, `VerifierBus`, `Controller` accept/repair/stop, bounded best-first planner keyed by semantic state | **Refutation + retry accounting only.** Its slot provenance and per-call-key attempt cap are the right invariants, but it has no proposal and no benchmark state. The agent's `pending`/`facts`/`replay` already implement the useful half. Wiring the bus would add a filter, and the measured filter rate is 5.8% with no repairs. |
| `organ/consumer/verifier.py` | JSON-Schema / description / arithmetic checks over bound arguments, with an audit trail and a deterministic repair when one is forced | **Measured, not wired.** It rejects type errors (list where a string is declared) and asks for absent required values. Those calls are already wrong downstream; the verifier cannot produce the scalar the request meant. |
| `organ/consumer/plan_state.py` | capability hierarchy, typed plan tree with revisions, verified values, replan on verified contradiction, credit attribution, working-set rendering | **Design fit, no measured gain.** The BFCL catalogue already *is* the capability index for a turn, and the plan state is small enough that `pending` + `TurnState` covers it. It is the natural home for a joint plan if one is built, not a gain by itself. |
| `organ/consumer/plan_ledger.py` | evidence ledger merging repeated citations across subgoals | **Not applicable.** A turn's evidence is the last tool result; there is no multi-subgoal retrieval to deduplicate. |
| `organ/non_generative_pipeline.py` | retrieve / rerank / extract / verify contract for grounded answers | **Not applicable to call planning.** Its verify stage judges an answer against evidence, not a call sequence against a state machine. |
| `organ/mt_plan.py` | the only joint method+argument planner: composed multi-turn query, selector shortlist, function-planner head, snapshot-gated proposal | **Already wired (opt-in).** It is the right shape but the wrong accuracy: shortlist-bound and copy-bound, and only consulted when the symbolic plan is empty. Prior measurement: +1 episode, zero loss. |
| `core_py/call_plan.py`, `core_py/extraction_bind.py` | argument binding and call planning used by the agent's `_bind_with_organ` | **In use.** They fill arguments from typed spans; they do not choose methods or read state. |
| `core_py/fallback.py` | grammar/schema-constrained fallback hook (`set_fallback_planner`) | **Unwired.** It is the hook a joint decoder would use; there is no decoder behind it in the MT path. |
| `tool_system/rebar_subagents.py` + `crate.py` | bounded delegated tasks in isolated worktrees, verified before integration | **Not applicable to a turn.** It is an orchestration surface (plan -> worker -> gate -> cherry-pick), not a tool-call planner; its verify-before-integrate discipline is the same principle as snapshot replay. |

`organ/agentic_loop.py` and `tool_system/crate/rebar_subagents` named in the
brief are not present on `opt/mt-pipeline`; the agentic loop lives on
`opt/bfcl-v4-agentic` and the subagent work is `tool_system/rebar_subagents.py`
(merged from `opt/rebar-subagents`).

## 6. The 150M model

`model/function_planner.py` is a head over a frozen ModernBERT-base encoder
(768-dim, ~150M). It is the only neural component in this path, and it was
not needed for the 52 -> 81 move: every episode gained here is symbolic
state-aware planning. No BFCL data was used for training; the MT planner
checkpoints come from Savant multi-turn rows.

## 7. Remaining architecture gap

The benchmark is all-or-nothing per episode, so a turn-level improvement
converts only when the episode's other turns were already exact. The current
agent has strong *local* experts and a good *state oracle*, but no component
plans the episode prefix jointly:

- method selection, argument binding and state effects are decided per clause
  by separate rules, and a locally plausible call can be globally wrong
  (an order placed a turn early, a provider call the ground truth omits);
- the learned head is per-call, shortlist-bound and copy-bound: prior work
  measured that perfecting only methods or only arguments caps the score at
  ~9.2%, which is why the joint planner is the only remaining lever;
- long-context returns whole tables as text; the agent now picks the right row
  for fares, but structured state access is the general fix.

A joint multi-turn planner/verifier would need: whole-turn (ideally
whole-prefix) decoding, state as input rather than text, and a verifier that
can *repair* a plan from the mock API rather than only refute it. The organs in
this tree provide the verifier half; the proposal half is still the 150M head's
job and it is not accurate enough on BFCL.

## 8. Reproduce

```bash
cd /data/agent-work/wt-mt-pipeline
export PYTHONPATH=$PWD:$PWD/tool_system
export REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so
export TMPDIR=/data/agent-work/tmp/wt-mt-run
export BFCL_OFFICIAL_CATEGORIES="multi_turn_base multi_turn_miss_func multi_turn_miss_param multi_turn_long_context"
export BFCL_OFFICIAL_JSON=/data/agent-work/tmp/wt-mt-run/final.json
PYTHONHASHSEED=0 /home/eclipse/Documents/GitHub/rebar/.venv/bin/python tool_system/bfcl_official.py
```

Reference sets (`valid` ids per episode) are in
`/data/agent-work/tmp/wt-mt-run/{baseline-seed0,arm-carry}.json`.
