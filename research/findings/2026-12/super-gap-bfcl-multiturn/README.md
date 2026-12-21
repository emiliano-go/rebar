# Super-gap: BFCL v3 multi-turn

Date: 2026-12-20. Worktree `wt-super-gap-bfcl-mt` (detached at `ee83acb8`).
Prototypes: `research/prototypes/super-gap-bfcl-multiturn/`.
References: [`references.md`](references.md) (240 corpus papers + 50 added or re-verified).

## TL;DR

The official multi-turn baseline reproduces at **26/800 = 3.25%**
(`multi_turn_base` 9/200, `miss_func` 3/200, `miss_param` 5/200,
`long_context` 9/200). The new measurement in this report is that the loss is
not the first call but the **joint prefix**: turn 0 is exact on 38/200 episodes,
turns 0-1 on **4/200**, turns 0-2 on 2/200. An oracle probe on all 200 base episodes shows why
that matters: passing the gold calls for the first k turns gives 4.5%, 33.5%,
59.0%, 77.0%, 93.5%, 99.0%, 100% episode accuracy for k = 0..6. Every extra
exact prefix turn multiplies success.

Five candidates follow, ordered by evidence:

| # | Candidate | Mechanism | Status here | Number |
|---|---|---|---|---|
| C1 | **PXC** prefix-exact certificate | certify a turn before commit: obligation multiset, argument provenance, replay state-diff vs the request | prototyped (SCP layer) | MT base 9/200 both; turn exact 101 -> 121 (+19.8%) |
| C2 | **LPR** literal-preserving repair | never replace or drop a literal call; append only, and only when replay dominates | prototyped | replacement mode 0/5 vs 1/5 baseline; additive 9/200 (neutral) |
| C3 | **VSR** verifier-selected retrieval | BM25 top-k candidates + deterministic replay verifier | probe only | recall@3 56.9% vs parent top-1 46.4% (552 clauses) |
| C4 | **QOE** quantified obligation expansion | expand `all/each/every` into one call per state entity plus destination preconditions | evidence only | 65/191 first failures are missing-only; 9/38 after an exact turn 0 |
| C5 | **SPI** synthetic program induction | sample programs over the mock APIs, induce a clause -> plan compiler without benchmark gold | design only | none |

The honest summary: the plan layer raises per-turn exactness by a fifth and
moves **zero** episodes. That is the central empirical result and it changes
what to build next. The earlier local mechanism runs agree: on the full
official suite, WCCP leaves multi-turn at 3.25% (overall 29.07%), SATR 3.25%
(29.07%), SSR 2.88% (28.94%) and CMTP 2.75% (28.90%). Plan-layer certificates
have not moved this gate.

## 1. Setup

CPU-only, no model server, no GPU. The official `bfcl_eval` 2025.6.11 data and
checkers are used unchanged; the adapter is this checkout's `tool_system`
(`bfcl_official.py`, `bfcl_mt_agent.py`) driven through the official mock APIs.
Commands and exit codes are in section 5. Every variant is run on the same
rows, and each agent gets its own executor namespace, so numbers are paired
and no variant inherits another's state.

Two measurement tools were added:

- `oracle_probe.py`: substitutes the gold calls at selected turns and records
  whether the episode passes. Diagnostic only; no agent rule reads it.
- `retrieval_probe.py`: compares method rankers per clause against the method
  that the gold call uses.

## 2. Where the multi-turn loss is

### 2.1 The baseline

`multi_turn_base`, 200 episodes, 745 scored turns:

| metric | value |
|---|---|
| episodes valid | 9/200 (4.5%) |
| turn exact | 101/745 |
| error types | state mismatch 78, empty turn 61, response mismatch 52 |

Turn 0 alone: 38/200 exact, 56/200 with the exact function-name multiset, 40/200 with no call, 51/200 with extra calls, 68/200 with missing calls; 382 gold calls versus 361 emitted; of calls whose function matches, 112/154 have exactly the gold arguments.

### 2.2 Prefix attribution (oracle probe, all 200 episodes)

Gold at one turn only, then the agent:

| variant | pass |
|---|---|
| baseline agent | 9/200 |
| gold at turn 0 | 15/200 |
| gold at turn 1 | 22/200 |
| gold at turn 2 | 12/200 |
| gold at turn 3 | 14/200 |
| gold at turn 4 | 9/200 |

Gold prefix through turn k, then the agent:

| gold prefix | pass |
|---|---|
| k = 0 | 9/200 (4.5%) |
| k = 1 | 67/200 (33.5%) |
| k = 2 | 118/200 (59.0%) |
| k = 3 | 154/200 (77.0%) |
| k = 4 | 187/200 (93.5%) |
| k = 5 | 198/200 (99.0%) |
| k = 6 | 200/200 (100%) |

Two conclusions. First, fixing turn 0 alone buys little: the state is right but
the next turn is still planned wrongly (15/200). Second, by turn 2 the agent is
mostly competent; the entire gap is the first two turns. A mechanism that makes
the first three turns exact at gold level would move MT base from 4.5% to 59%.
That is the payoff function every candidate is aimed at.

### 2.3 The continuation cliff

Conditioned on an exact turn 0, the next turn is exact in only **4/38** cases.
The turn-1 failures are disjoint 14, missing-only 9, mixed 8, extra-only 3.
The agent can start a plan and cannot continue it. This is the single largest
term in the benchmark and it is not a state-replay problem: state is already
correct after an exact turn 0.

### 2.4 First-failing turn taxonomy (all 200)

| class | episodes |
|---|---|
| disjoint (no call in common) | 72 |
| missing only | 65 |
| mixed | 34 |
| extra only | 20 |
| one call away from exact | 56 |

Missing calls are as common as method errors. They are not one phenomenon: some
are quantified requests ("copy all text files"), some are chained reads ("first
document ... last line"), some are a dropped fragment of a compound sentence.

### 2.5 Ask turns

`miss_func` and `miss_param` each have 203 empty-gold turns. The model emits a
call anyway on **133/203** and **103/203** of them. Those calls are executed by
the checker (state is still compared later), so they are pure downside: the
turn cannot earn credit and the side effects can break the next turn. The
official irrelevance checker is not invoked for them, so asking is unscored.

A commit-or-ask prototype (plan the whole turn on a copy, commit only if every
clause is discharged) was run on the first 20 `miss_func` rows: 0/20 both arms,
turn exact 20/90 both, and the error mix moves from empty 13 / state 5 /
response 2 to empty 16 / state 2 / response 2. Suppression converts state corruption into empty turns
one-for-one; it only pays when suppression precision is high.

### 2.6 Retrieval headroom

552 turn-0 clauses with a gold method:

| ranker | top-1 | MRR | recall@3 |
|---|---|---|---|
| parent `match_method` | 46.4% | 0.464 | 46.4% |
| BM25 over docs | 38.8% | 0.520 | 56.9% |
| TF-IDF cosine | 39.1% | 0.521 | 56.3% |

The hand matcher has the best top-1 and no second choice. A retrieval front end
loses 7.6 points at k=1 but exposes the right method within three candidates
10.5 points more often. The opportunity is a verifier that converts 56.9%
recall@3 into top-1; without one, replacing the matcher is a regression.

### 2.7 What the measurements rule out

1. Turn-0-only fixes. The oracle says gold at turn 0 alone is worthless.
2. Per-turn accuracy as a proxy. A +20% turn-exact gain moved zero episodes.
3. Replacement repair. Overriding a confident literal plan with a
   higher-scoring speculative call lost the only passing episode on the 5-row
   test (0/5 vs 1/5). The parent's top-1 precision is better than retrieval's.
4. Blunt ask suppression. It trades state errors for empty-turn errors.

### 2.8 Relation to the prior findings

- `breakthrough-bfcl/02-multi-turn-state-replay` estimated state replay as the largest lever (54% of items have an observation-derived gold argument). Replay is now implemented in the stateful agent, and the residual is continuation exactness: 4/38 after an exact turn 0. The replay thesis was necessary and is now spent.
- `breakthrough-bfcl/03-ask-turns-earn-nothing` is confirmed: the ask turns are still unscored, and the agent still acts on them (133/203 in `miss_func`).
- `tool-calling/03-argument-provenance-state-ledger` predicted argument binding as the dominant bucket. At turn 0, 42/154 matched-name calls have wrong arguments and 69/200 episodes share no function with gold, so selection and binding are now comparable.
- `novel-tool-systems/01-04` (WCCP, SSR, SATR, CMTP) is the design base for PXC, LPR and QOE. Their official runs are the negative control: multi-turn 3.25% / 2.88% / 3.25% / 2.75% and overall 29.07% / 28.94% / 29.07% / 28.90%, against a 3.25% / 29.07% baseline. The new result is that a plan-layer certificate must include prefix exactness, not only plan validity, and that replacement repairs are dominated (C2).
- `research/testing/super-decode/provenance-fsm` compiled the argument ledger into the decoding grammar on 400 simple instances: args stayed at 24/400 for the baseline and the tolerant FSM, while requiring all slots to terminate raised args|exec from 18.1% to 57.5% but collapsed executions from 133 to 40. Strict provenance buys precision by spending recall, which is the same trade the ask-turn suppression makes in section 2.5.

## 3. What the corpus says

Forty-five papers are engaged with specific claims below (deep reads in the local
scans plus targeted abstract reads this sweep); the index has the rest.

**State is necessary and not sufficient.** StateAlign makes task state explicit
and trains state-contrastive decisions (95% of responses identify a missing value
but only 65% ask for it; BFCL v4 multi-turn 45.5 -> 55.2 on Qwen3-8B)
[2611.16304]. StateForge supervises the state diff rather than the text and
reaches 27.25 on BFCL v3 multi-turn at 4B [2611.38108]. LedgerAgent keeps a
training-free observation ledger and a deterministic controller that verifies
environment-changing calls against it (tau2 pass^1 35.8 -> 51.3) [2606.20529].
Ledger distils interaction history into execution state and gains 8 points of
SWE-bench Pass@1 [2608.00808]. All four put state in the right place; none
reports a large BFCL multi-turn jump from state alone. The local continuation
cliff is consistent: after an exact turn 0 the state is right and the plan still
fails.

**Transactions and prefix validity.** Cordon stages irreversible effects in
shadow state and commits a task-scoped transaction [2606.17573]. SSR, WCCP and
CMTP in the local corpus formalise batch commit, witness-carrying plans and
one-minimality. Prefix Executability shows that terminal success hides invalid
intermediate calls and that plan-conditioned executors can look better on
success while being worse on prefix reliability [2610.40444]. The measurement
here adds the missing piece: the prefix that matters is turns 0-1, and its
exactness is 2%.

**Speculation needs a verifier, and the verifier is the bottleneck.** SpecAgent
drafts with a weak model, grounds read-only steps in real observations, holds
the first mutating action and has a strong model verify the segment in one
prefill [2610.21463]. MCP-Cosmos simulates state transitions with a world model
before execution [2605.09131]. TSCG compiles JSON schemas into model-friendly
text and restores Phi-4 14B from 0% to 84.4% at 20 tools [2605.04107]. The
retrieval probe shows the candidate side is nearly solved (57% recall@3); the
selection side is not. My replay verifier selected `cat(.hidden_file)` over
`ls(a=True)` because crude observation overlap preferred it, which is exactly
the misspecified-verifier failure [2609.40027].

**Argument provenance.** SAP tags each argument with its source on FSM edges
[2609.06124]; ToolWeave plans with explicit parameter provenance and reports
39.75 vs 23.50 on BFCL v3 multi-turn [2605.12521]; SchemaShield-Lite repairs
schema errors (BFCL-200 0.580 -> 0.805) [2610.23342]; CGAP requires cited
argument sources in a PDDL plan [2610.41040]. The local baseline already binds
73% of matched-name arguments exactly, so provenance's marginal value is in the
remaining quarter and in the calls that are never emitted.

**Repair, recovery and the evaluator.** TwinCheck repairs one implausible call
with a negative twin (+13.2 pp on BFCL v4 multi-turn) [2609.26911]; CORA learns
repair from counterfactual rollouts [2612.07560]; SecondChance finds recovery is
rare (16% unaided, 27% with guidance) [2611.31586]. CAREFUL-Bench shows the
official multi-turn checker inspects only final state, that 322 of 734 base
reference turns act destructively without confirmation, and that a model that
asks is punished [2611.02978]. Asking Earns Nothing measures the same conflict
from the other side: 223 should-ask twins, 80.7% decision accuracy for the best
model, and one added line that raises the official score 13.5-23.5 points on
should-ask categories without changing decision accuracy [2610.04429]. A
repair layer on this evaluator is therefore not optimizing correctness; it is
optimizing replay compatibility. Additive repairs preserve the replayed
response list and the state trace; replacements do not.

**Small models and schema surface.** fastWorkflow reports working-memory limits
on multi-goal requests as the binding constraint for small conversational
models [fastWorkflow]. Adapting schemas to small models beats adapting the
models to schemas [2510.07248]; token-optimized notations change accuracy
[2605.29676]; calibrated schema pruning helps routing [2612.12523]; a list a
model may read is not a lookup [2612.15508]. At 3M parameters the planner must
be deterministic and the schema surface must be small; this is an argument for
compilation (C5) over learned ranking.

**Tool-call data synthesis.** Firefly generates verified calls from real APIs
[2605.17558], Data Turnstile is an open generation framework [2607.29250],
ToolLoop closes the loop with leakage control [2609.09072], MidTool targets
mid-training [2608.20314], FunReason-MT targets multi-turn synthesis
[2510.24645]. None of them induces a *deterministic* planner; they produce
training data for a model. SPI borrows their generators but not their learner.

**Credit assignment and RL.** SLCA-GRPO fixes cross-segment misattribution
[2609.29050], Critical-State RL identifies which states are trainable
[2609.24985], Coverage-not-Targeting argues dense coverage beats targeted
rewards [2609.02417], RC-GRPO conditions on rewards [2602.03025], ODFuse fuses
observation-dependent steps [2612.28010], and When the Loop Closes diagnoses
RLVR loops for small tool agents [2612.11854]. These are the training route the
owner cannot run here (no GPU), and their target - which step deserves credit -
is the same object as PXC's certificate.

**Tool graphs and discovery.** ToolGraph as a Q-function [2611.20569] versus a
negative result for tool-graph memory [2610.21571]; ToolSearcher scales
selection with RL [2609.30906]; Plan-or-Retrieve studies the ordering of
discovery [2610.19068]. The local retrieval probe is a small, model-free
instance of the same question and agrees with the "retrieve more, verify
better" reading.

**Derived conclusions.**

1. State-replay work has saturated: the remaining BFCL multi-turn gap is
   continuation planning, not state representation.
2. Plan-layer gains saturate against an all-or-nothing episode checker unless
   they raise *joint* prefix exactness.
3. Verifier quality, not candidate recall, is the binding constraint for
   speculative planning at this scale.
4. Missing calls are structural (quantifiers, chains), not lexical; they need
   plan expansion, not better matching.
5. Ask behaviour is unscoreable but its side effects are scored; the policy
   must be chosen by suppression precision.

## 4. Candidates

### C1 - PXC: prefix-exact certificate

**Claim.** A turn should be committed only with a certificate that it is exact
as a *prefix*: the obligation multiset is complete, every argument has a
provenance, and a replay of the plan on a copy of the world produces a state
diff that satisfies the request's goal atoms.

**Mechanism.**

1. Split the turn into obligations (clauses), not calls.
2. Plan each obligation against a shadow that already contains the earlier
   obligations' effects.
3. Certificate checks, in order: every obligation discharged or explicitly
   held; call multiset matches the obligation schema (no duplicate, no surplus
   write); each argument is `utterance`, `observation`, `state`, `default` or
   `computed`; replay is error-free; the state diff touches the entities the
   obligation names.
4. Commit the whole turn only if the certificate passes; otherwise hold it and
   keep the world untouched.
5. Record the certificate in the trace so the next turn can consume it.

**Novelty.** WCCP certifies a multiset and a dependency DAG before execution
but has no goal model and no cross-turn obligation object. CMTP certifies
minimality but not completeness against a request. SSR commits a batch
transactionally but takes the plan as given. LedgerAgent's controller verifies
calls against recorded facts and policies, not against a replayed state diff
and a request-derived goal. SpecAgent verifies a drafted segment with a strong
model; PXC has no model. Prefix Executability measures prefix reliability after
the fact; PXC makes it a commit condition. The combination - obligation-level
certificate + replay state-diff + cross-turn ledger - is the new object.

**Falsifiable predictions.**

| # | Prediction | Measurement |
|---|---|---|
| P1 | Joint prefix-2 exactness predicts episodes: pass rate given a certified prefix-2 is >= 3x the rate given a turn-0-only certificate | paired 200-row run |
| P2 | A layer that raises turn exactness but not joint prefix-2 exactness gains <= 2 episodes | this report: +20% turn exact, 0 episodes (supported) |
| P3 | Certificate acceptance and episode pass correlate at r >= 0.5 on held-out rows | first/second 100 split |
| P4 | Adding the goal-diff check rejects >= 30% of plans that replay cleanly but are irrelevant | shadow replay log |

**Prototype / Official.** SCP layer in `sg_agent.py`, all 200 base rows:
9/200 (baseline 9/200, same passing set), turn exact 101 -> 121. Ablations:
search off, additive repair only 101 -> 119; search on 121. The certificate as
implemented has no reliable goal model, which is why P1 is not yet satisfied.
Command and exit in section 5.

**Residual.** The goal model is the whole problem. A certificate without a way
to decide whether a state diff satisfies a request is just a well-formedness
check, and well-formedness is already high.

### C2 - LPR: literal-preserving repair

**Claim.** On scripted multi-turn checkers, repair must be additive and
literal-preserving. A call that the request asked for is kept even if replay
says it will fail; repairs are appended only when the replayed repair strictly
dominates the literal plan on goal satisfaction.

**Mechanism.**

1. Keep every parent call, in order. Never drop, reorder or replace.
2. Replay the plan; on failure, propose a repair from the API error.
3. Append the repair only if (a) it replays successfully and (b) it does not
   invalidate the literal call's response position.
4. Duplicate suppression is limited to exact duplicates whose effect is
   idempotent (read-only) or already present in the state.
5. Report the certificate delta, not just the final plan.

**Novelty.** TwinCheck, CORA and SATR all replace or coerce a call. Cordon's
transaction can roll back a batch, which on this checker would also remove
responses the ground truth replayed. LPR is the opposite policy and it is
justified by the evaluator's semantics, not by safety. No prior work
distinguishes additive from replacement repair as a scoring property.

**Falsifiable predictions.**

| # | Prediction | Measurement |
|---|---|---|
| P1 | Replacement repair is negative or zero on BFCL v3 multi-turn; additive repair is non-negative | paired 200-row runs |
| P2 | >= 50% of replacement repairs change the per-turn state diff | replay log |
| P3 | Additive repair raises turn exactness but <= 2 episodes unless it also completes a missing obligation | this report (supported for the first half) |

**Prototype / Official.** Always-replace search on the first 5 base rows: 0/5
versus 1/5 baseline (it replaced `ls(a=True)` with `cat(.hidden_file)` and
`echo(content='')`). Additive repair on 200 rows: 9/200, turn exact 119.

**Residual.** Additive repair cannot fix a wrong literal call, which is the
majority of failures. It is a floor-preserving component, not a solution.

### C3 - VSR: verifier-selected retrieval

**Claim.** Generate k method candidates by retrieval over the function docs, then select with a deterministic replay verifier that scores the *outcome* (observation relevance, state-diff relevance, provenance, cost), not the name.

**Mechanism.**

1. BM25 over name + description + parameter names/descriptions, top k = 3-5.
2. Bind arguments with the existing expert planners (they encode the domain rules) or the generic binder.
3. Replay each candidate on a shadow; keep error-free ones.
4. Score: observation overlap with the clause, state-diff overlap, fraction of
   arguments with a clause or observation witness, minus call count.
5. Accept only if the winner beats the parent plan by a margin; otherwise keep
   the parent. This is the LPR constraint applied to selection.

**Novelty.** ToolSearcher learns selection with RL [2609.30906]; Plan-or-Retrieve
studies ordering [2610.19068]; SpecAgent uses a strong model as verifier
[2610.21463]; LedgerAgent verifies policy compliance [2606.20529]; CGAP checks
plan conformance [2610.41040]. VSR uses the environment itself as the verifier
and a provenance-weighted outcome score, with no model and no training.

**Falsifiable predictions.**

| # | Prediction | Measurement |
|---|---|---|
| P1 | Selection accuracy = recall@3 x verifier precision; break-even against the parent's 46.4% top-1 is verifier precision 0.815 | retrieval probe + replay log |
| P2 | With verifier precision >= 0.85, turn-0 method selection rises >= 8 points | 200-row paired run |
| P3 | The provenance term is necessary: without it the verifier prefers state-sourced args over clause-sourced ones | ablation on 50 rows |

**Probe numbers.** 552 clauses: BM25 recall@3 56.9%, MRR 0.520; parent top-1
46.4%. No Official number yet because the verifier is the missing piece; the
first verifier version failed P3 (it chose `cat(.hidden_file)` over `ls(a=True)`).

**Residual.** A verifier that is only as good as string overlap cannot beat the
hand matcher. The next version needs a typed goal check (does the observation
answer the clause's question type?) rather than bag-of-stems overlap.

### C4 - QOE: quantified obligation expansion

**Claim.** A large class of missing calls is not a matching failure but a
cardinality failure: the request quantifies over state (`all text files`,
`each file`, `the first document`), and the planner emits one call or none. The
plan schema must be expanded against the live state before certification.

**Mechanism.**

1. Detect quantifiers and definites in the obligation: `all/every/each/both`,
   `the first/last`, plural nouns, `the <noun>` with no literal.
2. Resolve the scope: the directory/collection named in the clause or the
   current one.
3. Enumerate entities from the shadow state, filter by the noun and extension,
   sort deterministically (the API's own order).
4. Clone the call per entity, add preconditions (navigate to the scope,
   create the destination), and keep the order the API expects.
5. Certify the expanded plan with PXC; minimize with counterfactual ablation.

**Novelty.** CMTP minimizes a given plan; QOE generates the missing instances
first. StateForge supervises state diffs during synthesis [2611.38108]; SAP
samples state-transition trajectories [2609.06124]; neither expands a
quantified obligation at inference. Loop/for-each orchestration exists in
product frameworks but not as a certified plan expansion in the corpus.

**Falsifiable predictions.**

| # | Prediction | Measurement |
|---|---|---|
| P1 | >= 30% of missing-only first failures are recovered | 65 eligible episodes |
| P2 | Base MT rises +5 to +8 episodes; miss/long-context rise more | paired 800-row run |
| P3 | Expanded plans keep a 1-minimal certificate after ablation in >= 90% of cases | certificate log |

**Evidence.** Across all 800 multi-turn rows, 474 turns have a quantifier or
definite expression in the request (`all/every/each/both/the first/the last`).
On those turns the agent emits 598 calls against 807 gold calls (337 short) and
is exact on only 72 (15.2%). 65/191 first failures are missing-only and 9/38
after an exact turn 0. Examples from the baseline: "copy all text files of
Quarter1_Reports" (0 emitted, 5 gold), "delete all files in Drafts" (0 vs 4),
"first document ... last line" (1 vs 2), "for each file in temp count lines"
(0 vs 1 per file). No Official number yet.

**Residual.** Enumeration can over-generate when gold copies a subset, and the
checker compares the full state, so one surplus copy fails. The minimizer and
the "the API's own order" rule are load-bearing.

### C5 - SPI: synthetic program induction

**Claim.** A deterministic clause -> plan compiler can be induced from programs sampled over the mock APIs themselves, with no benchmark gold: sample a program, execute it, render a request from the function docs and the resulting state, and keep the (request, program) pair. Then induce a decision list over clause features and catalogue features. It is benchmark-agnostic by construction: the only vocabulary is the API's.

**Mechanism.**

1. Program sampler: random walk over methods with typed arguments drawn from
   state and earlier results, bounded depth and branching.
2. Renderer: verbalize the program from method descriptions, changed entities
   and return values; paraphrase with templates.
3. Filter: executable, non-trivial state diff, no ambiguity with another
   program.
4. Inducer: greedy decision-list over features (verb family, noun/type match,
   quantifier, state entity kind, holdout status) predicting method and slot
   sources.
5. Compile to a table; run as the candidate generator under PXC.

**Novelty.** Firefly, Data Turnstile, ToolLoop, MidTool and FunReason-MT
generate data for model training. SPI induces a symbolic planner and never
trains a network, which is what a 3M CPU-only harness can use. It also gives a
principled dev set that is not BFCL.

**Falsifiable predictions.**

| # | Prediction | Measurement |
|---|---|---|
| P1 | Held-out synthetic exactness >= 60% with no BFCL data | synthetic split |
| P2 | Zero-shot BFCL is at least neutral against the parent on base | 200-row paired run |
| P3 | The induced table uses no benchmark-specific token | vocabulary audit |

**Prototype.** None yet. This is the largest build and the least measured.

**Residual.** The renderer's distribution gap is the risk: synthetic requests may be too regular, and BFCL's requests are deliberately conversational.

## 5. Reproduce

All commands are CPU-only and need
`PYTHONPATH=$PWD:$PWD/tool_system`,
`REBAR_FASTPATH_LIB=<core-rs>/target/release/librebar_core.so`, and an isolated
`TMPDIR`.

| what | command | exit | artifact |
|---|---|---|---|
| baseline, 4 MT categories | `python tool_system/bfcl_official.py` | 0 | `sg-mt-base-baseline.json`, `sg-mt-other-baseline.json` |
| PXC layer (search) | `SG_SEARCH=1 python research/prototypes/super-gap-bfcl-multiturn/run_official.py` | 0 | `sg-scp2-200.json` |
| PXC layer (additive repair) | `SG_SEARCH=0 ... run_official.py` | 0 | `sg-advisory2-200.json` |
| replacement mode | `SG_MODE=always SG_LIMIT=5 ... run_official.py` | 0 | `sg-always-5.json` |
| commit-or-ask | `SG_COMMIT_ALL=1 SG_CATEGORIES=multi_turn_miss_func SG_LIMIT=20 ...` | 0 | `sg-ca-20.json` |
| oracle probe (200) | `SG_LIMIT=200 python oracle_probe.py` | 0 | `sg-oracle-200.json` |
| retrieval probe | `python retrieval_probe.py` | 0 | stdout |

All artifacts are under `/data/agent-work/tmp/`.

## 6. Residual

- No candidate yet raises episodes. The gap between turn-level and episode-level
  gains is the main finding and the main thing to fix.
- The verifier is the weak link (C3). A typed goal check is the next build.
- QOE is unmeasured and has the clearest structural target.
- SPI needs a renderer before it can be judged.
- The oracle probe is now all 200 episodes; per-turn conditionals are tight,
  but the probe reads gold, so it is an attribution tool, not a score.
- Two long-standing harness quirks remain untouched: holdout injection and the
  unscored ask turns.

## 7. Next action (under two minutes)

Run the retrieval probe on `multi_turn_miss_func` to see whether the BM25
recall@3 advantage over the hand matcher survives the holdout-function
categories:

```
cd /data/agent-work/wt-super-gap-bfcl-mt/research/prototypes/super-gap-bfcl-multiturn
TMPDIR=/data/agent-work/tmp/sg-retr2 PYTHONPATH=$PWD/../../..:$PWD/../../../tool_system \
REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so \
SG_CATEGORY=multi_turn_miss_func SG_LIMIT=200 \
/data/agent-work/bfcl-venv/bin/python retrieval_probe.py
```
