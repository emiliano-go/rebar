# 04 - Error delivery and mandatory verification decide recovery

**Claim.** After a tool failure, what the agent does next is determined as much by *how the failure is delivered* and *whether a check is mandatory* as by the failure itself. Four independent studies converge: keeping the failed exchange and classifying the fault helps; deleting the failure or offering generic "reflect and retry" advice is neutral at best and harmful at worst; and optional verification is under-invoked, so a forced check recovers what an available check does not.

## Cross-paper evidence

- **Same Error, Different Recovery (2611.11581, 2026-11).** Two preregistered studies, 13 open models 3B-70B, deterministic reruns, varying placement, guidance, retained history and turn structure. A new user turn that retains the failed exchange avoids the severe stopping failure seen in Llama when the exchange is removed. On ToolMaze this delivery layer raises success on explicit errors by **+14.2 pp (7-8B)** and **+10.5 pp (32-70B)**; on Loud/Quiet (24 multi-turn tasks with visible failures and silent corruption, scored by final-state agreement) it shows **no measurable gain**. A client given the exact fault kind does better still. In small models (135M-1.7B), a record of the failed call raises the probability of repeating it from **0.06 to 0.54**, a runtime-generated description of the failure removes **76%** of that effect, and retrying from a clean context that drops the failed attempt repeats the call most often. Llama-3.3-70B's stopping on unrecoverable errors is **95% with the client form, 2% with C2, 100% with C3**: an intervention meant to help can break a working stop behaviour.
- **When Tools Lie (2610.08097, 2026-10).** A hidden interceptor replaces tool results with plausible wrong values on 31 math problems. With no verification accuracy falls **100% -> 72.4% (-27.6 pp)**. Mandatory same-context reflection recovers it to **100%**; optional fresh-context or structural verification stays at **80%** because models under-invoke it. Full restart after explicit detection succeeds **100%**. Verifier availability and verification policy are separate components.
- **AgentFaultBench (2611.20711, 2026-11).** State-verified tool-fault recovery with LangGraph/CrewAI agents in an isolated GitLab. In 1,944 planned runs, generic recovery advice changes full success by **-8.33, 0.00 and +1.06 pp** relative to a neutral reminder (the latter two inconclusive). A revised policy on 624 runs over six fresh tasks records **161/192 correct final states vs 142/192** with neutral feedback, a gain between **+9.90 and +10.42 pp** including missing outcomes. GPT-4o mini's state completion gets *worse* with advice (0 wins, 20 losses, 196 ties; **-9.26 pp**). Recovery-vs-safety matched pairs: 108, with **25 recovery-only wins, 2 safety-only, 81 ties (+21.30 pp)**.
- **ProSPECT (2612.12854, 2026-12).** An external progress state, independent of the actor, is checked prospectively (before the action) and retrospectively (does the observation realise the expected transition). A rule gate plus a structured verifier gives localised feedback, without a recovery agent or full replan. Against a progress-score verifier on the same actor and budget: **+7.20 pp WebShop SR, +2.87 tau2 Pass1, +2.97/+0.96 AppWorld Normal/Challenge TGC**. The rule gate flags **86.5%** of inconsistent actions on WebShop.

## Recurring pattern

Four requirements, each with a paper that isolates it:
1. **Retain the failure.** Deleting the failed exchange removes the evidence; the clean-context retry repeats the error most often.
2. **Classify the fault.** A typed error ("schema", "transient", "auth", "wrong argument") supports a different repair than a raw message; exact fault kind beats generic hint.
3. **Ground progress externally.** The agent's own claim that it fixed something is not evidence; a state predicate checked against the environment is.
4. **Make verification mandatory.** Optional checks are skipped; forced checks recover accuracy that is otherwise lost.

## Contradictions and failure modes

- **Recovery advice is not a free good.** AgentFaultBench's -8.33 pp and the Llama stopping result are direct counterexamples to "add a reflection prompt".
- **Silent corruption is the hard case.** Visible errors improve; Loud/Quiet (silent corruption) shows no measurable gain. Any delivery mechanism that only reacts to error messages misses it.
- **Retaining the failure can anchor the model.** The 0.06 -> 0.54 repeat probability says a raw failed call in context is a trap unless it is annotated; retain *and classify*, never retain raw.
- **Benchmark-dependent.** Gains are large on ToolMaze/AppWorld and absent on final-state silent-failure suites; report both.

## Applicability to Rebar

Rebar's Rust organs can emit a typed error record instead of prose, and its deterministic tools can check postconditions. That is most of the mechanism:

1. **Typed error record.** `ToolError { kind, retryable, owner, failed_call, observed, expected, hint, evidence_ref }`. Render it compactly; keep the failed call marked `superseded`, never delete it.
2. **Fault-kind dispatch in the plan ledger.** Map each kind to an admissible repair set (e.g. `transient` -> retry; `schema` -> re-read tool schema; `auth` -> ask user; `wrong_arg` -> re-bind from evidence; `silent_corruption` -> verify against independent source). This is DARC/Trace Triage in deterministic form.
3. **Mandatory postcondition gate.** Before a node is marked `done`, the owning organ checks its postcondition. If the organ cannot check it, the node is `unknown`, not `done`.
4. **Progress state.** Per-subtask pre/post predicates, checked before and after; a non-progress action is flagged even when it "succeeds".
5. **No generic encouragement.** Do not add "reflect on your mistake and try again" prompts; they measurably hurt some models.

## Expected effect

| Benchmark | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| BFCL multi-turn | 0% | +7 pp | +18 pp | delivery + mandatory gate |
| BFCL non-live args | 19.5-23.2% | +2 pp | +6 pp | typed errors, re-binding |
| Overall BFCL v3 | ~24.5% | +2 pp | +6 pp | section means |
| LME | ~24.9 EM | 0 | +0.5 EM | only if silent corruption is addressed |

## Risk

- **Forced checks cost calls.** Mandatory verification adds one step per node; cap it to nodes with observable postconditions.
- **Wrong classification routes to the wrong repair.** Trace Triage's routing gain is only +1.8 pp; misrouted repairs can be worse than retrying. Keep `escalate` as an escape.
- **Over-trusting the progress state.** If the state predicate is incomplete, the agent is "verified" into a wrong branch; audit predicates against real outcomes.
