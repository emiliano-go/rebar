# Cross-paper synthesis - novel tool systems

34 papers read (8 deep) from a 368-candidate pool; prior scans reused as
context. This file records what converges, what conflicts, and which gaps the
four proposed systems fill. Claims are attributed to arXiv ids.

## 1. The unit of correctness is the state transition, not the final answer

Five independent lines agree:

- **StateForge [2611.38108]** represents a task by a fixed target state change,
  executes dependency-guided workflows to get reachable targets, and uses exact
  state-change matching both to filter SFT data and as the RL reward. "A
  successful tool call does not guarantee task completion" is the whole
  motivation.
- **StateAlign [2611.16304]** builds a task state (available information, tool
  capabilities, progress) and trains state-contrastive decisions: the same
  reasoning under paired states must lead to different actions.
- **CAREFUL-Bench [2611.02978]** shows the BFCL multi-turn checker only
  compares the final simulated state, never the calls: extra calls are free,
  no doc says what a function does, and 322/734 base reference turns are
  destructive without confirmation. It adds effect declarations inferred by
  execution and a judge-free replay scorer.
- **Prefix Executability [2610.40444]** measures every prefix against schemas,
  preconditions and data dependencies; plan-conditioned agents can raise final
  success while lowering trajectory executability.
- **EffectWorld [2610.35981]** makes effects, idempotence and read/write
  footprints declared properties so a replay verifier can decide effect safety
  without labels.

Consequence for a new system: a plan should carry the state transition it
claims, and the checker should consume that claim, not just the final answer.

## 2. Arguments are grounded references, and grounding is checkable

- **CGAP [2610.41040]** compiles the catalogue to PDDL, plans abstractly over
  *available inputs*, and requires every argument to be drawn from a cited
  source (conversation span or earlier tool response); deterministic checks
  reject calls that break the plan.
- **MSFC [2612.20687]** reranks demonstrations for function-name correctness
  and argument grounding rather than surface similarity.
- **SchemaShield-Lite [2610.23342]** recovers 33/45 drift failures with schema
  validation plus one-shot constrained repair (BFCL-200 0.580 -> 0.805).
- **T-Lens [2611.41747]** withholds a call when uncertainty *or applicability*
  says the tool does not fit, training-free.

Gap: no system certifies, per argument, that the cited span contains the bound
value and that an observation-dependent argument is ordered after its
producer. Provenance is either training data, a prompt, or a post-hoc score.

## 3. A parallel turn is a batch DAG, not a list

- Prior local measurements: every BFCL parallel item needs k >= 2 calls (mean
  2.69, max 8), and the checker rejects on count before arguments.
- **SchemaFill [2610.07086]** generates several call slots concurrently but
  verifies them under the actual output prefix, because later slots depend on
  earlier ones.
- **SpaDAG [2612.09018]** makes each node declare input and output contracts
  and checks at node boundaries.
- **Batch makespan [2611.16661]** schedules agent chains across inference and
  environment capacity, decoupling admission from execution.
- **ComplexMCP [2605.10787]**: real tools are interdependent, noisy and
  stateful; best models stay below 60% while humans reach 90%.

Gap: planning and checking are done per call. The multiset of calls, the
dependency partial order, and the resulting parallel width are not first-class
objects in any of these systems.

## 4. Verifiers need misspecification accounts

**Who verifies the graph [2609.40027]** corrupts only the committed action-state
graph: one omitted edge turns a verifier reporting zero false executions into
15.3% false executions, with 91% of them harmful, while every action still
carries an internally valid certificate. **CAREFUL** and **Prefix
Executability** make the same point from the evaluation side: a score can be
valid arithmetic over the wrong world model.

Consequence: certificates should be small, independently checkable, and
explicit about their assumptions (the dependency DAG, the ledger, the
pre/post conditions) so a wrong assumption is a visible input, not hidden in a
scorer.

## 5. Transactions and recovery are the missing runtime layer

StateForge adds *recovery* perturbations; CORA [2612.07560] trains an
independent repair agent from counterfactual rollouts; I-PTC [2611.01446]
keeps notebook-cell state across programmatic calls; TwinCheck (prior scan)
repairs at the execution boundary. Each addresses a piece. None treats a turn
as a transaction: simulate on a copy, commit only verified effects, roll back
otherwise, and bound the rollback budget. **AnchorOpt [2612.25069]** optimises
harness decisions including recovery but with no state-invariance account.

## 6. Small models need external structure, not more self-diagnosis

**2612.28037** measures six 0.8-1.7B models on 1,200 multi-turn BFCL-tool tasks:
models that cannot already solve a multi-turn task learn almost nothing from
notes or retrieved examples; fine-tuning helps most, and gains shrink out of
distribution. **2612.11826** finds parameter scaling and precondition safety
orthogonal (Llama-3 1B->70B raises AST accuracy but degrades live irrelevance
abstention 67.3 -> 40.38). EffectWorld's LoRA result (53 -> 99 in distribution,
52 -> 81 held out) shows the value of declared effects as a training signal.

Consequence: a 3M byte-level model should get state, counts and provenance
from the harness, not from an inferred internal state.

## 7. Conflicts and tensions

1. **Strictness vs recall.** A checker that rejects every unprovenanced call
   protects correctness but can lower task success when the gold solution
   uses a legitimate value the checker cannot classify (e.g. a computed
   reformatting). CAREFUL's alternative-path problem and StateForge's
   "reference matching can reject valid alternatives" are the same tension.
   Resolution direction: witness *sources* (span, observation) rather than
   exact values, plus an explicit "computed" source that must name its inputs.
2. **Atomic commit vs partial progress.** A transaction that discards a batch
   because its last call failed loses verified earlier work. Prefix commit is
   safer but can leave a non-goal state. The prototype measures both
   (`Boundaries::RolledBack`); the design choice is to commit the longest
   verified prefix only when the prefix is itself a declared subgoal.
3. **Checkable certificates vs model capability.** A certificate is only useful
   if the model can produce it. Small models can emit counts, spans and order
   more easily than free-form plans, which argues for a compact header
   (counts + dependency edges) before call bodies.

## 8. Gap -> method map

| Gap from the corpus | Proposed system |
|---|---|
| No whole-turn multiset/dependency/provenance certificate | **WCCP** (witness-carrying call plans) |
| No transactional turn with rollback and bounded budget | **SSR** (speculative state replay) |
| Repair under interface drift lacks a sound, terminating account | **SATR** (typed repair algebra) |
| Redundant/missing calls are measured post hoc, never certified | **CMTP** (counterfactual-minimal plans) |
| Multi-turn data synthesis by backward inversion is not covered | **BITS** (backward inversion trajectories, documented) |

## 9. What the corpus does not settle

- Whether a 3M byte-level model can consume a structured ledger at all
  (the prior scan's open question, still unmeasured).
- The official BFCL aggregation's sensitivity to effect-aware scoring; the
  official score and CAREFUL's score are different objectives.
- Realized parallel width under API latency limits: the DAG's theoretical span
  is often smaller than the achievable batch.
- Whether provenance certificates reduce or merely relocate model errors
  (the model may emit a plausible witness that does not match its own call).
