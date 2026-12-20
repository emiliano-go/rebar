# Read and use are two skills

## Claim

Reading evidence (does this span support the question?) and using evidence
(which answer do I choose given what I read?) have different failure modes and
should be supervised separately. A small model trained with a reading objective
first, then a use objective, generalizes better than one trained jointly.
The same logic applies to distillation data: the best teacher is the one whose
outputs the *student* can learn from, not the one with the highest score.

## Mechanism

- MemRU splits memory utilization into evidence reading and downstream question
  answering: supervised fine-tuning for reading, then Group Relative Policy
  Optimization for use. The 8B student generalizes across three unseen memory
  systems and outperforms a 32B model, approaching GPT-5-mini.
- Student-centric answer selection: even when several teachers answer
  correctly, the strongest teacher's answer is not necessarily the best
  supervision. A token-level gradient decomposition motivates a forward-only
  proxy for student learning cost, used to select answers during distillation
  across 30 teachers, 6 students and 6 tasks (SCAS).
- Reasoning-path compression: teacher rationales for similar problems vary in
  structure, which burdens the student. Constraining the teacher to follow a
  compact bank of reusable high-level paths yields more consistent rationales;
  a PAC-Bayes analysis formalizes the bank-size/coverage trade-off (D-RPC).
- In a rationale-distillation study, a teacher's zero-shot score did not
  predict its student's score (Spearman rho = -0.07 over nine teachers), while
  the number of rationales that passed a usability filter did (rho = 0.92).
- Modular composition: independently distilled memory-writing and retrieval
  policies (3B) compose with a fixed answer generator to 73.1% on an
  LME-based benchmark, vs 36.2% for a composition of RL-trained specialists
  (2611.30230).
- SLM-driven memory (LightMem) shows that the compact model is best used for
  structured, bounded operations: retrieval re-ranking and consolidation, with
  online processing separated from offline consolidation.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2611.33687 MemRU | Read SFT + Use GRPO; 8B beats Qwen3-VL-32B and approaches GPT-5-mini on multimodal memory; transfers to three unseen memory systems. |
| 2605.26872 SCAS | Student-centric selection improves students across 30 teachers, 6 student bases, 6 tasks; strongest teacher is not best. |
| 2611.38396 Rationale distillation | Teacher zero-shot score vs student score rho = -0.07 (p=.88, 9 teachers); filtered-rationale count vs student rho = .92; label-only control 0.868 macro F1, ~9 points above the best student. |
| 2605.07139 D-RPC | Highest average accuracy among distillation methods on five math/commonsense benchmarks with two students, fewer tokens than template-heavy alternatives. |
| 2611.30230 Composed distillation | 3B writer + retriever = 73.1% LME vs 36.2% for RL specialists; 75.2% after task-specific RL. |
| 2604.07798 LightMem | About +2.5 F1 over A-MEM on LoCoMo; 83 ms retrieval, 581 ms end-to-end median latency. |

## Recurring pattern and effect sizes

- Two-stage read/use training: an 8B model beating a 32B one (MemRU).
- Teacher choice by student cost: 9 points between teacher rankings implied by
  teacher score and by student outcome (2611.38396, SCAS).
- Composed independent specialists: 73.1 vs 36.2 (2611.30230).
- Compact auxiliary models: 3.1x latency (CacheSpec) and sub-second memory ops
  (LightMem).

## Contradictions and limits

- Rationale distillation did not beat a label-only control in 2611.38396; the
  student gained interpretability, not accuracy. Distillation is not
  automatically better than labels.
- MemRU is multimodal and uses GRPO; the read/use split is the transferable
  part, not the recipe.
- Composition gains depend on cross-specialist compatibility, not just on each
  specialist's quality.
- Small samples (9 teachers) make the rho estimates fragile.

## Transfer to Rebar

Rebar's network repairs refusals under grammar; it is not trained as a reader.
The CPU-feasible version of this pattern is two tiny heads over saved traces:

- `read_head`: given a span and a demand slot, predict supports / contradicts /
  silent. Train on rule-generated labels (the slot ledger of finding 04),
  validated on the independent judge sample.
- `use_head`: given the read head's output distribution plus candidate
  features, choose an answer or abstain (finding 06).

Then apply student-centric selection: when adding distillation examples, prefer
cases where the current Rebar answer is wrong but the corrected rationale is
short and passes the read head, over cases where a large teacher is simply
confident. Measure marginal accuracy per added example, not teacher accuracy.

**Expected effect:** small. The heads are calibration and selection aids; the
large gains in these papers come from backbones Rebar cannot train.

**Risks:** 120 labels is too few for two heads; start with the read head on
rule labels and keep the use head as a linear ranker.
