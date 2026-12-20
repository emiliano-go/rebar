# 14 - Small-model agent competence comes from external structure, not self-diagnosis

**Claim.** For small models acting as agents, the reliable gains come from moving work out of the model: executable procedures, code as the action representation, typed state, and environment feedback used as supervision. The unreliable move is asking the small model to diagnose itself. Across this cluster, verbalised self-diagnosis is no better than random at ordering repairs, while outcome-supervised credit and external procedures produce large improvements with far fewer model calls. Agentic mid-training on synthetic trajectories helps, but does not close the gap to large models.

## Cross-paper evidence

- **PinPatch (2612.25716, 2026-12).** Executable procedures induced from demonstrations do most of the acting; the LLM is consulted only to decide, repair or finish. With Qwen2.5-7B on four AgentGym environments it beats all prompting baselines with far fewer LLM calls (**4.8 per ScienceWorld episode vs 24-54**; Reflexion 53.8-61) and also beats a model fine-tuned on 8.6k expert trajectories, across five model families. The key negative: **ordering candidate repairs by the LLM's own diagnosis is no better than random**, while outcome-supervised credit finds a repair in **3.57 tries vs 4.37 random, 4.43 for a lexical ranker and 6.53 for most-recent-first**. A hidden-state probe at a 0.2% false-block rate catches **68%** of violations vs **40%** for a lookup table of past violations and **20%** for TF-IDF on action text. The learned constraint alone reaches 112 successes (of 200) vs 118 for hand-written guards, and stacked on them catches catastrophic failures they miss (26 -> 21).
- **Youtu-LLM (2512.24618, 2025-12; v2 2026-01).** A 1.96B dense model pre-trained from scratch with a Commonsense -> STEM -> Agent curriculum (~11T tokens) and agentic mid-training on synthesised trajectories. Agentic mid-training gives **>6% overall** over a 340B-token budget and a **14.4% average relative gain on six agent benchmarks**; SWE-bench Verified pass@1 **17.7 vs 12.4** (+42.7% relative) and pass@8 33.4 vs 26.2. Most of the agentic gain appears within the first ~34B mid-training tokens (~20%). It is still explicitly behind large proprietary models.
- **RS-Claw-Evolution (2609.22258, 2026-09).** Lightweight remote-sensing agent with code-as-action interaction, failure-aware SFT that masks error turns (learn recovery, not the faulty action), and RL with multi-dimensional environment rewards plus turn-level advantage protection. Qwen3-4B: AP accuracy **31.8 -> 41.5 (SFT) -> 65.9 (RL)**; Qwen3-8B 19.3 -> 46.6 -> 61.4. For reference: untrained Qwen3-32B 43.8, DeepSeek-V3.1 with code 60.8, GPT-5 71.6. Hindsight-hint trajectory generation raises data-collection success **23.5% -> 69.3%**. Ablation: masked SFT **41.5% accuracy / 31.6% error-inheritance** vs oracle-only SFT **33.5% / 57.4%** and unmasked 37.5% / 36.9%.
- **MagicAgent (2602.19000, 2026-02).** Planning foundation models trained on synthetic trajectories spanning hierarchical decomposition, tool planning, scheduling, procedural logic and long-horizon execution, then SFT + multi-objective RL. At 32B/30B-A3B: Worfbench F1 Chain 80.3 / F1 Graph 69.9, NaturalPlan 55.9, tau2 57.5, **BFCL-v3 86.9** (live 84.1, non-live 89.7), ACEBench 81.2, beating several much larger models. Evidence that planning data and objective design, not only scale, drive agentic scores.

## Recurring pattern

- **Procedures beat prompts.** The small model should choose among executable steps, not generate the whole policy in text.
- **Code is a good action space.** Executable code keeps state explicit and gives verifiable feedback (RS-Claw, and the code-as-harness survey).
- **Failure-aware supervision beats success-only.** Mask the error turn, keep the recovery; oracle-only SFT inherits errors (57.4% error-inheritance vs 31.6%).
- **Outcome credit beats self-diagnosis.** The model cannot reliably say which step was responsible; the outcome can.
- **Mid-training on agentic trajectories is a real lever.** It is the one place where small-model training consistently helps, though it does not close the gap.

## Contradictions and failure modes

- **Self-diagnosis is the weak link.** PinPatch's random-level LLM repair ordering is a direct negative result for reflection-heavy small-model designs.
- **Scale still matters.** Youtu explicitly lags large proprietary models; MagicAgent's wins are at 32B, not 2B. Do not over-read "small models can do it".
- **Agentic mid-training is not uniform.** In Youtu's own table, AMT *lowers* BFCL V3 from 59.3 to 58.0 (-2.2%) while raising tau2 from 12.5 to 15.0 and SWE-bench from 12.4 to 17.7. A training recipe that helps deep tool use can hurt shallow function calling, so re-measure the target benchmark.
- **Training on errors without masking teaches errors.** The RS-Claw ablation is the clean comparison.
- **Procedure libraries can be brittle.** They are induced from demonstrations; coverage of new tasks is the limitation.

## Applicability to Rebar

Rebar is a 3.08M byte-level model with Rust organs; this finding is the strongest argument for its architecture:

1. **Do not build a self-diagnosis loop for the model.** Use outcome-supervised signals (did the postcondition hold? did the test pass?) to assign credit to plan steps, and let the organ enumerate admissible repairs.
2. **Procedure-first execution.** Represent common tasks as typed procedures (`steps` with pre/postconditions), with the model choosing the next step or filling arguments. PinPatch's 4.6-11.4x success-per-call advantage is the target.
3. **Code-as-action where the domain allows.** A Rust/Python snippet executed by the runtime is more verifiable than a natural-language action, and its state is explicit.
4. **Failure-aware data.** If Rebar is fine-tuned on trajectories, mask the erroneous turns and keep the recovery turns; the RS-Claw ablation says this is worth ~8 points and 26 points of error-inheritance.
5. **Agentic mid-training** is the best-evidenced training lever if training happens, but at 3.08M parameters expect a much smaller fraction of Youtu's 14.4%.
6. **External state over internal memory.** The plan ledger and fact store are the "procedure" that the model cannot hold internally.

## Expected effect

| Benchmark | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| BFCL multi-turn | 0% | +5 pp | +15 pp | procedures + masked recovery data |
| BFCL non-live | ~39.5% | +2 pp | +6 pp | code-as-action / typed steps |
| Overall BFCL v3 | ~24.5% | +2 pp | +6 pp | section means |
| LME | ~24.9 EM | +0.3 EM | +1.0 EM | external state |
| Calls per case | - | -20% | -50% | procedure-first |

## Risk

- **Procedure coverage.** A procedure library only covers what it was induced from; an unknown task must fall back to the model without losing the state.
- **Over-masking.** Masking every imperfect turn removes the recovery signal too; mask the faulty action, keep the correction.
- **Scale transfer.** Results at 4-8B need not hold at 3M; the structural parts (code, state, outcome credit) are the transferable ones, the learned parts are not.
