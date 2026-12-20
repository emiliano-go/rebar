# 08 - Scope test-time adaptation to one component, and gate it

**Claim.** Test-time training/adaptation (TTT) can produce large gains, but the papers that ablate *what adapts* and *when* converge on two rules: adapt the smallest sufficient component (a predictor, an adapter, a harness, a fast-weight head) rather than the representation or the whole model, and learn a policy that decides whether adaptation is worth its compute. Adapting more components, or adapting unconditionally, is measurably worse.

## Cross-paper evidence

- **JEPA-TTT (2610.00722, 2026-10).** Adapts only the latent dynamics predictor of a pretrained action-conditioned JEPA world model at test time; the visual encoder and reward head stay frozen; dense replay of all temporal windows. Eight dynamics shifts in four continuous-control environments: best held-out planning score **0.678 vs 0.267** frozen (**+153%**), mean AUC **0.571 vs 0.267**, beating FOWM (0.490 / 0.415); autoregressive latent prediction error **-83%** on average (45-99% across shifts). Ablation: predictor-only **0.681 / 0.580** vs action-encoder-only 0.480/0.334, full world model 0.505/0.392, sparse replay 0.651/0.537. Updating the encoder raises the frozen reward head's MSE from **0.00045 to 0.01462**. Adapt the predictor, keep the representation.
- **Agentic-TTT (2610.12002, 2026-10).** Turns TTT procedures into callable tools and learns a test-time policy over *when* to adapt, *which* algorithm to invoke, and whether to reuse a skill, trained by guidance distillation plus outcome-driven RL with a compute penalty. Utility **0.256 -> 0.510** on Qwen-7B; +0.136 Llama-8B; +0.142 GLM-9B; Qwen-14B 0.432 -> 0.621. Baselines: prompting 0.271, embedding routing 0.347, guidance-distilled SFT 0.375, RL 0.510. With the compute penalty going from 0 to 0.4, the direct-answer rate rises **11.8% -> 39.8%** and adaptation compute falls **35.5%**; moderate penalties (0.1-0.2) cut compute ~30% while achieving *higher* utility than no penalty. Invalid-action penalty: +0.043 utility and -7.87 pp budget exhaustion.
- **Harness Learning (2609.35738, 2026-09).** Adapts the harness (the executable program around the model) rather than weights: a proposer revises the harness from execution feedback, trained with RL on task performance; at test time it adapts with no parameter-space update. On 21 unseen Reasoning Gym families, mean single-revision score goes **0.32 -> 0.62**, and the **4B proposer beats its 35B teacher**. MuSiQue: 0.15 EM for independent revisions vs **0.27 after ten revision rounds**. The adaptation target is the program, not the model.
- **P-TTT (2609.35109, 2026-09).** Personalised reward modelling with user-specific fast weights from in-context preference pairs; sequence-level update/apply plus a preference-aligned objective, no inference-time backprop. Up to **+5.85 pp**, average **+3.94 pp** over the strongest baseline; preference flip rate **77.81% vs 14.05%** for in-context learning. Ablations: without sequence-level update/apply 64.00 -> 50.24; without the preference-aligned objective 75.40 -> 50.12. 1.70-1.83x faster than ICL and 6.21-9.72x faster than per-user fine-tuning.

## Recurring pattern

- **Adaptation is component-local.** The predictor, the harness, the fast-weight reward head: each is a small surface with a clear objective. Adapting the encoder or the whole world model degrades other frozen components.
- **Adaptation is a decision.** A policy that trades utility against compute beats unconditional adaptation once compute is priced (Agentic-TTT's moderate penalties are the cleanest case).
- **The adaptation target should be the thing that changed.** JEPA-TTT's shifts are dynamics, so the dynamics predictor adapts; P-TTT's shift is user preference, so the reward head adapts.
- **Frozen baselines are mandatory.** Every claim is relative to no-adaptation at the same budget; the JEPA-TTT reward-head MSE is a good example of an ablation that catches collateral damage.

## Contradictions and failure modes

- **More adaptation can be worse.** JEPA-TTT's full-model variant is far below predictor-only; Agentic-TTT's zero-penalty policy burns compute for no utility.
- **Gains may be small or absent downstream.** In the world-model case, better prediction did not always mean better planning (finding 13); test-time adaptation must be scored on the task, not the adaptation loss.
- **Very common shifts flip the calculus.** The toy below shows that when a shift is present most of the time, always-adapt can beat a mediocre gate; the gate's value depends on the base rate.
- **Catastrophic forgetting of the base.** Fast weights and harness edits can overwrite useful behaviour; keep the frozen model as a fallback and compare on unshifted data.

## Applicability to Rebar

Rebar's model is 3.08M parameters; full-model TTT would be both expensive and destructive. The applicable form:

1. **Adapt one small surface.** Candidates: a task adapter on the plan ledger, a fast-weight memory head, a reranker, or the harness program itself. Never the byte-level core during a task.
2. **Gate with a typed shift signal.** Detect distribution shift from organ-observable features (new tool schema, unknown entity, repeated failures, retrieval miss rate) and decide adapt / reuse / answer directly. Calibrate the gate on validation, not by hand.
3. **Prefer harness adaptation.** Changing a plan template or a tool-dispatch rule is reversible and auditable; weight changes are not. Harness Learning's 4B-beats-35B result is encouraging for a small model.
4. **Keep a frozen fallback.** On unshifted data, the adapted system must not be worse; if it is, the adaptation is not admissible.
5. **Price compute in the objective.** Every extra adaptation call is a token budget that a search step could have used.

## Expected effect

| Benchmark | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| LME | ~24.9 EM | +0.3 EM | +1.2 EM | task-scoped adaptation |
| BFCL multi-turn | 0% | +2 pp | +5 pp | harness/template adaptation |
| Overall BFCL v3 | ~24.5% | +0.5 pp | +1.5 pp | small |
| Cost | - | -15% | -35% | gated adaptation |

## Risk

- **Over-adaptation.** A fast-weight head can memorise the current task and fail the next; expire adapters per task.
- **Gate miscalibration.** A gate trained on one benchmark's shifts will not transfer; use explicit features and re-calibrate.
- **Evaluation illusion.** TTT papers often report the adaptation objective; require a downstream score and a frozen-baseline comparison.
