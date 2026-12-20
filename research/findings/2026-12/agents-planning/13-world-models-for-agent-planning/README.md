# 13 - World models for LLM agents: model decisions, calibrate before search, imagine selectively

**Claim.** A world model helps an LLM agent when it predicts the decision-relevant part of the future (whether an action advances the task, what state results) rather than reconstructing the raw observation; when its error is calibrated *before* a planner searches over it; and when imagination is selective, because imagined rollouts are expensive. Prediction accuracy alone is not planning improvement: the papers that measure both find that better next-step prediction can leave task success flat.

## Cross-paper evidence

- **Agent-Editing World Model (2609.28416, 2026-09).** Instead of predicting tool responses, AEWM models how reasoning and actions shape future task progress and *edits the agent state*: an Action Judge labels decisions CRITICAL / EXPLORATORY / NOISY and a State Revision step rewrites noisy reasoning-action continuations from the same observed history; EditAct applies this during real execution. Action Judge benchmark (3,000 decisions): **70.5% macro-F1 vs 59.9% for the strongest frontier baseline DeepSeek-V4-Pro (+10.6)**. Across six benchmarks and three backbones, EditAct improves average scores by **3.2-6.7 points** over the strongest baseline, and by **13.3 / 9.6 / 6.6** over ReAct for Qwen3.5-4B / 9B / 35B-A3B. Qwen3.5-9B + EditAct (44.1) beats Qwen3.5-35B-A3B + ReAct (42.2). Average turns fall 30.0% / 16.7%. AEWM-RFT beats Self-RFT by 2.2-2.6 without online guidance. The ablation says direct state replacement beats critique-then-regenerate.
- **CALICO (2612.03945, 2026-12).** Composing separately trained heterogeneous world models through point predictions makes a planning agent overconfident, so search selects exactly the plans whose failure risk is most underestimated. CALICO composes calibrated error distributions through frozen experts using pairwise data only, predicting expected return and failure probability; regret then grows logarithmically in the number of candidates. On ten simulated and real datasets: regret **0.468 vs 0.942 (point), 0.808 (ensemble), 0.488 (PETS), 0.858 (16k joint)**. On two low-voltage feeders, regret is **-33% / -22%** vs point composition, and it beats per-expert residuals and a tuned margin in every seed. In an LLM-agent planner case, calibrated composition roughly halves the realised failure rate (over-confidence 0.5-4.8 points).
- **WorldEvolver (2606.30639, 2026-06; v2 2026-09).** A self-evolving world model at deployment with the agent and all parameters frozen: episodic memory of real transitions, semantic memory of rules from prediction-observation mismatches, and selective foresight that filters low-confidence predictions. It achieves the best prediction accuracy on Word2World across three backbones, yet downstream success gains are small: **+2.24 pp ALFWorld / +3.33 pp ScienceWorld** over no foresight for one backbone, with confidence intervals overlapping the no-world-model baseline in all four settings. Episodic retrieval k=1 -> 5 raises exact match by 16.8/23.5 points. Resetting memory lowers prediction accuracy substantially but changes best-of-5 planning success by only **0.5-1.1 points**.
- **Tiresias (2611.10392, 2026-09/11).** Language-conditioned world-model task + benchmark (15 datasets, four domains, 142,987 episodes, 428,961 instructions) + an agent with *selective imagination*: a diffusion policy proposes trajectories, a trajectory ranker shortlists, a video world model imagines the shortlist, a visual ranker scores, and the two scores select. Overall **63 seen / 51 unseen**, +9 over the strongest baseline. The default 128 -> 8 -> 1 pipeline gets **SR 0.60 at 36 s**; 128 -> 2 -> 1 gets **0.55 at 9 s**. Ranker fusion 0.39 vs trajectory-only 0.30 / visual-only 0.28; a scene-aware scorer without imagination gets 0.31.

## Recurring pattern

- **Predict what the decision needs.** AEWM's action-effect model beats observation prediction; WorldEvolver's prediction gains do not translate.
- **Calibrate before searching.** Point estimates plus search amplify overconfidence; error distributions fix the ranking (and the effect grows with the number of candidates, see the toy).
- **Imagination is a budget.** Tiresias's shortlist-then-imagine is the cost-aware version of "think ahead".
- **Memory should be revised from mismatches.** WorldEvolver's semantic memory is exactly the mismatch-to-rule loop; the problem is that it does not move the planner much.

## Contradictions and failure modes

- **Prediction accuracy is not planning success.** The clearest negative: memory reset changes prediction a lot but planning by 0.5-1.1 points.
- **A more accurate point model can be more confidently wrong.** CALICO: a perfect point predictor is even more optimistic at the margin it optimises.
- **World models can mislead a planner.** Hallucinated state gets embedded and persists; AEWM's whole motivation is task-state contamination.
- **Full imagination is expensive.** Tiresias's latency numbers (36 s vs 9 s) make the trade-off explicit.

## Applicability to Rebar

Rebar's organs are deterministic, so it needs less of a world model than a web agent: the effect of a tool call is often known exactly. The useful residue:

1. **A decision-effect classifier, not an observation predictor.** Label the next plan step CRITICAL / EXPLORATORY / NOISY from typed features (does it change external state? is it reversible? is the postcondition checkable?). A tiny head or a rule table suffices; AEWM's judge is the existence proof.
2. **State editing over history editing.** When a step is NOISY, revise the ledger state, not the transcript. This is AEWM's State Revision and it matches the plan-ledger design.
3. **Calibrated uncertainty when composing organs.** If a plan's outcome is predicted from several organ models, carry each one's error distribution and select by risk-adjusted score, not by the mean (CALICO). At Rebar's scale a conservative margin is enough; the toy shows the gain.
4. **Selective imagination.** Only imagine a rollout when the candidate set is small after deterministic filtering, and cap the number of imagined candidates.
5. **Do not build a simulator for the tool layer.** Deterministic tools are their own simulator; spend the effort on state prediction and verification.

## Expected effect

| Benchmark | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| BFCL multi-turn | 0% | +2 pp | +6 pp | state editing, fewer turns |
| BFCL non-live | ~39.5% | +1 pp | +3 pp | action judge on arguments |
| LME | ~24.9 EM | 0 | +0.4 EM | calibrated selection |
| Cost | - | -10% turns | -30% turns | AEWM turn reductions |

## Risk

- **World-model error becomes the plan's error.** Only let a predicted state enter the ledger as `hypothesis`, never as `verified`.
- **Over-imagination.** Latency multiplies; cap candidates and cache predictions.
- **Mis-calibration is invisible without held-out data.** Keep a calibration set per organ and re-check after any change.
