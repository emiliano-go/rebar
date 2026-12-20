# 10 - A budget is a training signal and an evaluation confound

**Claim.** Token/compute budgets are not neutral caps. Training with a fixed rollout cap teaches the model to stop near that cap, so it can gain a lot at the cap and lose a lot beyond it. Evaluation at a single cap confounds the stopping rule with capability, and "more budget" can lower accuracy. The papers in this cluster argue for three practices: train across budgets (or regularise explicitly), report cap + realised cost + stopping rule + selector together, and set stopping thresholds by risk control rather than by hand.

## Cross-paper evidence

- **Budget Internalization (2611.26172, 2026-11).** Fixed-budget RLVR produces a learned length constraint. Qwen3.5-4B trained with a 4k cap: **+34.8 pp at 4K evaluation, -30.2 pp at 64K** (three seeds). Across six checkpoints: **+11.7 to +46.7 pp at the training cap**, and **-17.2 to -35.0 pp at the largest evaluation budget**. Nemotron 2k cap: +0.6 pp at 2K, then saturates at 49.4% while the base reaches 60.0% at 16K. The effect transfers to science and coding. Ablations: stronger KL preserves more high-budget scaling but lowers in-budget accuracy; forced-answer training removes the high-budget gap but gives up the in-budget gain (8K -2.2, 64K -1.6); budget-forced RFT reproduces the failure (8K +9.3, 64K -38.4); short-trace RFT avoids the elasticity drop but has no in-budget gain.
- **Budget Boundary Effects (2609.38699, 2026-09).** Paired offline replays of 19,200 traces comparing strict stop at a token cap vs advisory finish-the-attempt. Low archive: **advisory 4k 50.13% at 7,485 mean tokens vs strict 8k 46.96% at 7,940**. High archive: **advisory 4k 61.58% at 18,729 tokens**, +14.38 pp over strict 16k, but **0.42 pp below strict 32k at 59% of its tokens**. At 4k most advisory gains replace abstention with a correct answer. More candidate coverage does not guarantee accuracy: a log-probability selector loses accuracy while coverage rises. Same-cap majority differences shrink below 1.3 pp at 32k. Recommendation: budget curves should jointly state the cap, realised cost, eligible candidates, stopping rule and selector information.
- **Conformal Thinking (2602.03814, 2026-02).** Reframes budget setting as risk control: an upper confidence threshold stops when confident (false-positive risk), a parametric lower threshold preemptively stops likely-unsolvable instances (false-negative risk), and distribution-free risk control on a validation set maps a user risk target to both thresholds. The risk target is interpretable and finite-sample-aware; efficiency gains come from the lower threshold and from ensembling confidence signals. Limitation: assumes risk is monotone in the thresholds.
- **It's the Problem, Not the Path (2609.03436, 2026-09).** Restart-controlled truncation on 178 problem-model cells: exactly **1 of 178** is prefix-limited; where the matched budget lies inside the restart grid, continuing the model's own prefix beats restarting **9 of 9** (median +0.31), mostly compute compression rather than expanded reachability. A pre-registered difficulty-controlled test finds **no early-window internal signal beyond problem difficulty**: a trace-blind difficulty proxy reaches AUROC 0.873 on 192,315 DeepSeek-R1 generations, inside the published probe range, while within-problem probes are at chance at all ten anchors (0.496 at t=4). Lesson: budget studies must control for problem difficulty and use question-only baselines.

## Recurring pattern

- **Length is learned.** A cap in training becomes a prior in deployment; report the training cap whenever reporting an evaluation budget.
- **Budget curves, not points.** Report accuracy at several budgets, with realised cost (not nominal cap), because advisory vs strict changes both.
- **Stopping is a decision under risk.** Two thresholds (confident stop, hopeless stop) with a target error rate is the principled version of "stop when unsure".
- **Coverage is not accuracy.** More samples or more candidates can lower the selected answer's quality if the selector is weak.
- **Difficulty is a confound.** Most "reasoning progress" is problem difficulty; control it before claiming a budget effect.

## Contradictions and failure modes

- **More budget can hurt.** Budget Internalization is the direct counterexample to "scale test-time compute".
- **Advisory can look better or worse depending on accounting.** High archive: advisory 4k is +14.38 pp over strict 16k but -0.42 pp vs strict 32k at 59% tokens. Neither statement is wrong; they answer different questions.
- **The "efficient" model may just be stopping early.** Realised-cost comparisons must hold the selector fixed.
- **Early-window probes overstate progress.** The difficulty-controlled result says most reported probe AUROC is a difficulty proxy.

## Applicability to Rebar

Rebar runs a small model under tight budgets, so this finding is directly operational:

1. **Train/evaluate across at least three budgets** (e.g. 1k, 4k, 16k tokens) and report the curve. Never tune at one cap and deploy at another.
2. **Length-diverse rollouts** in any fine-tuning, or explicit KL/regularisation that preserves beyond-cap scaling (the KL ablation is the best-evidenced mitigation, with an in-budget trade-off).
3. **A stopping head with a risk target.** Rebar's step guard can implement the two-threshold policy: stop when the postcondition is satisfied with high confidence, stop when the estimated success probability is below a floor, continue otherwise. Calibrate thresholds on a validation set for a target error rate.
4. **Report five numbers per run**: nominal cap, realised tokens, eligible candidates, stopping rule, selector. This should be part of the eval JSON schema.
5. **Do not use a single "budget" number in the plan ledger.** A node's remaining budget is a distribution over subtasks, not a global counter; reserve budget for verification and recovery.

## Expected effect

| Benchmark | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| BFCL multi-turn | 0% | +2 pp | +6 pp | stopping + reserved recovery budget |
| Overall BFCL v3 | ~24.5% | +0.5 pp | +1.5 pp | small |
| LME | ~24.9 EM | 0 | +0.5 EM | fewer truncated answers |
| Cost | - | -10% | -25% | advisory finishing + early stop |

## Risk

- **Stopping too early.** A risk-controlled stop can trade accuracy for cost; the risk target must be set by the product, not the model.
- **Overfitting the budget curve.** Reporting many budgets invites selecting the best one post hoc; pre-register the operating point.
- **Misreading advisory gains.** Advisory finishing can win by replacing abstention with a guess; count abstentions separately.
